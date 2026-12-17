#![cfg_attr(windows, windows_subsystem = "windows")]

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{ChildStdin, Command, Stdio};
use std::sync::Mutex;
use tauri::{AppHandle, Emitter, State};

#[derive(Default)]
struct Worker(Mutex<Option<ChildStdin>>);

fn repo_root() -> Result<PathBuf, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let source = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    exe.ancestors()
        .chain(source.ancestors())
        .find(|p| p.join("scripts/desktop_chat/worker.py").is_file())
        .map(PathBuf::from)
        .ok_or_else(|| "Run Instinct Chat from its repository checkout.".to_owned())
}

fn start(app: AppHandle) -> Result<ChildStdin, String> {
    let root = repo_root()?;
    let venv = root.join(if cfg!(windows) {
        ".venv/Scripts/python.exe"
    } else {
        ".venv/bin/python"
    });
    let python = std::env::var_os("INSTINCT_CHAT_PYTHON")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            if venv.is_file() {
                venv
            } else {
                "python".into()
            }
        });

    let mut cmd = Command::new(python);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    let mut child = cmd
        .current_dir(root)
        .args(["-u", "-m", "scripts.desktop_chat.worker"])
        .env("PYTHONUTF8", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Could not start Python. Set INSTINCT_CHAT_PYTHON. {e}"))?;
    let input = child.stdin.take().unwrap();
    let output = child.stdout.take().unwrap();
    std::thread::spawn(move || {
        for line in BufReader::new(output).lines().map_while(Result::ok) {
            if let Ok(event) = serde_json::from_str::<Value>(&line) {
                let _ = app.emit("chat", event);
            }
        }
        let _ = child.wait();
        let _ = app.emit("chat", json!({"event":"exit"}));
    });
    Ok(input)
}

// One private pipe per window. Closing the app closes stdin, which requests
// cooperative cancellation and model cleanup in the inference worker.
#[tauri::command(async)]
fn send(app: AppHandle, worker: State<'_, Worker>, request: Value) -> Result<(), String> {
    let mut pipe = worker.0.lock().map_err(|e| e.to_string())?;
    if pipe.is_none() {
        *pipe = Some(start(app)?);
    }
    if let Err(e) = writeln!(pipe.as_mut().unwrap(), "{request}") {
        *pipe = None;
        return Err(format!(
            "Inference worker unavailable. Retry to restart it. {e}"
        ));
    }
    Ok(())
}

fn main() {
    tauri::Builder::default()
        .manage(Worker::default())
        .invoke_handler(tauri::generate_handler![send])
        .run(tauri::generate_context!())
        .expect("Could not start Instinct Chat");
}
