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
        .args(["-u", "scripts/desktop_chat/worker.py"])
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
    let mut line = request.to_string();
    line.push('\n');
    if let Err(e) = pipe.as_mut().unwrap().write_all(line.as_bytes()) {
        *pipe = None;
        return Err(format!(
            "Inference worker unavailable. Retry to restart it. {e}"
        ));
    }
    Ok(())
}

fn desktop() -> tauri::Builder<tauri::Wry> {
    tauri::Builder::default()
        .manage(Worker::default())
        .invoke_handler(tauri::generate_handler![send])
}

fn main() {
    desktop()
        .run(tauri::generate_context!())
        .expect("Could not start Instinct Chat");
}

#[cfg(windows)]
#[test]
#[ignore = "requires WebView2 and the project's Python environment"]
fn desktop_startup() {
    use tauri::Listener;
    let mut context = tauri::generate_context!();
    context.config_mut().identifier.push_str(".test");
    context.config_mut().app.windows[0].visible = false;
    let app = desktop()
        .any_thread()
        .setup(|app| {
            let handle = app.handle().clone();
            app.once("startup-verified", move |_| handle.exit(0));
            let handle = app.handle().clone();
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_secs(25));
                handle.exit(1);
            });
            Ok(())
        })
        .on_page_load(|webview, payload| {
            if payload.event() == tauri::webview::PageLoadEvent::Finished {
                webview
                    .eval(include_str!("../../../tests/desktop_chat_ui.js"))
                    .unwrap();
            }
        })
        .build(context)
        .unwrap();
    assert_eq!(
        app.run_return(|_, _| {}),
        0,
        "No reply from the embedded chat UI"
    );
}
