# Instinct Chat for Windows

Double-click `start_chat_desktop.bat` in the repository root. It builds the Tauri
app if the executable is missing. Use `start_chat_desktop.bat --build` after
changing the Rust shell, frontend or icon. The executable can also be opened
directly from `scripts/desktop_chat/target/release/instinct-chat.exe`.

The app uses WebView2 and a private Python child process. No HTTP server, browser
tab, API key or Node runtime is required. Keep the executable in the checkout.
Building requires Cargo with a working Windows linker. For inference, install the
repository's Python dependencies and PyTorch. The shell uses
`INSTINCT_CHAT_PYTHON`, then the repository's `.venv`, then `python` on PATH.

## Chat

- Open the model menu to choose a local checkpoint. The first message loads it.
  When no previous selection is available, the newest SFT PTH is preferred, then
  the newest discovered checkpoint. Switching weights releases the previous
  model on the next send. The model menu also supports explicit unload.
- Chat scans `out/` and `checkpoints/` recursively, excluding hidden and archive
  folders and PTH resume files. PTH uses the matching sidecar and the existing
  chat config fallback. Native NPZ files supply their own configuration and
  model tensors. Loading never writes converted files or restores an optimizer.
- Both formats use the repository's PyTorch inference runtime, with fused
  kernels, static KV and decode warmup on supported CUDA models. The default
  `INSTINCT_INFERENCE_COMPILE=auto` can be changed to `full` or `off`. Set
  `CUDA_VISIBLE_DEVICES=-1` before launching to force CPU. No model loads at startup.
- Enter sends, Shift+Enter inserts a newline, and Esc requests cancellation at
  the next token block. Ctrl+N opens a chat and Ctrl+K searches local history.
- While a reply streams, scroll up in the chat or the reasoning panel to pause
  automatic scrolling there. Scroll back to the bottom to follow new text.
- Hover over a chat or focus it with Tab to archive or delete it. Open
  **Archived** to restore a chat to **Recent**. Archived chats remain searchable.
  Deletion requires confirmation and leaves original files on disk.
- The chat menu also offers rename and Markdown export. Chats and settings
  persist in the local WebView profile. They are not encrypted by the app.

## Agent

Turn on Agent in the composer. Choose allowed actions in **Agent tools**.
Supported actions include arithmetic, time, checklists, creating downloadable
Markdown notes, and reading or searching attached UTF-8 text and code. Only
attachments in the current chat are available. Files remain in memory until
removed or the app closes. Model replies and tool results may save excerpts
in chat history. Ordinary chat includes the full attached text in the prompt.

The model can issue structured tool calls and use their results in further
steps. Each turn has a shared output budget, up to eight tool rounds and twelve
calls. Capability depends on the checkpoint. A standalone fenced JSON proposal
matching an enabled tool can be run manually. Fenced examples never execute
automatically. The worker offers no shell, unrestricted file access or network tools.

Review a proposed checklist and choose **Use plan** to display it as a task plan.
This records the steps without performing them. The card highlights the next step
and shows the latest progress reported in that reply. Copying or exporting the
reply includes a Markdown checklist. **View JSON** reveals the tool data.

## Checks from the repository root

```powershell
python -m pytest tests/test_desktop_chat.py tests/test_stream_metrics.py tests/test_chat_native.py tests/test_chat_generation.py tests/test_chat_tools.py tests/test_convert_cublas_checkpoint.py --skip-gpu
cargo test --release --locked --manifest-path scripts/desktop_chat/Cargo.toml -- --ignored
```

The Windows test opens an invisible, separate WebView2 profile. It checks the
model list, logo, Agent toggle, generation halo, reasoning, code copying, chat
history and incremental rendering across tool calls and cancellation without
loading model weights.
