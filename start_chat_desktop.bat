@echo off
setlocal
cd /d "%~dp0"
if /i "%~1"=="--help" (
    echo Usage: start_chat_desktop.bat [--build]
    echo Open Instinct Chat. --build recompiles the desktop app first.
    exit /b 0
)
set "APP=scripts\desktop_chat\target\release\instinct-chat.exe"
if /i "%~1"=="--build" goto build
if exist "%APP%" goto launch
:build
cargo build --release --locked --manifest-path scripts\desktop_chat\Cargo.toml
if errorlevel 1 (
    echo Could not build Instinct Chat. Check the Rust toolchain and WebView2 installation.
    pause
    exit /b 1
)
:launch
start "" "%APP%"
