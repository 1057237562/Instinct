@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1

rem Pass CLI invocations directly through (supports --help, --jupyter-url, --push-url, etc.)
if not "%~1"=="" goto :run_cli

echo ============================================================================
echo  Instinct V3 WSD - Stage 1 Checkpoint Parallel Downloader (SHA-256 Verified)
echo ============================================================================
echo  Target : /root/autodl-tmp/stage1_final/ (step 3,246,744, 39.89B tokens)
echo    - out\pretrain_v3_wsd_stable_ckpt5_1536.npz             (2.15 GiB weights)
echo    - checkpoints\pretrain_v3_wsd_stable_ckpt5_1536_resume.npz (6.15 GiB resume)
echo.
echo  Choose fast parallel download channel (16 concurrent 8 MiB chunk streams):
echo    [1] AutoDL JupyterLab HTTPS (FAST, 10-50+ MiB/s)
echo        Copy URL from AutoDL Console -^> JupyterLab (includes ?token=...)
echo    [2] AutoDL Outbound HTTP Push via SakuraFrp / Public Tunnel (FASTEST)
echo        Starts local receiver on port 7801; AutoDL pushes outbound at full speed
echo    [3] SSH Parallel Fallback (~0.1 MiB/s due to AutoDL SSH egress cap)
echo.
echo  Tip: Safe to Ctrl-C anytime; re-running resumes from exact verified 8 MiB
echo       chunks and even switches cleanly across channels without losing bytes.
echo ============================================================================
echo.

set "CH_ARG=jupyter"
set /p "CH_CHOICE=Select channel [1=Jupyter HTTPS (default), 2=HTTP Push, 3=SSH]: "
if "%CH_CHOICE%"=="2" set "CH_ARG=push"
if "%CH_CHOICE%"=="3" set "CH_ARG=ssh"

set "FILES_ARG=both"
set /p "F_CHOICE=Files to download [1=Both 8.3 GiB (default), 2=Weights only 2.15 GiB]: "
if "%F_CHOICE%"=="2" set "FILES_ARG=weights"

echo.
python scripts\download_remote_checkpoint.py --stage stage1 --channel %CH_ARG% --files %FILES_ARG% --workers 16
set EXIT_CODE=%ERRORLEVEL%
goto :finish

:run_cli
python scripts\download_remote_checkpoint.py --stage stage1 --workers 16 %*
set EXIT_CODE=%ERRORLEVEL%
if /i "%~1"=="--help" exit /b %EXIT_CODE%
if /i "%~1"=="-h" exit /b %EXIT_CODE%

:finish
echo.
if %EXIT_CODE% NEQ 0 (
    echo [EXIT %EXIT_CODE%] Download stopped or interrupted. Re-run this .bat to resume from verified chunks.
) else (
    echo [DONE] Stage 1 checkpoint download completed and SHA-256 verified!
)
if "%~1"=="" pause
exit /b %EXIT_CODE%
