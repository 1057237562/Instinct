@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set HF_HUB_DISABLE_XET=1
set HF_HUB_DISABLE_TELEMETRY=1

set TARGET_DIR=%~dp0models\teachers\openbmb\MiniCPM5-2B

echo ============================================================================
echo  Download OPD Teacher Model: openbmb/MiniCPM5-2B (~5.04 GB, Apache-2.0)
echo  Target Folder : %TARGET_DIR%
echo  (Flat layout - drop manual model-00000-of-00001.safetensors right here)
echo ============================================================================
echo.
echo  Examples (optional args):
echo    start_download_minicpm5_2b.bat
echo    start_download_minicpm5_2b.bat --proxy http://127.0.0.1:7890
echo    start_download_minicpm5_2b.bat --endpoint https://huggingface.co --proxy http://127.0.0.1:7890
echo    start_download_minicpm5_2b.bat --source modelscope
echo    start_download_minicpm5_2b.bat --verify-existing
echo.
echo  Note: Downloads are chunk-resumable (16 MiB bitmap under _tmp\) and
echo        SHA-256 verified. Press Ctrl+C anytime and re-run to resume.
echo.

if "%~1"=="" (
    echo  Select download source:
    echo    [1] hf-mirror.com ^(default, with huggingface.co fallback^)
    echo    [2] huggingface.co direct
    echo    [3] ModelScope ^(fast CN CDN; requires `pip install modelscope`^)
    echo    [4] Custom HTTP proxy + huggingface.co ^(e.g. http://127.0.0.1:7890^)
    echo.
    set /p CHOICE="Choose [1-4, Enter=1]: "
    if "!CHOICE!"=="" set CHOICE=1
    if "!CHOICE!"=="1" (
        python -u scripts\download_opd_teacher.py --endpoint https://hf-mirror.com --allow-hf-fallback --workers 16
    ) else if "!CHOICE!"=="2" (
        python -u scripts\download_opd_teacher.py --endpoint https://huggingface.co --workers 16
    ) else if "!CHOICE!"=="3" (
        python -u scripts\download_opd_teacher.py --source modelscope
    ) else if "!CHOICE!"=="4" (
        set /p PROXY_URL="Enter proxy URL (default http://127.0.0.1:7890): "
        if "!PROXY_URL!"=="" set PROXY_URL=http://127.0.0.1:7890
        python -u scripts\download_opd_teacher.py --endpoint https://huggingface.co --proxy "!PROXY_URL!" --workers 16
    ) else (
        echo [ERROR] Invalid choice: !CHOICE!
        pause
        exit /b 1
    )
) else (
    set "EXTRA_FB=--allow-hf-fallback"
    for %%A in (%*) do (
        if /I "%%~A"=="--endpoint" set "EXTRA_FB="
        if /I "%%~A"=="--source" set "EXTRA_FB="
        if /I "%%~A"=="--allow-hf-fallback" set "EXTRA_FB="
    )
    python -u scripts\download_opd_teacher.py !EXTRA_FB! %*
)

set EXIT_CODE=%errorlevel%
echo.
if "%EXIT_CODE%"=="0" (
    echo [SUCCESS] MiniCPM5-2B is ready in %TARGET_DIR%!
    echo   Use directly in train_opd.py with:
    echo     --teacher_model openbmb/MiniCPM5-2B --local_files_only 1
) else (
    echo [STOPPED/ERROR] Exited with code %EXIT_CODE%. Re-run this .bat to resume.
)
pause
exit /b %EXIT_CODE%
