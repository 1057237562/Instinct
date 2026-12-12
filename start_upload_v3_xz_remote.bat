@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1

echo ============================================================================
echo  Instinct V3 50B WSD - Resumable XZ Shard Uploader (Byte-Level + SHA-256)
echo ============================================================================
echo  Default: Stage 1 Stable (dataset\pretrain_v3_wsd_stable_40b_xz, 75 shards)
echo           -^> root@connect.westc.seetacloud.com:11015 (16 parallel streams)
echo              /root/autodl-tmp/dataset/pretrain_v3_wsd_stable_40b_xz
echo.
echo  Examples:
echo    start_upload_v3_xz_remote.bat                     (upload Stable 40B, 16 workers)
echo    start_upload_v3_xz_remote.bat --stage decay       (upload Decay 16K v2 12B, 16 workers)
echo    start_upload_v3_xz_remote.bat --stage decay_10b   (upload legacy Decay 10B 4K)
echo    start_upload_v3_xz_remote.bat --workers 4         (override parallelism)
echo    start_upload_v3_xz_remote.bat --start-shard 3     (resume from shard 3)
echo.
echo  Tip: Safe to Ctrl-C anytime; re-running resumes mid-shard from exact byte
echo       offset and verifies remote SHA-256 before committing each shard.
echo ============================================================================
echo.

python scripts\upload_xz_shards_remote.py --workers 16 %*
set EXIT_CODE=%ERRORLEVEL%
echo.
if %EXIT_CODE% NEQ 0 (
    echo [EXIT %EXIT_CODE%] Upload stopped or interrupted. Re-run this .bat to resume from exact byte offset.
) else (
    echo [DONE] Upload finished and verified!
)
pause
exit /b %EXIT_CODE%
