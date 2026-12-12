@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1

echo ============================================================================
echo  Instinct V3 WSD - Stage 2 Decay 16K v2 XZ Shard Uploader (SHA-256 Verified)
echo ============================================================================
echo  Default: Stage 2 Decay 16K v2 (dataset\pretrain_v3_wsd_decay_16k_v2_xz,
echo           12.00B tokens, max_tokens=16384, 23 shards, 10.58 GiB)
echo           -^> root@connect.westc.seetacloud.com:11015 (16 parallel streams)
echo              /root/autodl-tmp/dataset/pretrain_v3_wsd_decay_16k_v2_xz
echo.
if exist "dataset\pretrain_v3_wsd_decay_16k_v2_xz\manifest.json" (
    python -c "import json; m=json.load(open('dataset/pretrain_v3_wsd_decay_16k_v2_xz/manifest.json', encoding='utf-8')); sh=m['shards']; gb=sum(int(s['compressed_bytes']) for s in sh)/(1024**3); print('  Local  : {} shards, {:.2f}B tokens, {:.2f} GiB (eos_id={}, xz-{})'.format(len(sh), m['total_tokens']/1e9, gb, m.get('eos_id'), m.get('xz_level')))"
) else (
    echo  Local  : NOT BUILT YET - run start_build_v3_decay_16k_v2.bat first
    echo           ^(or pass --stage decay_10b for the legacy 10B 4K shards^)
)
echo.
echo  Examples:
echo    start_upload_v3_decay_xz_remote.bat                   (upload Decay 16K v2, 16 workers)
echo    start_upload_v3_decay_xz_remote.bat --workers 8       (override parallelism)
echo    start_upload_v3_decay_xz_remote.bat --start-shard 3   (resume from shard 3)
echo    start_upload_v3_decay_xz_remote.bat --stage decay_10b (legacy 10B 4K decay shards)
echo    start_upload_v3_decay_xz_remote.bat --local-dir ... --remote-dir ...
echo.
echo  Auth: Reads INSTINCT_SSH_PW env var if set, otherwise prompts interactively.
echo  Tip : Safe to Ctrl-C anytime; re-running resumes mid-shard from exact byte
echo        offset and verifies remote SHA-256 before committing each shard.
echo ============================================================================
echo.

python scripts\upload_xz_shards_remote.py --stage decay --workers 16 %*
set EXIT_CODE=%ERRORLEVEL%
echo.
if %EXIT_CODE% NEQ 0 (
    echo [EXIT %EXIT_CODE%] Upload stopped or interrupted. Re-run this .bat to resume from exact byte offset.
) else (
    echo [DONE] Decay 16K v2 shards upload finished and verified!
)
pause
exit /b %EXIT_CODE%
