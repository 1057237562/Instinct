@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set TOKENIZERS_PARALLELISM=false
if not defined HF_ENDPOINT set "HF_ENDPOINT=https://hf-mirror.com"

set "CATALOG_JSON=dataset\v3_wsd_50b\catalog_decay_16k_v2.json"
set "PLAN_JSON=dataset\v3_wsd_50b\plan_decay_16k_v2.json"
set "STABLE_PARQUET=dataset\pretrain_v3_wsd_stable_40b.parquet"
set "STABLE_FP128=dataset\v3_wsd_50b\decay_16k_v2\staging\stable_fp128.bin"
set "OCR_QUESTIONS=dataset\v3_wsd_50b\staging\ocr_hydrate\ocr_questions.jsonl"
set "OUT_PARQUET=dataset\pretrain_v3_wsd_decay_16k_v2.parquet"
set "OUT_REPORT=dataset\pretrain_v3_wsd_decay_16k_v2.report.json"
set "VERIFY_FLAG=dataset\v3_wsd_50b\decay_16k_v2\decay.verified.json"
set "OUT_XZ_DIR=dataset\pretrain_v3_wsd_decay_16k_v2_xz"
set "PAUSE_FILE=dataset\v3_wsd_50b\.pause_request"
set "RUST_BUILDER=scripts\data_builder\v3_wsd_builder\target\release\v3_wsd_builder.exe"
set "RUST_COMPILER=dataset_compiler\target\release\dataset_compiler.exe"

set "INFO_ONLY=0"
for %%A in (%*) do (
    if /I "%%~A"=="--help" set "INFO_ONLY=1"
    if /I "%%~A"=="-h" set "INFO_ONLY=1"
    if /I "%%~A"=="--dry-run" set "INFO_ONLY=1"
)

echo ============================================================================
echo  Instinct V3 WSD - Stage 2 Decay 16K v2 End-to-End Builder + XZ Packer
echo ============================================================================
echo  Target    : 12.0B tokens, max_tokens=16384 (11 components, Stable 40B frozen)
echo  Tokenizer : model_v3\tokenizer.json (24,576 vocab, BOS=1, EOS=2)
echo  Decontam  : LCB v6 (1055) + HumanEval+ (164) + MBPP+ (378) + GSM8K (1319)
echo  Endpoint  : !HF_ENDPOINT! (with automatic https://huggingface.co fallback)
echo  Outputs   : %OUT_PARQUET%
echo              -^> %OUT_XZ_DIR%\ (instinct-u16-bshuf-xz-v1, xz -6)
echo.
echo  Examples (for faster networks / proxies):
echo    start_build_v3_decay_16k_v2.bat
echo    start_build_v3_decay_16k_v2.bat --hf-endpoint https://huggingface.co
echo    start_build_v3_decay_16k_v2.bat --download-workers 64
echo    start_build_v3_decay_16k_v2.bat --dry-run
echo    set HTTPS_PROXY=http://127.0.0.1:7890 ^& start_build_v3_decay_16k_v2.bat --hf-endpoint https://huggingface.co
echo    set SKIP_XZ=1 ^& start_build_v3_decay_16k_v2.bat  (stop after Parquet verify)
echo.
echo  Resume: Fully piece-bitmap resumable (16 MiB chunks). Safe to Ctrl-C anytime
echo          and re-run in a faster network environment. To pause cleanly after the
echo          active piece, create %PAUSE_FILE%.
echo ============================================================================
echo.

if "!INFO_ONLY!"=="1" (
    python -u scripts\data_builder\build_v3_wsd_50b.py --plan "%PLAN_JSON%" --stage decay %*
    set EXIT_CODE=!errorlevel!
    echo.
    pause
    exit /b !EXIT_CODE!
)

if exist "%PAUSE_FILE%" (
    echo [PAUSED] Found %PAUSE_FILE%.
    echo Delete that file first, then re-run this .bat to resume.
    pause
    exit /b 1
)

rem Guard against two concurrent writers locking the same .part / .pieces.bin files.
powershell -NoProfile -Command "$p = Get-CimInstance Win32_Process -Filter 'Name=''python.exe''' | Where-Object { $_.CommandLine -match 'build_v3_wsd_50b\.py' -and $_.CommandLine -match 'plan_decay_16k_v2\.json' }; if ($p) { Write-Host ('[ERROR] Another decay_16k_v2 build is already running (PID: ' + (($p.ProcessId) -join ', ') + '). Stop/pause it first to avoid .part file lock conflicts.'); exit 2 }"
if errorlevel 2 (
    pause
    exit /b 2
)

if not exist "%RUST_BUILDER%" (
    echo [Setup 1/5] Building Rust v3_wsd_builder release binary...
    cargo build --release --manifest-path scripts\data_builder\v3_wsd_builder\Cargo.toml
    if errorlevel 1 goto :fail
)

if not exist "%RUST_COMPILER%" (
    echo [Setup 2/5] Building Rust dataset_compiler release binary...
    cargo build --release --manifest-path dataset_compiler\Cargo.toml
    if errorlevel 1 goto :fail
)

if not exist "%CATALOG_JSON%" (
    echo [Setup 3/5] Generating versioned catalog %CATALOG_JSON%...
    if exist "dataset\v3_wsd_50b\catalog.json" (
        python -u scripts\data_builder\v3_wsd_catalog.py --output "%CATALOG_JSON%" --merge-from dataset\v3_wsd_50b\catalog.json --only rstar_coder,ultradata_math_l3 --endpoint "!HF_ENDPOINT!" --allow-hf-fallback
    ) else (
        python -u scripts\data_builder\v3_wsd_catalog.py --output "%CATALOG_JSON%" --endpoint "!HF_ENDPOINT!" --allow-hf-fallback
    )
    if errorlevel 1 goto :fail
)

if not exist "%PLAN_JSON%" (
    echo [Setup 4/5] Generating versioned 12B 16K Decay plan %PLAN_JSON%...
    python -u scripts\data_builder\v3_wsd_plan.py --catalog "%CATALOG_JSON%" --base-plan dataset\v3_wsd_50b\plan.json --output "%PLAN_JSON%" --decay-tokens 12B --decay-max-tokens 16384 --version-prefix pretrain_v3_wsd_decay_16k_v2
    if errorlevel 1 goto :fail
)

if not exist "%STABLE_FP128%" (
    if exist "%STABLE_PARQUET%" (
        echo [Setup 5/5] Exporting Stable 40B 128-bit fingerprints via Rust ^(cross-stage dedup^)...
        if not exist "dataset\v3_wsd_50b\decay_16k_v2\staging" mkdir "dataset\v3_wsd_50b\decay_16k_v2\staging"
        "%RUST_BUILDER%" --threads 24 export-fp128 --input "%STABLE_PARQUET%" --output "%STABLE_FP128%"
        if errorlevel 1 goto :fail
    ) else (
        echo [WARN] %STABLE_PARQUET% not found; cross-stage fp128 dedup skipped ^(plan remains shard-disjoint^).
    )
)

set "EXCLUDE_ARG="
if exist "%STABLE_FP128%" set "EXCLUDE_ARG=--exclude-fp128 "%STABLE_FP128%""

set "OCR_ARG="
if exist "%OCR_QUESTIONS%" (
    set "OCR_ARG=--ocr-questions "%OCR_QUESTIONS%""
) else (
    echo [WARN] %OCR_QUESTIONS% not found; inline OCR2 placeholder hydration unavailable.
)

echo.
echo [Stage 1/3] Building ^& verifying 12B 16K Decay Parquet...
echo   Log: dataset\v3_wsd_50b\decay_16k_v2\build.log
python -u scripts\data_builder\build_v3_wsd_50b.py --plan "%PLAN_JSON%" --stage decay !EXCLUDE_ARG! !OCR_ARG! --hf-endpoint "!HF_ENDPOINT!" --allow-hf-fallback --download-workers 32 --rust-threads 24 --sort-concurrency 3 --delete-raw-after-clean %*
if errorlevel 1 goto :fail

if not exist "%OUT_PARQUET%" (
    echo [ERROR] Expected Parquet missing: %OUT_PARQUET%
    goto :fail
)
if not exist "%VERIFY_FLAG%" (
    echo [ERROR] Verification marker missing: %VERIFY_FLAG%
    goto :fail
)

if "%SKIP_XZ%"=="1" (
    echo.
    echo [DONE] Parquet verified at %OUT_PARQUET% ^(SKIP_XZ=1 set; skipped XZ packing^).
    pause
    exit /b 0
)

echo.
echo [Stage 2/3] Checking / packing lossless uint16 Byte-Shuffle + XZ shards ^(Rust tokenizer^)...
python -c "import json, pathlib, sys; rep=json.loads(pathlib.Path(r'%OUT_REPORT%').read_text(encoding='utf-8')); mp=pathlib.Path(r'%OUT_XZ_DIR%/manifest.json'); m=json.loads(mp.read_text(encoding='utf-8')) if mp.is_file() else None; ok=bool(m) and int(m.get('total_tokens',-1))==int(rep['total_tokens']) and int(m.get('eos_id',-1))==2 and int(m.get('vocab_size',-1))==24576 and all((mp.parent/s['filename']).is_file() and (mp.parent/s['filename']).stat().st_size==int(s['compressed_bytes']) for s in m.get('shards',[])); sys.exit(0 if ok else 1)" >nul 2>&1
if errorlevel 1 (
    python -u scripts\pack_xz_shards.py --input "%OUT_PARQUET%" --output "%OUT_XZ_DIR%" --tokenizer model_v3\tokenizer.json --rust-tokenizer --tokenizer-threads 24 --vocab-size 24576 --bos-id 1 --eos-id 2 --eos-policy ensure --tokens-per-shard 536870912 --xz-level 6 --threads 24 --shard-workers 2
    if errorlevel 1 goto :fail
) else (
    echo [skip] Verified XZ shards already exist in %OUT_XZ_DIR% matching report token count.
)

echo.
echo [Stage 3/3] Auditing exact token conservation ^& shard integrity...
python -c "import json, pathlib; rep=json.loads(pathlib.Path(r'%OUT_REPORT%').read_text(encoding='utf-8')); mp=pathlib.Path(r'%OUT_XZ_DIR%/manifest.json'); m=json.loads(mp.read_text(encoding='utf-8')); sh=m['shards']; mt=int(m['total_tokens']); rt=int(rep['total_tokens']); assert mt==rt, 'token mismatch: xz={} vs report={}'.format(mt, rt); assert int(m['eos_id'])==2 and int(m['vocab_size'])==24576; bad=[s['filename'] for s in sh if not ((mp.parent/s['filename']).is_file() and (mp.parent/s['filename']).stat().st_size==int(s['compressed_bytes']))]; assert not bad, 'bad shards: {}'.format(bad); gb=sum(int(s['compressed_bytes']) for s in sh)/(1024**3); print('[VERIFIED] rows={:,} | tokens={:,} ({:.3f}B, diff=0) | shards={} | size={:.2f} GiB'.format(int(rep['total_rows']), mt, mt/1e9, len(sh), gb))"
if errorlevel 1 goto :fail

echo.
echo ============================================================================
echo  [SUCCESS] Stage 2 Decay 16K v2 build ^& XZ packing complete.
echo    Parquet  : %OUT_PARQUET%
echo    Report   : %OUT_REPORT%
echo    XZ Dir   : %OUT_XZ_DIR%\
echo    Next step: run start_upload_v3_decay_xz_remote.bat to upload to AutoDL
echo ============================================================================
pause
exit /b 0

:fail
set EXIT_CODE=%errorlevel%
if "%EXIT_CODE%"=="0" set EXIT_CODE=1
echo.
echo [STOPPED/ERROR] Exited with code %EXIT_CODE%.
echo Re-run start_build_v3_decay_16k_v2.bat anytime to resume from the exact 16 MiB piece bitmap.
pause
exit /b %EXIT_CODE%
