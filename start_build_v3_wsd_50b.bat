@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set TOKENIZERS_PARALLELISM=false
set HF_ENDPOINT=https://hf-mirror.com

echo ============================================================================
echo  Instinct V3 50B WSD Pretraining Dataset Builder (40B Stable + 10B Decay)
echo  Tokenizer : model_v3/tokenizer.json (24,576 vocab, max 4096 V3 tokens)
echo  Decontam  : LCB v6 (1055) + HumanEval+ (164) + MBPP+ (378) + GSM8K (1319)
echo  Endpoint  : %HF_ENDPOINT%
echo ============================================================================
echo.
echo  Tip: Create dataset\v3_wsd_50b\.pause_request to pause cleanly after the
echo       current wave. Re-running this .bat resumes automatically from the
echo       last completed shard.
echo.

if not exist "scripts\data_builder\v3_wsd_builder\target\release\v3_wsd_builder.exe" (
    echo [Setup] Building Rust v3_wsd_builder release binary...
    cargo build --release --offline --manifest-path scripts\data_builder\v3_wsd_builder\Cargo.toml
    if errorlevel 1 (
        echo [ERROR] Failed to build v3_wsd_builder.
        pause
        exit /b 1
    )
)

if not exist "dataset_compiler\target\release\dataset_compiler.exe" (
    echo [Setup] Building Rust dataset_compiler release binary...
    cargo build --release --offline --manifest-path dataset_compiler\Cargo.toml
    if errorlevel 1 (
        echo [ERROR] Failed to build dataset_compiler.
        pause
        exit /b 1
    )
)

if not exist "dataset\v3_wsd_50b\plan.json" (
    echo [Setup] Generating 50B WSD plan...
    python scripts\data_builder\v3_wsd_plan.py
    if errorlevel 1 (
        echo [ERROR] Failed to generate plan.json.
        pause
        exit /b 1
    )
)

if not exist "dataset\v3_wsd_50b" mkdir "dataset\v3_wsd_50b"

echo [Start] Launching resumable 50B V3 WSD pipeline (32 download workers)...
python scripts\data_builder\build_v3_wsd_50b.py --hf-endpoint https://hf-mirror.com --download-workers 32 --rust-threads 24 --sort-concurrency 4 --delete-raw-after-clean %*
set EXIT_CODE=%errorlevel%

echo.
if "%EXIT_CODE%"=="0" (
    echo [SUCCESS] 50B V3 WSD dataset build complete!
    echo   Stage 1 (Stable 40B): dataset\pretrain_v3_wsd_stable_40b.parquet
    echo   Stage 2 (Decay  10B): dataset\pretrain_v3_wsd_decay_10b.parquet
    echo   Summary report      : dataset\pretrain_v3_wsd_50b.summary.json
) else (
    echo [STOPPED/ERROR] Pipeline exited with code %EXIT_CODE%.
    echo Re-run start_build_v3_wsd_50b.bat to resume from the last completed shard.
)
pause
exit /b %EXIT_CODE%
