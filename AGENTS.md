# Instinct Agent Instructions

## What this is
Instinct is a single-GPU language-model training and inference project with V1/V2 Dense and MoE configurations, plus linear-attention and RecurrsiveInstinct backbones. All core algorithms (Dense/MoE Transformer, Pretrain, SFT, LoRA, DPO, PPO, GRPO, CISPO, Agentic RL, KD) are implemented in pure PyTorch — no `trl`/`peft` abstractions. Rust tools handle dataset compilation and the AutoDL data/training relay.

Last checked against the working tree on **2026-10-23**. Treat executable code,
checkpoint sidecars and the shared template catalog as the source of truth for
current behavior. Historical experiment numbers describe their recorded model,
hardware and precision; partial JSON reports do not establish a completed run.

## Before making changes

- **Never end a training process without saving its current progress first.**
  Requests to stop, pause, restart, or finish a diagnostic training run must use
  the trainer's save-and-pause flow. Wait for the accumulated optimizer update,
  save the full resume state (weights, optimizer, scaler and data cursor), and
  verify the successful save and matching checkpoint before reporting it stopped.
  An older checkpoint does not satisfy this rule. Do not use `Stop-Process`,
  `taskkill`, `kill`, `terminate`, or an exception-based benchmark exit to discard
  unsaved training progress. If saving fails or is blocked, keep the process
  alive when possible and report the problem instead of forcing termination.
- Inspect `git status --short` and relevant diffs first. Preserve existing local
  changes, including untracked source files; do not reset panel state or templates.
- Keep data, weights, resume states, runtime credentials and large generated
  traces out of commits. Inspect `.gitignore` before creating new output paths.
- Keep routine investigation and configuration checks CPU-only. Run GPU benchmarks
  with training paused, and record the actual model, batches, precision and warmup
  window when reporting performance.
- Update the smallest relevant surface and run its focused checks. Changes to
  trainer arguments or shipped presets also require WebUI/relay parity checks
  described below; do not copy defaults into a second catalog.

## Recorded badcases (do not repeat)

Keep this section near the top of `AGENTS.md` so prompt truncation never hides it.

### 1. 2026-12-08 — PowerShell 5.1 quote stripping over `ssh.exe` triggered AutoDL `shutdown` during live Stage 1 pretraining
- **What happened**: A read-only inspection ran `ssh ... $cmd` from Windows PowerShell 5.1 where `$cmd` contained `ps -ef | grep -E "python|train_cublas|v3_|shutdown|supervisor|launch|run_"`. PowerShell 5.1 does **not** escape embedded `"` when building the Win32 command line for native `.exe` binaries (`ssh.exe`). The inner double quotes were stripped before reaching remote `bash`, turning the regex into an unquoted pipeline: `ps -ef | grep -E python | train_cublas | v3_ | shutdown | ...`. On AutoDL containers, `/usr/bin/shutdown` takes effect **immediately** even with zero arguments (no `+1 min` systemd grace window), powering off the container and killing the live V3 1B Stage 1 training process without saving unsaved steps.
- **Mandatory rules for remote SSH from Windows PowerShell 5.1**:
  1. **Never pass embedded double quotes, regex pipes (`|`), `;`, `$()`, backticks, or multi-line shell scripts in a raw PowerShell variable argument to `ssh.exe`** (or any other native `.exe`).
  2. **Filter locally for read-only inspection**: run minimal, pipe-free remote commands (e.g., `ps -ef`, `cat <path>`, `ls -lh <dir>`, `df -h <path>`) and filter output locally with PowerShell `Select-String` or Python.
  3. **Never include destructive command names** (`shutdown`, `poweroff`, `reboot`, `halt`, `kill`, `pkill`, `killall`, `rm`) inside remote `grep`/`awk`/`sed` patterns on a live training host; match locally instead.
  4. **When a multi-step remote command is genuinely required**, encode the UTF-8 LF script as ASCII base64 (`[A-Za-z0-9+/=]`, zero shell metacharacters) and run it via Python `subprocess.run(["ssh", ..., f"printf %s {b64} | base64 -d | bash"])` — and always log/check `$LASTEXITCODE` / return code without swallowing stderr in `try/finally`.
  5. **Treat AutoDL `/usr/bin/shutdown` as instant hard power-off** with zero grace period and no trainer pause/save hook.

### 2. 2026-12-08 — Unescaped `->` and missing space before `%*` in Windows `.bat` launchers
- **What happened**: `start_upload_v3_xz_remote.bat` had `echo -> root@connect.westc.seetacloud.com:11015` (unescaped `>` created a stray empty `root@connect.westc.seetacloud.com` file via NTFS alternate data stream redirection) and `--workers 16%*` (concatenated `--workers 16--stage decay` whenever CLI flags were passed).
- **Mandatory rule**: In `.bat` `echo` lines, always escape `>`, `<`, `|`, and `&` with `^` (`-^>`). Always put a space before `%*` (`--flag value %*`). Smoke-test new/edited `.bat` files with `cmd /c "echo.| <script>.bat --help"` and verify no stray files were created.

### 3. 2026-12-27 — Remote AutoDL `venv` Triton `3.4.0` vs CUDA `13.0` & `/dev/shm` `noexec`
- **What happened**: Running `eval_lcbv6.py`, `train_code_rlvr.py`, or `train_opd.py` with `/root/instinct-runtime/venv/bin/python` picks up stale `triton 3.4.0` against `miniconda3`'s `torch 2.12.1+cu130`, crashing during JIT compile with `RuntimeError: Triton only support CUDA 10.0 or higher, but got CUDA version: 13.0`. Also, `/dev/shm` is mounted `noexec`, so `nohup /dev/shm/.../script.sh` fails with `Permission denied`.
- **Mandatory rules**:
  1. For remote Triton-JIT inference/RLVR/OPD (`eval_lcbv6.py`, `train_code_rlvr.py`, `train_opd.py`), run `/root/miniconda3/bin/python` with `PYTHONPATH=/root/miniconda3/lib/python3.12/site-packages:/root/instinct-runtime/venv/lib/python3.12/site-packages:/root/autodl-tmp` (selects `triton 3.7.1`). Native `train_cublas.py` continues to use `/root/instinct-runtime/venv/bin/python`.
  2. Always invoke scripts under `/dev/shm` via `bash /dev/shm/.../script.sh` (or place executable launchers in `/root/instinct-runtime/`).

### 4. 2026-12-28 — Single-draw `T=0.6` `latest175` outlier (`Stage 4B s100` `50/175`) caused false-rejection of strong checkpoints
- **What happened**: The same `Stage 4B s100` checkpoint (`sha256: 952ad8361ae3...`) scored **`50/175 (28.57%)`** on a single standalone `T=0.6, n=1` `latest175` draw, but only **`23.66%` (`207/875` = `41.4/175` mean; `pass@5 = 31.43%`)** on `n=5`, **`39/175 (22.29%)`** inside `full1055`, and **`36/175 (20.57%)`** on greedy `T=0`. Treating that lucky `+4.9 pp` outlier as the bar caused several strong candidates (`42–47/175` on `n=1` `T=0.6`, above `s100`'s true `41.4/175` mean — e.g. `soup60_4b100_40_4cv2_15`, `opd_v2_cycle2_step00050/151`, `rlvr_v3_stage4c(_v2)_step00015`) to look like regressions and get retired prematurely.
- **Mandatory rules**:
  1. **Lock every checkpoint selection gate to deterministic greedy (`T=0, seed=42`)** on `latest175` (`nothink@4K` + `think@16K`) **plus `pass@5` (`--num_samples 5 --temperature 0.6 --k 1,5`)** for low-variance sampled verification, and **`full1055`** for final promotion.
  2. **Never reject, discard, or retire a checkpoint based on a single `T=0.6, n=1` `latest175` draw**, and never compare an `n=5` or greedy score against an `n=1` sampled high-water mark.

### 5. 2026-12-29 — RTX 5070 Ti 16K evaluation loses work when the KV cache fills

- **New local Instinct V3 1B dense LCBv6 runs** on the 16 GiB RTX 5070 Ti use BF16, paged MXFP8 KV and `--batch_nothink 64 --batch_think16k 32 --wasi_workers 10`. These are the local probe helper defaults. Pass them explicitly to `scripts/eval_lcbv6.py`. Remote RTX 5090 16K evaluation stays at batch 48.
- **Keep comparison batches fixed.** Finish and reproduce SSP Stage 1 p0200 through final at 64/48, including sampled 16K. Use fresh tags or output prefixes for batch changes. The evaluator's resume and reuse checks do not distinguish batch sizes. Re-evaluate the baseline at the new batch before comparing checkpoints.
- **Why 32 is provisional.** At 48 slots, 48 full 16K contexts need 18.56 GiB for KV alone. When pages run out, `model/mxfp8_cache.py` restarts unfinished answers. CPU replay of the four SSP greedy milestones estimated 72–80 restarts at 48 slots and 11–14 at 32. Benchmark 30 and 32 on an idle GPU with the same checkpoint, split and decoding settings. Compare completed-run `inference.json` throughput and logged page-pressure preemptions. Progress lines count only finished answers.

## Project layout

Four categories; root entry points (`eval_llm.py`, `eval_*.py`, `run_recurrsive.py`,
`run_linear.py`, `trainer/train_*.py`, `start_*.bat`) are stable public paths — do not
move them, and keep importable code under `scripts.*` / `trainer.*`.

```
# ── Training code ────────────────────────────────────────────────────
model/          # Model definition (InstinctConfig, InstinctForCausalLM, LoRA),
                # RecurrsiveInstinct/linear backbones, inference runtime, tokenizer files
trainer/        # All training scripts (pretrain, SFT, LoRA, DPO, PPO, GRPO, Agent RL, KD, tokenizer)
                # + shared infra: trainer_cli.py, trainer_utils.py, training_pipeline.py,
                #   streaming_pretrain.py, packing_transition.py, training_eta.py,
                #   training_profiler.py, rollout_engine.py, compile_cache.py
                # + batched_muon.py / muon_kernels.py, autotune*, config_*.json, recipes/, profiles/
run_recurrsive.py / run_linear.py   # Alternate-topology wrappers (root)
scripts/train_instinct_v2.ps1       # V2 Dense launcher

# ── Data acquisition & build ─────────────────────────────────────────
scripts/data_loader/   # Training dataset loaders, source resolution, packing, and caching
scripts/data_builder/  # Offline dataset collection, generation, cleaning, and audit utilities
                       # + l3_builder/ Rust corpus builder (cargo build inside that directory)
dataset_compiler/      # Rust tool: compile JSONL corpora into Parquet (see its README.md)
data_relay/            # Rust relay server: run download/cleaning scripts, auto-boot AutoDL in
                       # no-GPU mode, transfer via HTTP pull (default)/SFTP/Jupyter, disk quota;
                       # prebuilt Windows binaries live in data_relay/bin/ (ignored)
dataset/               # Dataset corpora (data ignored), provenance, and audit reports (tracked)

# ── Artifacts & checkpoints (git-ignored) ────────────────────────────
out/            # Inference weights out/{weight}_{dim}{_moe}.pth + matching .json
checkpoints/    # Full resume states checkpoints/{weight}_{dim}{_moe}_resume.pth + .json;
                # checkpoints/_archive/ keeps retired/duplicate artifacts (archive, never delete)
eval/           # Evaluation artifacts and runs
experiments/results|data/   # Experiment outputs
profiler_traces/ trainer/logs/ tmp/   # Traces, trainer + shutdown-monitor logs, scratch
.relay_training/ .relay_code_sync/    # Relay-managed training state/backups

# ── Tools & entry points ─────────────────────────────────────────────
scripts/        # Inference, API server, Chat/Config/Eval WebUI, model conversion, monitoring,
                # autotune panel, data tooling (importable as scripts.*)
eval_llm.py     # CLI inference script
eval_*.py       # GSM8K, HumanEval, HumanEval OJ, pass@K, batch and report helpers
                # LiveCodeBench generation/evaluation is in eval_llm.py; artifacts land in eval/
start_*.bat     # Root launchers (Config/Chat/Eval WebUI, API, data relay)

# ── Docs & tests ─────────────────────────────────────────────────────
tests/          # Pytest suite; `gpu` marker = needs CUDA
experiments/    # Perf/research experiment scripts (lambda sweeps, synthetic data, plots);
                #   probes/ keeps retired one-off diagnostics
docs/           # Pipeline/cache, packed attention, Muon precision, autotune and evaluation docs
                # + docs/architecture/ (HTML architecture/tour pages) + docs/reports/ (dated reports)
```

Put new files into the matching category: training code in `trainer/`/`model/`,
data code in `scripts/data_*`/`dataset_compiler/`/`data_relay/`, tools in `scripts/`,
and generated outputs only in the ignored artifact directories. See
`docs/repo_layout.md` for the full map and cleanup rules.

## Essential commands

### Implementation selection: multithreaded Rust by default

- Default to **multithreaded Rust** when selecting or building tools for CPU/I/O-intensive work, especially dataset collection, cleaning, merging, global shuffling, deduplication, format conversion, hashing, and large-file processing.
- **Inspect and reuse existing repository tools first.** Do not create duplicate Python scripts or wrappers for capabilities already provided by a Rust tool. In particular, JSONL-to-Parquet compilation, inspection, and verification must use the existing `dataset_compiler` CLI directly, with its supported thread controls; do not implement another Python conversion pipeline.
- Do not choose a single-threaded Python implementation merely because a reusable script already exists. Inspect the data size and bottleneck before launching a large job, and use bounded-memory Rust workers with an appropriate thread count.
- Verify actual parallelism in the hot path using active worker CPU time and throughput. A `--threads N` flag or an N-thread pool alone does not establish end-to-end parallel execution; identify serial compression/writing stages and report their limits accurately.
- Python may orchestrate native tools or provide interfaces that require Python. Keep existing pure-PyTorch model/training algorithms in their established stack; move standalone data-processing hot paths into multithreaded Rust.
- Preserve complete records and metadata, make random seeds reproducible, validate row/token conservation and file integrity, and retain progress logs. When replacing a slow running implementation, reuse validated intermediate files where possible.

### Training (all run from repo root)
```bash
# Single GPU
python trainer/train_pretrain.py
python trainer/train_full_sft.py

# Multi-GPU (DDP)
torchrun --nproc_per_node N trainer/train_pretrain.py
torchrun --nproc_per_node N trainer/train_full_sft.py
```

- Bare trainer defaults still select the legacy 8-layer Dense model. For a named
  model, use the Config WebUI command preview or a matching launcher; CLI defaults
  such as hidden size, layer count, precision and checkpointing can override JSON.
- V2 Dense launcher (PowerShell, from repo root):
  `./scripts/train_instinct_v2.ps1 -DataPath ./dataset/pretrain_x.parquet`.
  It reads the shared **Instinct V2** recipe, sets UTF-8 and starts a new run.
  It is not the separate fixed-budget recipe or a resume launcher.

### Precision knobs (all 8 trainers + WebUI)
- `--dtype bfloat16|float16|fp32` — activation compute precision (autocast; fp32 = no autocast)
- `--param_dtype fp32|bf16|fp16` — parameter precision (fp32 = master weights; bf16/fp16 = weights cast directly)
- `--kv_cache_dtype fp32|bf16|fp16|fp8_e4m3|fp8_e5m2` — cache precision on supported generation/RL paths; the static cache uses model dtype instead
- `--fp8_training off|tensorwise|rowwise|rowwise_with_gw_hp` — explicit TorchAO recipe, not a boolean flag; default `off`. Optional dep: `pip install -r requirements-fp8.txt` (torchao==0.18.0)
- `--fp8_filter auto|eligible` — skip small GEMMs expected to be slower, or convert all size-compatible Linear layers. Converted layer counts do not prove FP8 kernel coverage.
- `--muon_mantissa 0|1`, `--muon_momentum_dtype fp32|bf16`,
  `--muon_batch_size N`, `--muon_workspace_mb MiB` — shared Muon controls;
  see the precision/resume contract under Critical gotchas.

### Testing
```bash
python -m pytest tests/             # from repo root
python -m pytest tests/ --skip-gpu  # force-skip CUDA-required tests
python -m pytest tests/test_packed_attention.py --run-slow  # opt in to slow integration checks
```
- Tests marked `@pytest.mark.gpu` auto-skip when CUDA is unavailable.
- Tests marked `@pytest.mark.slow` are skipped unless `--run-slow` is supplied;
  `--skip-gpu` alone does not opt into them. PyTorch itself is environment-specific
  and is not pinned by an active requirement in `requirements.txt`.
- `tests/conftest.py` enforces the `datasets`-before-`torch` import order (same Windows workaround as trainers) — do not reorder there either.

Choose checks by the changed subsystem:

| Change | Focused checks (repo root) |
|---|---|
| Presets / command builders / template migration | `python -m pytest tests/test_config_templates.py tests/test_config_webui_presets.py tests/test_config_webui_app.py --skip-gpu` |
| Trainer flags / shared defaults | `python -m pytest tests/test_trainer_cli_defaults.py tests/test_flag_threading.py tests/test_flag_threading_e2e.py --skip-gpu`; `python data_relay/generate_training_schema.py --check` |
| Packing / streaming / pause / ETA | `python -m pytest tests/test_streaming_chunks.py tests/test_pretrain_pause_accumulation.py tests/test_training_eta.py tests/test_webui_training_status.py --skip-gpu` |
| Attention / compilation | `python -m pytest tests/test_packed_attention.py tests/test_packed_attention_v2.py tests/test_causal_attention_v2.py tests/test_compile_policy.py --skip-gpu`; rerun relevant CUDA cases for kernel changes |
| Muon precision / fused updates | `python -m pytest tests/test_muon_mantissa.py tests/test_muon_bf16_momentum.py tests/test_muon_v2.py tests/test_muon_kernels.py --skip-gpu`; CUDA parity/performance needs separate validation |

### Resume from checkpoint
```bash
python trainer/train_pretrain.py --from_resume 1
# Checkpoints: checkpoints/{weight}_{dim}{_moe}_resume.pth
# Model weights: out/{weight}_{dim}{_moe}.pth
```

### Pause / resume (暂停/续训)
- While training is running, the WebUI config has a "Pause Training" button: the trainer finishes its current step, saves `out/{weight}_{dim}{_moe}.pth` plus full resume state `checkpoints/{weight}_{dim}{_moe}_resume.pth`, and exits. To resume, tick "Resume from checkpoint" in the WebUI and press Start Training (or run with `--from_resume 1`).
- CLI equivalent: `touch checkpoints/.pause_request` pauses any running trainer at the next step boundary (same save + exit code 42); `--from_resume 1` resumes.
- PowerShell equivalent: `New-Item -ItemType File -Force checkpoints/.pause_request`.
  Pretraining honors pause after the accumulated optimizer update (or final
  gradient flush), because resume states do not contain pending gradients.
- The WebUI Training panel has a "训练结束后自动关机" toggle: ticking it arms `scripts/monitor_training_shutdown.ps1` (via `-ProcessId`) whenever a training run or the pipeline starts — a detached watchdog, so shutdown still fires with the browser closed. Only exit code 0 shuts down; pause (42) and failure keep the machine on. Un-tick before the run ends to disarm (the watchdog re-reads `trainer/webui_state.json` right before scheduling). The in-page countdown can be cancelled with one click (`shutdown /a`).
- Panel state auto-saves to `trainer/webui_state.json` on every interaction and is restored on the next open. Restores only re-apply a named preset when its definition fingerprint (`preset_fingerprint`) changed, so manual tweaks on top of a preset survive reloads.

### Inference
```bash
# Raw torch weights (from trainer output)
python eval_llm.py --load_from model --weight full_sft
# Transformers-format weights
python eval_llm.py --load_from ./instinct-3
# With LoRA
python eval_llm.py --weight full_sft --lora_weight lora_medical
# With adaptive thinking
python eval_llm.py --load_from ./instinct-3 --open_thinking 1
```

Decode fast path (`optimize_inference`, used by the Chat WebUI and `eval_llm.py`):
- The Chat WebUI defaults to `INSTINCT_INFERENCE_COMPILE=auto`: fused kernels
  without compiling the whole trunk. `full` compiles and warms the trunk;
  `off` disables inference optimization. The CLI uses `--inference_compile`.
  Compilation cost and throughput depend on the model, shapes and environment.
- `model/static_cache.py` provides in-place KV buffers, reusable capacity buckets
  and CUDA-graph decode. Decode states survive successive `generate()` calls,
  preserving buffer addresses and captured graphs; new capacities/batch sizes can
  require allocation and warmup. Initial decode headroom is 256 tokens, then
  generation grows the cache as needed rather than reserving the entire allowance.
- Static decode supports single sequences and unpadded/left-padded batches.
  `INSTINCT_BATCH_STATIC_DECODE=0` disables the batched path. Right padding,
  interior mask holes, early exit and `return_kv` use the growing-cache path;
  memory guards can also trigger fallback.
- The static cache stores keys/values in the **model dtype**; a quantized `kv_cache_dtype`
  (e.g. `fp8_e5m2`) is not applied on that path, since it would need a full
  dequantize+requantize per step. It logs when it overrides such a config.
- Capture is skipped for diagnostic callbacks (such as logit lens), and dispatch
  that synchronizes with the host (per-expert loop or `cached` grouped backend).
  Static storage eligibility and graph-capture eligibility are separate checks.
- MoE dispatch keeps the `torch.compiler.disable` barrier for training (Blackwell
  TMA weight-gradient issue) and uses a traceable inference forward to avoid a
  graph break per layer. Keep those two dispatch policies separate.
- Diagnostics: `python experiments/check_load_time.py`,
  `python experiments/graph_break_report.py` and
  `python experiments/bench_chat_moe_decode.py`. Cache regressions are covered by
  `tests/test_static_cache.py`; compare warm runs with identical prompt/output lengths.

### Model conversion
```bash
# Inspect scripts/convert_model.py and set lm_config and input/output paths first.
# Its __main__ block is a legacy 8-layer Dense example, not an auto-detecting CLI.
cd scripts
python convert_model.py
```

### API server
```bash
cd scripts && python serve_openai_api.py
# OpenAI-compatible endpoint at localhost:8998
# Supports reasoning_content, tool_calls, open_thinking
```

### WebUI
```bash
cd scripts
streamlit run web_demo.py --server.port 8502
```

Windows root launchers: `start_config_webui.bat` (8500),
`start_chat_webui.bat` (8502), `start_eval_webui.bat` (8503), and
`start_openai_api.bat` (8998). Config/Chat run from `scripts/`; the Eval launcher
runs `python -m streamlit run scripts/eval_webui.py` from the repo root.
Chat directly scans raw `.pth` weights in `out/` and `checkpoints/` (excluding
`*_resume.pth`), supports a custom weight path, and defaults to the repo's
`model/` tokenizer. No model-directory copy is required.

HTTPS (Chat WebUI): `start_chat_webui.bat --https` from the repo root serves
over TLS using a self-signed pair auto-generated at `certs/chat_webui.crt|.key`
by `scripts/https_cert.py` (`cryptography` backend, openssl fallback). The same
effect manually: add `--server.sslCertFile <cert> --server.sslKeyFile <key>` to
any `streamlit run`. Self-signed = browser warning; local/trusted-intranet use
only (Streamlit's SSL option is not production-audited).

### Datasets: JSONL or Parquet
Every trainer accepts either format on `--data_path`; `scripts/data_loader/source_format.py`
resolves a path (or a directory of shards) to the right `datasets` builder. The
Config WebUI lists both, and ignores `*.report.json` sidecars.

```bash
# Compile a corpus (~3x smaller, no Python JSON parsing at load time).
# Pass --align-chunk-bytes = the trainer's --streaming_chunk_mb so a streaming
# chunk cursor keeps pointing at the same rows after switching to the parquet.
cd dataset_compiler && cargo build --release
./target/release/dataset_compiler compile \
  -i ../dataset/pretrain_x.jsonl -o ../dataset/pretrain_x.parquet \
  --align-chunk-bytes 1GiB --threads 16
./target/release/dataset_compiler verify ../dataset/pretrain_x.jsonl ../dataset/pretrain_x.parquet
```

- Keep the source JSONL: `verify` compares row counts and values, and a compiled
  file is rebuilt from it whenever the corpus changes.
- `verify` checks the total row count but compares only **1,000 rows by
  default** (`--rows`, `--offset` select the window). Specify the intended full
  row count for a full-value audit; do not describe the default sample as one.
  `inspect FILE --json` reads footer/schema information without decoding all rows.
  `--threads` controls compilation parsing; compression/writing and verification
  have their own limits, so do not claim every stage uses that many workers.
- `token_count` is preserved by the compiler, which is what lets bounded
  streaming plan chunks without tokenizing; a `--format auto` compile infers the
  preset from the first row.
- Loader contract: chat corpora are `list<struct<utf8...>>`, `tools`/`tool_calls`
  stay JSON text, and nested non-message objects become JSON text. See
  `dataset_compiler/README.md` for the full schema rules.
- Resume: corresponding `x.jsonl` and `x.parquet` paths count as the same corpus.
  With matching `--align-chunk-bytes`, chunks retain the JSONL row ranges and the
  saved cursor remains exact. Without matching alignment, a mid-chunk resume can
  replay/skip part of a chunk and logs the new row offset; epoch-boundary resume
  has no drift. Aligned Parquet boundaries take precedence over later chunk-size
  requests. Keep corpus contents, packing and saved batch budgets consistent.

### Bounded pretraining and progress

- `--dataset_streaming auto|on|off` selects bounded chunk loading for pretraining;
  auto compares estimated Arrow size with `--data_cache_max_gb` (default 5 GiB),
  not GPU memory or compressed file size. `0` disables the cache size cap.
- `--streaming_chunk_mb 1024`, `--streaming_prefetch_chunks 0|1` and
  `--cache_build_mode inline|spawn` control staging. Budget checks reserve four
  chunk footprints without prefetch, five with it. Preserve the next unread
  chunk/step cursor and validate conservation when changing loader behavior.
- Streaming LR/progress uses consumed valid tokens; estimated step totals are
  not authoritative completion counts. `trainer/training_eta.py` estimates
  remaining **current-epoch minutes** from the last three reporting intervals
  (tokens for streaming, steps otherwise). Startup/resume/new epochs reset it;
  the first report is `estimating`. Later data waits, saves and recompiles count
  toward wall time. See `docs/training_pipeline.md` and its ETA tests.

### Data relay (download / clean / deliver to AutoDL)

`data_relay/` is a separate Rust binary (Axum + Tokio), normally deployed on a
Linux server with public/international bandwidth. Its WebUI is embedded from
`src/index.html`; it does not use the Python/Streamlit training environment.

```bash
cd data_relay
cargo build --release
cargo test
cargo clippy
./target/release/data_relay --config config.toml serve
# Read-only connectivity / instance / disk inspection (requires configured credentials):
./target/release/data_relay --config config.toml check
```

- `serve` is the default command; default listen address is `0.0.0.0:7800`.
  If the selected config file is missing, either command writes
  `config.example.toml` to that path and exits; configure it before restarting.
  Relative `server.data_dir` is resolved against the process working directory,
  so keep a stable deployment cwd (also when using `--config` elsewhere).
  Windows development can use the `stable-x86_64-pc-windows-gnu` toolchain;
  the commands above show the Linux deployment binary.
- Module map: `config.rs` (defaults/hot updates), `model.rs` (task states/path
  helpers), `store.rs` (file-backed task records), `runner.rs` (execution/upload
  lifecycle), `autodl.rs` (console/Pro API), `disk.rs` (quota planning),
  `pull.rs` / `sftp.rs` / `jupyter.rs` (transfer channels), `web.rs` (HTTP API).
- Server training manager: root `start_data_relay.bat` selects the newest of the
  `data_relay/bin/` manager/relay executables and `data_relay/target/release/data_relay.exe`.
  `training.rs` handles SSH/API operations and automatic
  no-GPU shutdown → GPU boot → SSH/CUDA readiness for WebUI start/resume clicks
  (`auto_gpu:true`, GPU billing). CLI `training --training-action start|resume`
  requires `--auto-gpu` or `allow_gpu_boot=true` for a mode switch. Delivery keeps
  its separate no-GPU boot policy. Startup operations return HTTP 202 and persist
  under `<data_dir>/training/operations`; poll `/api/training/operations`. GPU capacity
  errors queue and retry every `training.gpu_retry_secs` (60 by default), outside
  the boot timeout. Persist requests, training snapshots and pinned instance IDs;
  recover pre-dispatch waits on serve startup, never blindly replay an uncertain dispatch.
  Cancel through `/api/training/operations/{id}/cancel`. Each start/resume explicitly
  sends `shutdown_after_train:true` and a 60-second delay, independent of saved UI
  checkboxes. The remote supervisor invokes `/usr/bin/shutdown` only after exit 0
  and a fresh idle check; pause/failure/stop never trigger it. Preserve successful
  training status when shutdown fails. Queue lifecycle tests use local mock APIs.
  `training_remote.py` checks dataset paths (no mandatory identity review or audit
  report; explicit CLI/API `audit_path` can verify a SHA-256 report), derives model topology flags, imports full resume checkpoints, and supervises
  trainers independently of SSH under `<repo>/.relay_training`. One active job
  per repo; pause saves then exits 42, stop terminates the process group. Preserve
  full resume states, detach hard-linked output weights before overwriting, and
  block shutdown while training/mode transitions are active. Training config
  defaults to `/root/autodl-tmp`, `/root/miniconda3/bin/python`, 8 GiB free reserve
  and 1 GiB cache budget. Tests: `python data_relay/tests/test_training_remote.py`.
  The relay training panel edits model/training settings, auto-saves its own
  `<data_dir>/training/panel.json`, and previews commands without connecting to AutoDL.
  `training_panel.rs` compiles editable state through `training_cache.rs`; UI fields
  and presets in `training_schema.json` are generated by
  `python data_relay/generate_training_schema.py` from Config WebUI presets and trainer CLI
  definitions (use `--check` after changing them). No Streamlit/PyTorch is needed on the relay.
  Stage-specific fields/extra arguments are retained across stage switches. New and resumed
  jobs snapshot their model configuration. Resume no longer re-hashes the corpus.
  Training parameters can also load from Config WebUI's current `trainer/webui_state.json`
  through `training_cache.rs`, with `training.panel_state_path` relative to the
  selected config file. Prefer current top-level/stage fields over stale pipeline
  snapshots; preserve cached precision, optimizer, FP8, compile, packing and
  streaming settings. WebUI supports explicit cache import and persistent edits;
  no identity-review checkbox or audit path is required. For an optional CLI/API
  audit report, the remote helper accepts the top-level
  `output_sha256` or the dataset compiler's `output.sha256`.
  CLI uses `--from-panel-cache` / `--training-action panel_cache`. Cached model
  configurations are snapshotted per job; full resume checkpoints keep their saved
  topology. Reject changed training fingerprints before GPU boot, and never turn
  cached lifecycle/UI fields into trainer arguments. Test CLI parity against the
  Config WebUI builders with `python data_relay/tests/test_training_panel_cache.py`.
- Direct local delivery: root `upload_pretrain_coder_12b.bat` invokes
  `scripts/upload_pretrain_coder_12b.ps1` using
  `data_relay/bin/data_relay_delivery.exe` (separate binary so an active WebUI can
  keep running). It targets the configured
  instance's `/root/autodl-tmp/dataset`, cleans two named old SFT corpora and
  disposable caches, updates `master`, uploads Parquet plus available audit
  sidecars, and verifies SHA-256 before installing final files. The PowerShell
  script defaults to inspection; the BAT adds `-Execute`. CLI `deliver` defaults
  to inspection, accepts explicit `--remove-old`, and uses resumable SFTP
  `.incoming.rpart` files. `--init-repo` bootstraps Git metadata for an existing
  code copy; existing checkouts use `git pull --ff-only` and reject tracked
  changes or branch mismatch. `--clean-cache` is restricted to the documented
  cache/trash directories, preserves credentials and training outputs, and is
  opt-in on the CLI. `inspect-server` may boot in no-GPU mode to inspect the
  instance; both commands accept a temporary `--instance UUID` override.
  The PowerShell launcher fetches the selected branch locally and supplies a
  verified `--git-bundle` so the server can update via Git without GitHub access;
  original commit IDs, origin, and upstream are preserved.
  The BAT launches a hidden WMI worker through
  `scripts/start_pretrain_coder_12b_upload.ps1`, independent of the Codex process
  lifetime. `data_relay/relay_data/delivery-active.json` records PID, log and
  completion status; an exclusive file lock prevents duplicate workers. Restarting
  an interrupted delivery uses `-ResumeOnly` / CLI `--skip-git-update`, preserving
  the current remote revision and skipping cleanup. The launcher detects an
  existing worker and resumes stale/failed deliveries instead of starting a
  second upload. Resume requires an already initialized remote Git checkout.
  Delivery leaves the instance running. See the relay README for full flags;
  test the remote helper with `python data_relay/tests/test_delivery_remote.py`.
  CLI `remote-script --remote-script LOCAL_PYTHON_FILE` runs explicitly selected
  maintenance code on the instance using the same SSH credentials/host-key checks.
  `data_relay/src/cleanup_server_space.py` targets reviewed fixed names: remove
  an abandoned checkpoint `.tmp`, then SHA-256-verify every archive record and
  hard-link duplicate `out`/`checkpoints` weights. Preserve full resume states and
  training corpora. Hard-linked paths share in-place writes; atomic replacement
  separates them. Audit reports go to the remote `.cache/relay_storage_cleanup`.
  Test it with `python data_relay/tests/test_storage_cleanup.py`.
  `data_relay/src/check_server_python_env.py` diagnoses the instance env for the
  numpy/pyarrow ABI mismatch that breaks Config WebUI `st.dataframe` and
  `datasets` (`ImportError: numpy._core.multiarray failed to import`).
  Inspection is the default; `APPLY_REPAIR` / `--apply` upgrades pyarrow, or
  reinstalls a broken numpy pinned to its current metadata version, and refuses
  while a trainer runs. Audit reports go to the remote
  `.cache/relay_python_env`. Test it with
  `python data_relay/tests/test_server_python_env.py`.
- Uploaded `.py` / `.sh` scripts run **on the relay**, with the submitted
  filename and cwd `<data_dir>/tasks/<task_id>/`. Python uses `runner.python`
  (default `python3`); shell scripts use `bash`. `runner.env`, `RELAY_TASK_ID`,
  and `RELAY_TASK_DIR` are passed to the process. Dependencies must be installed
  on the relay. `task.json` persists state and `task.log` appends stdout/stderr.
  Exit code 0 plus `auto_upload=true` starts the upload pipeline; scripts can
  also be rerun or uploaded manually through `/api/tasks/{id}/start|upload`.
- Write deliverables to `output_dir` (default `out/`). Optional workspace
  `upload_paths.txt` lists **files relative to the task directory**, one per
  line, with blank lines / `#` comments ignored. Selected files are staged in
  `_relay_stage/` using hard links or copy fallback, preserving task-relative
  paths. The configured output directory must still exist. Apply the mandatory
  dataset identity cleaning/audit below on the relay before delivery; include
  cleaned artifacts and provenance/audit sidecars in the delivery selection.
- Browser data upload: `data_upload.rs` / `upload.js` accept 16 MiB SHA-256
  chunks (four browser workers), persist receipts for reload/restart resume,
  snapshot the target instance, and deliver verified files directly into
  `/root/autodl-tmp/dataset`. `dataset_upload_remote.py` verifies all hashes
  before atomic, non-overwriting installation from `dataset/.relay_incoming`.
  Dataset delivery never auto-cleans dataset or shuts down the instance;
  it serializes with training mode transitions. Tests: `cargo test` and
  `python data_relay/tests/test_dataset_upload_remote.py`. The browser smoke
  test requires an isolated local relay, Playwright, and `local-ui-test-only`.
  Transfer rate uses per-attempt `upload_transferred_bytes` excluding SFTP resume
  credits, plus `upload_phase` to separate connection, transfer and verification.
  UI samples every 3 seconds; pull rates are allocated-disk estimates, never
  sparse apparent-size throughput. Tests: `test_transfer_rates.cjs` and
  `test_transfer_rates_ui.cjs`.
- Remote dataset tab: `datasets.rs` / `datasets_remote.py` / `datasets.js`
  browse only `/root/autodl-tmp/dataset` on an explicitly selected instance,
  without booting it. Text preview is capped at 128 KiB. Deletion is limited
  to an individually confirmed unchanged regular file; reject symlink/hidden
  paths, serialize with delivery/training transitions, and check remote training
  idle first. Never recursively delete dataset directories or automatically
  remove audit sidecars. Tests: `test_datasets_remote.py`, `test_datasets_ui.cjs`.
- Training-code sync: `code_sync.rs` / `code_sync_remote.py` / `code_sync.js`
  snapshot the local working copy (`training.local_repo_root`, relative to the
  relay config), preview SHA-256 differences, then push only reviewed changes
  to the pinned instance/repo. Scope is training/model/scripts Python plus
  optional templates/tokenizer/requirements; exclude panel state, data, weights,
  checkpoints and secrets. Never prune remote-only files or install packages.
  Remote backups and transaction state live under `.relay_code_sync/<plan_id>`;
  partial installs leave ACTIVE and block managed training until recovery.
  Mutations use training_transition and the remote training control lock, reject
  active trainers/pipelines/autotune, verify staged bytes and syntax, and provide
  conflict-checked rollback. Neither preview nor apply boots an instance.
  Tests: `test_code_sync_remote.py`, `test_code_sync_ui.cjs`, Rust code_sync tests.
- **Default channel is `pull`**, requiring an instance-reachable
  `autodl.pull_base_url`. HTTP Range serves data through
  `/pull/{task_id}/{path}?t=<per-task-token>`; the instance uses aria2c
  (16 connections per file) or resumable curl and verifies file sizes.
  SSH/SFTP carries manifests, commands, quota checks, and progress only.
  `sftp` is the resumable push fallback (`.rpart`, same-size file skipping);
  `jupyter` uses base64 Contents API and defaults to a 64 MiB file limit.
  User download/cleaning scripts never run on AutoDL; pull runs a generated
  transfer script there. Manifest selection stages files under `_relay_stage`;
  `Relay::pull_root` serves that same root when `upload_paths.txt` is present.
- No-GPU boot uses the **console** API with `payload: "non_gpu"` and
  `console_token`. The Pro developer API cannot perform no-GPU boot; use an
  already running instance or console mode. Preserve the explicit GPU-boot
  guard (`allow_gpu_boot=false` by default); `boot_no_gpu` takes precedence.
  Select `instance_uuid` for multi-instance accounts (WebUI persists selection).
  SSH/Jupyter credentials are obtained from instance details, with an optional
  `ssh_password` override.
- Pull/SFTP preflight checks `used + incoming <= total * max_used_ratio -
  reserved_gb * GiB` (defaults: 0.92, 2 GiB). With `auto_clean=true`, it deletes
  oldest directories only under `remote_root` (default
  `/root/autodl-tmp/relay_uploads`), retaining the newest `keep_last_uploads=3`.
  Jupyter checks API disk figures without automatic cleanup. Preserve managed
  path boundaries and traversal checks when changing transfer/deletion code.
  Successful upload optionally requests shutdown (`power_off_after_upload=true`);
  failure/cancellation does not reach that shutdown step, and a shutdown error
  is logged but does not prevent task status `done`.
- API authentication uses `Authorization: <server.api_token>` (`Bearer` optional).
  Token push `/api/config/console_token?t=<api_token>` and pull use their own
  query-token checks. WebUI supports WeChat QR login, Tampermonkey push,
  bookmarklet push, and manual console-token refresh. `PUT /api/config` persists
  supported secret/instance/boot/shutdown fields; it is not a general config
  editor. Use strong access tokens, preserve credential redaction and host-key
  verification (`strict_host_key` defaults to false), and keep real secrets out
  of docs/tests. `config.toml`, `relay_data/`, `known_hosts.json`, and `target/`
  under `data_relay/` are ignored; `Cargo.lock` is tracked. Custom runtime/config
  locations need equivalent ignore protection.

## Architecture and config

- **Model configuration updates must reach Config WebUI.** `scripts/config_template_defaults.json` is the single catalog for built-in model presets and training recipes: `presets` holds model parameters, `defaults` holds shared recipe fields, `templates` holds per-model overrides, and `preset_training_keys` selects training fields applied during named-preset initialization. Config WebUI and the relay share the CPU-only loaders in `scripts/config_templates.py`; do not reintroduce model dictionaries or model-name-specific training branches in Python. When adding/changing a model, update the catalog and matching `trainer/config_*.json` / CLI launcher together. A standalone JSON or launcher is insufficient: the model must appear in **配置模板 → 已保存模板**, and loading it must apply the intended topology, precision, optimizer, checkpointing and batch settings. Account for CLI defaults that override model JSON fields.
- **Migrate existing template libraries.** New shipped templates must be added to already initialized `trainer/webui_templates.json` libraries on reload. Use default fingerprints to refresh only unchanged shipped templates; preserve custom templates, manual edits and intentional deletions. Do not reset the active `trainer/webui_state.json` or replace a user's saved recipe to expose a new model.
- **Verify all configuration surfaces.** Check the UI parameter count against the model, JSON/preset/template parity, template migration, and an actual Streamlit AppTest load plus generated-command check. Regenerate the relay schema with `python data_relay/generate_training_schema.py` and verify it with `--check` after changing presets or trainer arguments. Report where to select the model in Config WebUI; distinguish estimated memory from GPU measurements.
- **Instinct V2 Dense**: 32 layers, hidden=1536, FFN=5504, 16 Q heads / 4 KV heads, head_dim=96, tied embeddings, vocab=6400; **1,010,277,888 total / active parameters**. Native context 4096, RoPE theta=1e6, no inference scaling. `trainer/config_instinct_v2.json` and Config WebUI template **Instinct V2**. The shipped starting recipe uses BF16 parameters/compute, Muon mantissa with BF16 momentum, 128 MiB workspace, full-layer checkpointing (2), sequence length 2048, batch 1, accumulation 8, LR 3e-4, 2% warmup, compile/FP8 off.
- **V2 Dense fixed-budget recipe is separate**: `trainer/recipes/instinct_v2_16g_fixed.json` plus `.model.json` and `trainer/profiles/instinct_v2_16g_fixed/profile.json`. It uses bucket streaming, token budget 5344, tensorwise FP8, compile and different LR/workspace settings. Paths and fingerprints are local-machine/source/corpus specific. The profile remains `status: manual`, not an accepted autotune search result. Its `evidence` includes short warm throughput/memory and paired quality measurements; the older recipe `.report.json` records the initial unvalidated recommendation. Do not claim these finite windows establish long-run convergence or include cold compilation.
- **Instinct V2 MoE (standalone config)**: `trainer/config_instinct_v2_moe.json`; hidden=640, 32 layers, FFN/expert size=1728, 20 Q / 5 KV heads, head_dim=32, 8 experts, normalized top-2, tied embeddings, vocab=6400; **886,418,048 total / 249,408,128 active parameters**. Max position 32768 with LongRoPE from 4096. It currently has no built-in named preset/template in `scripts/config_template_defaults.json`; do not imply that it is selectable as a shipped WebUI template or has a validated training recipe. Wiring it into the UI requires the same catalog/migration/schema checks as other new presets.
- **Instinct V1 Dense**: 20 layers, hidden=768, FFN intermediate size 2432, 8 q-heads / 4 kv-heads, head_dim=96, tied embeddings; 152,406,528 total / active parameters (about 152.4M). Verified against `checkpoints/pretrain_20260912_180004_768.json`, used by the `instinct-v1-0914` evaluation. Vocab 6400, max_pos 32768, SwiGLU, RMSNorm, RoPE θ=1e6.
- **Dense legacy/default config**: 8 layers, hidden=768, 8 q-heads / 4 kv-heads. This is the old `instinct-3` / constructor default, NOT the trained Instinct V1 Dense configuration. Historical 8-layer experiment reports describe their own baselines.
- **InstinctV1Moe**: hidden=512, 32 layers, 16 q-heads / 4 kv-heads, 8 experts, top-2 routing with `norm_topk_prob=true`, MoE intermediate size 1664 (678,726,144 total / 187,992,576 active parameters; see `trainer/config_instinct_v1_moe.json`). Historical top-1 checkpoints and MFU experiments have 106,203,648 active parameters; use their saved routing configuration when loading or comparing them.
- Config in `model/model_instinct.py` → `InstinctConfig`. Defaults: `hidden_size=768`, `num_hidden_layers=8`, `use_moe=False`
- **V1 comparison context**: the user reports that V1 MoE was trained on a 34GB dataset, while V1 Dense used two mini datasets for pretraining and SFT. File size does not establish consumed token count or code-token coverage. Compare checkpoint configs and actual training/evaluation records; do not infer that MoE saw less total data, or equate its 678.7M total parameters with dense per-token capacity (V1 Dense: 152.4M active; historical top-1 V1 MoE: 106.2M; current top-2: 188.0M).
- **Alternate topologies**: `model/model_recurrsive_instinct.py` (RecurrsiveInstinct) and `model/model_instinct_linear.py` (linear attention). Shared trainers select them via `--model_architecture standard|linear|recurrsive_instinct` (`--use_recurrsive 1` is a compatibility alias). The wrappers `python run_recurrsive.py trainer/train_x.py` / `python run_linear.py trainer/train_x.py` also swap `sys.modules["model.model_instinct"]`. Do not edit the standard backbone to switch topology. Residual layouts `standard|mhc|attnres` are a separate config axis.
- Qwen3-compatible export is available for supported Dense/MoE configurations. Check the export path and runtime support for the actual topology and RoPE settings before claiming compatibility with `llama.cpp`, `vllm` or `ollama`; custom recurrent/linear/residual variants are not covered by that claim.

## Training pipeline (must respect order)

1. **Pretrain** (`train_pretrain.py`) — from scratch (`--from_weight none`), uses `pretrain_t2t(_mini).jsonl`
2. **Optional CPT** (`train_pretrain.py`) — continue from a completed `pretrain_*`/`cpt_*` weight on `pretrain*.jsonl`; use the Config WebUI `cpt` mode for separate defaults and `cpt_*` outputs
3. **SFT** (`train_full_sft.py`) — requires a completed pretrain/CPT base, uses `sft_t2t(_mini).jsonl`
4. **Optional**: LoRA (`train_lora.py`), DPO (`train_dpo.py`), PPO (`train_ppo.py`), GRPO/CISPO (`train_grpo.py`), Agent RL (`train_agent.py`), KD (`train_distillation.py`)

- A new stage from completed weights and a full-state resume are different
  operations. Restore the saved topology before applying permitted stage changes.
  `--moe_router_top_k` / `--moe_router_norm_topk_prob` explicitly migrate routing
  in new pretrain/CPT/SFT stages; combining migration with resume is rejected.
- `trainer/training_pipeline.py --plan PATH --validate-only` validates an exported
  plan without training. Pipeline stages have independent snapshots/processes and
  unique output prefixes under `trainer/pipeline_runs/`. Nonzero exits, including
  pause (42), stop later stages. Restarting the pipeline creates a new run; resume
  the paused stage through its trainer. Only stage-owned dataset caches are cleaned.

## Standard benchmark pipeline (must execute in order)

All local evaluations run on the idle **RTX 5070 Ti (16 GiB, BF16)** using repo-tracked CLIs
(`scripts/eval_base_suite.py`, `eval_humaneval.py`, `scripts/run_v3_fast_sft_probe.py`,
`scripts/eval_lcbv6.py`, `scripts/eval_toolcall.py`) with `PYTHONUTF8=1`. Never touch,
pause, or interrupt live remote AutoDL training when fetching mid-run checkpoints.

### Stage 0 — Checkpoint Acquisition & Conversion (Zero Training Impact)
1. **Remote CPU-only weights extraction** (when pulling from a live resume `.npz` on AutoDL):
   run `nice -n 15 CUDA_VISIBLE_DEVICES=` with `average_cublas_checkpoints.extract_weights_from_resume()`
   into `/root/autodl-tmp/stage2_mid/` (never write temp copies onto `/`), and record byte size +
   SHA-256 + `steps` + `processed_tokens`. Follow the **PowerShell 5.1 SSH rule** above (encode
   multi-line remote scripts as base64 via Python `subprocess.run`).
2. **Download & verify**: fetch via 16-worker JupyterLab HTTPS Range streams using
   `scripts/download_remote_checkpoint.py` into `out/<run>_step<N>_1536.npz`, verify exact
   byte size + SHA-256, then remove remote `/root/autodl-tmp/stage2_mid/` staging copies.
3. **Convert to BF16 `.pth` + `.json` (CPU-only)**:
   ```powershell
   $env:CUDA_VISIBLE_DEVICES=''; $env:PYTHONUTF8='1'
   python scripts/convert_cublas_checkpoint.py --input out/<stem>.npz --output out/<stem>.pth
   ```

### Stage 1 — Base / Pretrain / CPT 6-Benchmark Suite (`scripts/eval_base_suite.py`)
Run in fixed order on every base, decay, or CPT checkpoint (single command, ~4–6 GiB peak VRAM
via token-budgeted `max_tokens_per_batch=6144` dynamic batching and `batch_size=8` generation):

```powershell
$env:PYTHONUTF8='1'
python scripts/eval_base_suite.py `
  --checkpoint out/<stem>.pth `
  --tokenizer model_v3 `
  --output_json eval/<run>_benchmark_summary.json `
  --humaneval_out eval/<run>_humaneval_base.jsonl `
  --mbpp_out_dir eval/<run>_mbpp `
  --tasks health,humaneval,mbpp,gsm8k,mmlu,arc,boolq,wikitext
```

Fixed task order & protocols:
1. **Weight Health** (`health`): verify `nan == 0`, `inf == 0`, `global_max_abs`, `q_norm`/`k_norm` RMS.
2. **HumanEval** (`humaneval`): `eval_humaneval.py --prompt_style base --temperature 0 --num_samples 1`
   (164 tasks; stops completion before trailing top-level `assert`s).
3. **MBPP / MBPP+** (`mbpp`): all 378 official EvalPlus v0.2.0 tasks, `base` greedy (`T=0`, `max_new=384`),
   WASI-graded (reports both `base` and `plus`).
4. **GSM8K** (`gsm8k`): first 300 test problems, 4-shot base CoT, greedy (`T=0`, `max_new=384`, reports
   `acc` + `####` `format_rate`).
5. **MMLU** (`mmlu`): 0-shot full test (`14,042` questions across 57 subjects; reports overall +
   `STEM` / `Humanities` / `Social_Sciences` / `Other`).
6. **ARC-Challenge & BoolQ** (`arc`, `boolq`): 0-shot full `ARC-Challenge` test (`1,172`) + `BoolQ`
   val (`3,270`), reporting both `acc_norm` and `acc`.
7. **WikiText-2** (`wikitext`): raw test `2K/1K` sliding PPL/BPB + non-overlapping `4K → 8K → 16K` PPL
   + `16K` 4-bucket (`0k-4k`..`12k-16k`) RoPE stability check.

### Stage 2 — Fast SFT Probe & LiveCodeBench `release_v6` Diagnostic
- **For Base / CPT checkpoints** (optional diagnostic to measure downstream LCBv6 capability before
  full SFT): train the fixed 1-epoch **33.1M-token verified Python probe** (`tmp/v3_fast_sft_probe/native_packed_16k/manifest.json`,
  `2,025` fixed 16K blocks, `0` static, `0` C++, `0` LCBv6 13-gram overlap, empty-think loss-masked):
  ```powershell
  $env:PYTHONUTF8='1'
  python -u scripts/run_v3_fast_sft_probe.py `
    --from_weight out/<stem>.npz `
    --save_weight <probe_stem>
  ```
- **For any SFT / RLVR / Probe checkpoint**, run **LiveCodeBench `release_v6` (`latest-175`, `test6.jsonl`)**
  via `scripts/eval_lcbv6.py` (uses shared `model/mxfp8_cache.py` MXFP8 E4M3 KV cache + upstream
  WASI judge with 6s per-test host-enforced timeout, greedy `T=0`, seed 42):
  ```powershell
  $env:PYTHONUTF8='1'
  python -u scripts/eval_lcbv6.py `
    --weights out/<probe_stem>/<probe_stem>_1536.npz `
    --tokenizer model_v3 `
    --out_prefix eval/livecodebench/<probe_stem>_release_v6_greedy_b32 `
    --modes nothink,think16k --temperature 0 --num_samples 1 --seed 42 `
    --batch_nothink 64 --batch_think16k 32 --wasi_workers 10
  ```
  - Use greedy **`no-think@4096`** and **`think@16384`** on `latest175` and for `full1055` promotion.
    For the sampled check, use a fresh prefix and replace the greedy mode and sampling flags with
    `--modes think16k --temperature 0.6 --top_p 0.95 --num_samples 5 --k 1,5 --seed 42`.
    Keep the same 16K batch in both runs. See Badcase #5 for the SSP Stage 1 exception.
    Medium and Hard CoTs routinely run `8K–16K` tokens, so **both `latest-175` and full
    `1,055`-task LCBv6 (`--split full`) should evaluate thinking at `16K` context (`think@16384`)**;
    `think@8192` (`--modes think`, `--batch_think 48–70`) is only an optional fast/historical comparison.
  - Always report `pass@1` overall + Easy/Medium/Hard + AtCoder/LeetCode + 2-mode union +
    `nonempty_thinking` / `closed_thinking` / `reached_context_limit` + capped `uniq5` loop diagnostics.

### Stage 3 — Full Post-Training Release Gate (SFT / RLVR / Final Model)
Every SFT, RLVR, or data-pipeline change presented as a release improvement **must also report** the
full sampling EvalPlus + LCBv6 primary suite below, plus Tool Calling (`scripts/eval_toolcall.py`)
and Stage 1 domain health (`MMLU`, `GSM8K`, `WikiText-2`):

## Primary evaluation metrics (model / SFT / data changes)

Every model, SFT-corpus or data-pipeline change presented as an improvement **must report
these primary code metrics**, measured with the recorded protocols below (do not substitute
other evaluators or a thinking-only number):

1. **HumanEval+ pass@1 / pass@10** - evalplus HumanEval+ v0.1.10, via the recorded driver
   copied from `eval/evalplus/<run>/run_eval.py`: convert the native inference `.npz` to the
   weights-only `.pth` form, 164 tasks x 10 samples, temperature 0.8 / top_p 0.95 / top_k 50 /
   seed 42 / max_new_tokens 512, **thinking disabled**, batch 32. Report
   `metrics.plus.pass@1|pass@10` (headline) and the base HumanEval columns for context.
   Artifacts: `humaneval.metrics.json`, `humaneval.inference.json`, samples/results/logs.
2. **MBPP+ pass@1 / pass@10** - same driver, evalplus MBPP+ v0.2.0, 378 tasks x 10 samples,
   identical decoding. Report `metrics.plus.pass@1|pass@10` plus base MBPP.
   Artifacts: `mbpp.metrics.json` and `mbpp/`.
3. **LiveCodeBench release_v6 pass@1, thinking ON and thinking OFF** - `scripts/eval_lcbv6.py`
   (or the legacy copied `eval/livecodebench/<run>/generate.py` + WASI `score.py` harness; never
   the built-in `--lcb_evaluate`/`lcb_runner` path, which is not installed and not the recorded
   protocol): 1,055 tasks restricted to the latest 175 (`test6.jsonl`, SHA-256
   `bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5`), `--lcb_prompt_style chat`,
   1 sample/task, temperature 0, seed 42, batch 32 (`no-think`) / 16 (`think`), chat template
   `--open_thinking 1` and `--open_thinking 0`; extraction is the last fenced block (after the
   first `</think>` when thinking). **Thinking ON uses total context 16384 (`--modes think16k`)
   for both `latest-175` and full `1,055`-task (`--split full`) LCBv6** (Medium and Hard CoTs
   legitimately run `8K–16K` tokens, so an 8K cap truncates valid deep reasoning), and
   **thinking OFF uses total context 4096**. **KV cache must use the shared MXFP8 E4M3 cache**
   (`model/mxfp8_cache.py`, paged continuous batching or `install(model, CONTEXT, CONTEXT)` with
   CONTEXT 16384 for thinking and 4096 for no-think after model init), not the fp32/static
   model-dtype path. Report `metrics.pass@1` for both modes plus `outcomes` (`no_code`/context-cap,
   `timeout`). Artifacts: `latest.metrics.json` (or `full.metrics.json`) per mode. `think@8192`
   (`--modes think`) remains an optional fast/historical comparison view.

Rules:

- Quote evalplus `base` and `plus` only with labels; the headline is HumanEval+/MBPP+
  pass@1 and the LCB think/no-think pass@1 pair.
- Record checkpoint provenance (step, processed tokens, npz/pth SHA-256), exact flags,
  context, and artifact directory. Do not present partial JSON metrics as a finished run.
- **Commit and push every new-record evaluation archive to GitHub:** Whenever a checkpoint
  sets a new verified record on any primary benchmark (e.g., LiveCodeBench `release_v6`
  `full1055` or `latest175` think/no-think/union, EvalPlus HumanEval+/MBPP+, GSM8K, MMLU),
  archive its compact evaluation metadata (`*.metrics.json`, `*_union_summary.json`,
  `*_benchmark_summary.json`, behavior-probe JSON) and updated `REPORT.md` under
  `docs/reports/YYYY-MM-DD-<slug>/` (never commit `eval/`, weights, or large raw
  `generations.json`/`responses.jsonl`/`results.jsonl` traces), stage only those report
  files, commit (`docs(eval): ...`), and `git push` to `origin`.
- Free the GPU first: pause any training through its save-and-pause flow; EvalPlus/LCB
  scoring is CPU (WASI) and may overlap generation.
- Reference artifacts: `eval/evalplus/native_sft_*`, `eval/livecodebench/native_sft_*`,
  `eval/livecodebench/v3_*`, and `eval/v3_stage2_*_benchmark_summary.json`;
  harness details in `docs/humaneval.md`, `docs/gsm8k.md`, `docs/eval_webui.md`.

### Recorded Instinct V3 1B Dense Stage-2 16K Decay Trajectory (RTX 5070 Ti BF16, `model_v3`)

| Checkpoint | Stage-2 % (Tok) | HE (`base`) | MBPP / MBPP+ | GSM8K (300) | MMLU (0-sh) | ARC-C (`norm`) | BoolQ (`norm`) | WT2 `2K` / `16K` PPL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `39.9B ckpt5` (`step 3,246,744`) | `0%` (`0.00B`) | `24.39%` (40) | `48.41%` / `39.68%` | `9.67%` | `28.85%` | `30.72%` | `62.20%` | `14.090` / — |
| `step 198k` | `27.0%` (`3.24B`) | `34.15%` (56) | `54.76%` / `45.77%` | `28.00%` | `26.04%` | `29.95%` | `62.17%` | `13.825` / `13.378` |
| `step 378k` | `51.6%` (`6.19B`) | `39.02%` (64) | `61.38%` / `50.00%` | `32.00%` | `25.98%` | `32.17%` | `62.17%` | `13.024` / `12.681` |
| `step 546k` | `74.6%` (`8.95B`) | `45.12%` (74) | `64.02%` / `52.12%` | `38.33%` | `26.53%` | `34.22%` | `62.11%` | `12.401` / `12.013` |
| `step 690k` | `94.2%` (`11.30B`) | `48.17%` (79) | `65.08%` / `52.12%` | `41.33%` | `28.11%` | `33.62%` | `62.20%` | `11.915` / `11.571` |

- **`step 546k` Fast SFT Probe** (`33.1M` verified Python tok, 1 ep, zero RLVR; `out/v3_fast_sft_lcb_probe/v3_fast_sft_lcb_probe_1536.pth`, SHA-256 `7537b8f9...`): LCBv6 `latest-175` `no-think@4096 = 13.71%` (`24/175`; Easy `20/43`, Med `4/52`), `think@8192 = 13.71%` (`24/175`; Easy `23/43`, Med `1/52`, `closed=86/175`, `89/89` caps = greedy loops), 2-mode union = `33/175 (18.86%)`. Artifacts: `eval/livecodebench/v3_step546k_fast_sft_probe_release_v6_{nothink_ctx4096,think_ctx8192}_latest175/`.
- **`step 690k` Fast SFT Probe** (`33.1M` verified Python tok, 1 ep, zero RLVR; base `.npz` SHA-256 `b6ed04da...`, probe `.npz` SHA-256 `31dc2eab...`, probe `.pth` SHA-256 `c07e18d9...`):
  - **LCBv6 `latest-175`** (static batch): `no-think@4096 = 14.29%` (`25/175`; Easy `23/43`, Med `2/52`; AtCoder `18/112`, LeetCode `7/63`; `no_code=6`, `timeout=3`), `think@8192 = 17.14%` (`30/175`; Easy `25/43`, Med `5/52`; AtCoder `21/112`, LeetCode `9/63`; `closed=94/175`, `81/81` caps = greedy loops `median uniq5=0.1618` vs closed `0.8650`, `timeout=3`), 2-mode union = `38/175 (21.71%)` (Easy `31/43`, Med `7/52`). Artifacts: `eval/v3_stage2_step690000_benchmark_summary.json` and `eval/livecodebench/v3_step690k_fast_sft_probe_release_v6_{nothink_ctx4096,think_ctx8192}_latest175/`.
  - **LCBv6 `full-1,055`** (all 6 shards `test.jsonl`–`test6.jsonl`): `no-think@4096 = 16.68%` (`176/1,055`; Easy `139/322`, Med `35/383`, Hard `2/350`; AtCoder `102/602`, Codeforces `1/9`, LeetCode `73/444`; `no_code=19`, `timeout=27`), `think@8192 = 20.95%` (`221/1,055`, continuous `B=48` at `2,816 tok/s`; Easy `167/322`, Med `50/383`, Hard `4/350`; AtCoder `125/602`, Codeforces `1/9`, LeetCode `95/444`; `test6.jsonl = 33/175 (18.86%)`; `closed=587/1,055`, `has_final_code=585`, `468/469` caps = greedy loops `median uniq5=0.1613` vs closed `0.8820`, `timeout=12`), 2-mode union = `270/1,055 (25.59%)` (Easy `196/322`, Med `69/383`, Hard `5/350`). Artifacts: `eval/livecodebench/v3_step690k_fast_sft_probe_release_v6_{nothink_ctx4096,think_ctx8192}_full1055/` and `v3_step690k_fast_sft_probe_release_v6_full1055_union_summary.json`.

### Recorded v4-corpus checkpoint results

v4 corpus (`dataset/instinctv2_sft_concise_reasoning_635m_v4`, 616,173 rows /
559,202,079 packed input tokens / 34,578 blocks): v3 non-code rows kept as-is plus a
replaced code-thinking lane of 7,390 UltraData Code_think rows whose reasoning lengths
follow a truncated normal N(2048, 1024^2) over [0, 8192]; no synthesis or truncation was
used. Training continues from the v3 step-3,072 weights with a fresh optimizer and a
recomputed LR schedule (4.9676e-6 -> 2e-6 over 34,578 blocks); it was paused through the
save-and-pause flow at step 3,000 (48,469,768 processed tokens).

Checkpoint provenance: `out/native_sft_concise_reasoning_635m_v4/native_instinctv2_sft_concise_reasoning_635m_v4_1536.npz`
SHA-256 `585879867c748a780774fe35cd9aad6fecbb2c847d4df6bb59e05f07bbcdacfe`;
converted `step03000.pth` SHA-256 `671b4c33ad09ef4d00079bb255054f46979e1fc857f30eb058e51814803391ee`.

| Metric (v4 step 3,000) | v4 | v3 step 3,072 reference |
| --- | ---: | ---: |
| HumanEval+ pass@1 | 0.4421 | 0.4518 |
| HumanEval+ pass@10 | 0.7317 | 0.7439 |
| HumanEval base pass@1 / pass@10 | 0.4713 / 0.7622 | 0.4768 / 0.7561 |
| MBPP+ pass@1 / pass@10 | 0.4802 / 0.7090 | 0.4825 / 0.6958 |
| MBPP base pass@1 / pass@10 | 0.5463 / 0.7884 | 0.5521 / 0.7804 |
| LCB release_v6 latest-175 think pass@1 | 0.0857 | 0.1086 |
| LCB release_v6 latest-175 no-think pass@1 | 0.1200 | 0.1257 |

Artifacts: `eval/evalplus/native_sft_concise_reasoning_635m_v4_step03000_pass10/`
(HumanEval+: 164 tasks x 10 samples, thinking off, temp 0.8/top_p 0.95/top_k 50/seed 42/
max_new 512), plus the matching `eval/livecodebench/native_sft_concise_reasoning_635m_v4_step03000_release_v6_{think,nothink}_ctx4096_latest175/`
runs (1,055 release_v6 prompts restricted to the latest 175, greedy, context 4096, MXFP8
E4M3 KV cache). LCB think-mode detail for this checkpoint: 107/175 generations reached
the 4096-context cap before closing `</think>` (v3 reference: 27), hence `no_code = 107`
and the think pass@1 drop; the no-think run has `no_code = 18` and `timeout = 2`.
Record new rows here only after their JSON artifacts are complete.

### InstinctR1 think-branch probe (step 1,664)

InstinctR1 starts from the V2 1B pretrain acceptance checkpoint
(`checkpoints/native_cublas/cloud_step2004666/native_v2_1b_acceptance_1536.npz`,
step 2,004,666) and trains one epoch on the same v4 corpus (34,578 blocks) with a
fresh SFT schedule 2e-6 -> 1e-5 (warmup 128 updates) -> 2e-6; checkpoints every 128
steps (synchronous). Probe at step 1,664 / 26,917,716 tokens
(npz SHA-256 `beb63b3d763775275b89f67634bf7bf26d11a83b6af9a4af53400088629a267a`,
converted `step01664.pth` SHA-256 `177340db046ec0642ea3ee511622ef5db315bea48b2ce302e28627d81b1788f7`)
through the recorded LCB latest-175 harness:

| Metric | R1 step 1,664 | v4 step 3,000 | v3 step 3,072 |
| --- | ---: | ---: | ---: |
| LCB release_v6 latest-175 think pass@1 | 0.0571 (10/175) | 0.0857 | 0.1086 |
| LCB release_v6 latest-175 no-think pass@1 | 0.1029 (18/175) | 0.1200 | 0.1257 |

At ~4.8% of the epoch the pretrain-based branch is still below the older SFT
lineage; think mode had 139/175 generations hit the 4,096-context cap before
closing `</think>` (`no_code = 141`), while no-think had `no_code = 29` and
`timeout = 5`. Artifacts:
`eval/livecodebench/native_instinct_r1_step01664_release_v6_{think,nothink}_ctx4096_latest175/`
and provenance `eval/evalplus/native_instinct_r1_step01664_lcb_provenance/`.

Retired: the checkpoint behind these numbers (`native_instinct_r1`, steps 1,664 and
3,320) was trained under the legacy batch-global LongRoPE rule and was deleted on
2026-11-21; the run logs are kept under `tmp/archive/native_instinct_r1_legacy_20261121/`
and the evaluation JSON files remain only as historical records. The replacement run
`native_instinct_r1_pos` retrains the same pretrain base and corpus with the fixed
position-unique semantics (branch `codex/longrope-fix`).


8192-context retry, over-context subset only: the 139 latest-175 tasks whose 4096-context
think generation hit the context cap were re-generated with total context 8192 (MXFP8
E4M3 KV capacity 8192, greedy, same seed; `LCB_SUBSET_PATH` filters both generation and
scoring to those 139 ids). At 4096 those 139 tasks had 0 passes (all `no_code`); at 8192
they score 4 passes (pass@1 0.0288; outcomes: no_code 123, failed 11, timeout 1) and
16/139 close `</think>` with final code, but 120/139 still hit the cap. Substituting only
this subset into the original 175-task run leaves the other 36 tasks unchanged at their
4096 results, implying a full-175 think pass@1 of about 0.0800 (not directly measured).
Artifacts: `eval/livecodebench/native_instinct_r1_step01664_release_v6_think_ctx8192_latest175/`
(`subset_ids.json`, subset-scored `latest.metrics.json`; results SHA-256
`52cbced543e41cc72efc8c19785821243b6734fda50361c944637e05bc1739ad`).


### InstinctR1 position-mode probe (step 1,500)

`native_instinct_r1_pos` replaces the retired R1 branch: same V2 1B pretrain
acceptance checkpoint (step 2,004,666), same v4 corpus and SFT schedule
(2e-6 -> 1e-5 -> 2e-6), but trained under the fixed position-unique LongRoPE
semantics (branch `codex/longrope-fix`, `INSTINCT_ROPE_SWITCH_MODE=position`;
`--save_interval 512`, async checkpoints). Paused through the save-and-pause flow
at step 1,500 / 24,241,835 processed tokens. Native npz SHA-256
`96d218de351b3846cde84b7fd4200f7673fe75326b9070468e69dbac0044ab18`; converted
`step01500.pth` SHA-256 `3d16f8bf83c6e448fe15caa17833f6eaf53bbf40ec4b1617a957061859f2f826`;
model config SHA-256 `d0e6a7d12498578ce88ebf5a7013865c98f3d0fd1cb3974c6be1a12aa62a7387`.

| Metric (pos @1,500) | pos step 1,500 | retired R1 step 1,664 | v4 step 3,000 (no-think lineage) |
| --- | ---: | ---: | ---: |
| HumanEval+ pass@1 / pass@10 | 0.2555 / 0.6037 | not measured | 0.4421 / 0.7317 |
| HumanEval base pass@1 / pass@10 | 0.2835 / 0.6402 | not measured | 0.4713 / 0.7622 |
| MBPP+ pass@1 / pass@10 | 0.4294 / 0.6984 | not measured | 0.4802 / 0.7090 |
| MBPP base pass@1 / pass@10 | 0.5082 / 0.7937 | not measured | 0.5463 / 0.7884 |
| LCB release_v6 latest-175 think pass@1 | 0.0457 (8/175) | 0.0571 (10/175) | 0.0857 |
| LCB release_v6 latest-175 no-think pass@1 | 0.0914 (16/175) | 0.1029 (18/175) | 0.1200 |

At 4.3% of the epoch both LCB modes are modestly below the retired-branch probe
(8 vs 10 think passes, 16 vs 18 no-think; single-sample 175-task noise), while
think mode now reaches the 4,096-context cap less often: 758/1,055 full-prompt
generations capped (about 126/175 equivalent) and 269 closed with final code,
with outcomes `no_code = 140`, `failed = 25`, `timeout = 2`. No-think outcomes
were `no_code = 16`, `failed = 141`, `timeout = 2`. EvalPlus uses the recorded
driver (164x10 HumanEval+, 378x10 MBPP+, thinking off, temp 0.8 / top_p 0.95 /
top_k 50 / seed 42 / max_new 512, batch 32). LCB generation: think was generated
over all 1,055 release_v6 prompts and filtered to the latest-175 ids for scoring
(derived `latest.generations.json`, `generation_sha256` patched in
`inference.json`); no-think used `LCB_LATEST_ONLY=1`; both use context 4096 and
the MXFP8 E4M3 KV cache. Artifacts:
`eval/evalplus/native_instinct_r1_pos_step01500_pass10/`,
`eval/evalplus/native_instinct_r1_pos_step01500_lcb_provenance/`, and
`eval/livecodebench/native_instinct_r1_pos_step01500_release_v6_{think,nothink}_ctx4096_latest175/`.

### instinctv2_sft_santitized_2b probe (step 50,688)

`native_instinctv2_sft_santitized_2b` is the first SFT stage trained on
`dataset/instinctv2_sft_santitized_2b` (1,514,592 rows / 77,919 packed 16K blocks /
1,265,404,059 packed valid tokens; assembled token estimate 1,311.1M, think share
33.9% before packing) from the V2 Dense pretrain acceptance checkpoint
(step 2,004,666), with the smooth LongRoPE mode (`model_smooth.config.json`,
smooth_start=4096/smooth_end=8192; accumulated-phase fix commit `1a5fd1b`; LR
2e-6 -> 1e-5 (warmup 128 updates) -> 2e-6 over 77,919 steps). It was paused through
the save-and-pause flow at step 50,688 / 823,006,842 tokens (64.4% of the epoch).
Weights SHA-256 `3f3e1501e18d3782a9343944a26b776545408e0670da0972bedf6439b5f3cf97`;
converted `step50688.pth` SHA-256 `18d991d5a829d3081b50d3caefb7d79f179ffc742098bdc81a7c2659add4250b`.

| Metric (sanitized @50,688) | value | R1 position @30,720 | v4 @3,000 |
| --- | ---: | ---: | ---: |
| HumanEval+ pass@1 / pass@10 | 0.3476 / 0.6463 | 0.4018 / 0.6768 | 0.4421 / 0.7317 |
| HumanEval base pass@1 / pass@10 | 0.3793 / 0.6951 | 0.4232 / 0.7073 | 0.4713 / 0.7622 |
| MBPP+ pass@1 / pass@10 | 0.4524 / 0.6878 | 0.4574 / 0.6931 | 0.4802 / 0.7090 |
| MBPP base pass@1 / pass@10 | 0.5209 / 0.7778 | 0.5291 / 0.7937 | 0.5463 / 0.7884 |
| LCB latest-175 think pass@1 (ctx 8192) | 0.0971 (17/175) | 0.0857 (15/175, ctx 4096) | 0.0857 (ctx 4096) |
| LCB latest-175 no-think pass@1 (ctx 4096) | 0.1257 (22/175) | 0.1257 (22/175) | 0.1200 |

Think@8192 detail: 121/175 capped (no_code), 37 failed, 54 closed with final code;
outcomes by difficulty easy 14/43, medium 3/52, hard 0/80. No-think: 26 capped,
124 failed, 3 timeout; easy 19/43, medium 3/52, hard 0/80. EvalPlus uses the
recorded driver (thinking off, temp 0.8/top_p 0.95/top_k 50/seed 42/max_new 512,
batch 32). Artifacts:
`eval/evalplus/native_instinctv2_sft_santitized_2b_step50688_pass10/`,
`eval/evalplus/native_instinctv2_sft_santitized_2b_step50688_lcb_provenance/`,
`eval/livecodebench/native_instinctv2_sft_santitized_2b_step50688_release_v6_{think_ctx8192,nothink_ctx4096}_latest175/`.
The run is mid-epoch (64.4%) with a different data mixture and the smooth RoPE
semantics, so these numbers are a checkpoint probe, not a final-epoch result.

### instinctv2_sft_santitized_2b probe (step 66,048)

A later probe of the same run, evaluated from the **weights npz** rather than the
resume state: the 66,560 save failed with `PermissionError(13)` because the
periodic archive task held a read handle on the 13 GiB resume file while the
trainer tried to replace it. The trainer had written weights for step 66,048
(1,072,520,943 tokens) but the matching resume never landed, leaving the live
resume at step 65,536 / 1,064,208,249 tokens. EvalPlus requires the checkpoint's
own `progress` metadata, so the evaluator now derives step/tokens from the
weights npz and cross-checks that it carries no optimizer state. Weights SHA-256
`3adb083ad2b66b6f8076f1c68c7201ebba7df564aa0607e6d029dc7c5c647a71`;
converted `step66048.pth` SHA-256 `0250ef7757b43425445e5b3d04b9f3174c426dff0dea7e7b1367ef7795527d7d`.

| Metric | @66,048 | @50,688 | R1 position @30,720 | v4 @3,000 |
| --- | ---: | ---: | ---: | ---: |
| HumanEval+ pass@1 / pass@10 | 0.3610 / 0.6585 | 0.3476 / 0.6463 | 0.4018 / 0.6768 | 0.4421 / 0.7317 |
| HumanEval base pass@1 / pass@10 | 0.3945 / 0.6951 | 0.3793 / 0.6951 | 0.4232 / 0.7073 | 0.4713 / 0.7622 |
| MBPP+ pass@1 / pass@10 | 0.4661 / 0.7143 | 0.4524 / 0.6878 | 0.4574 / 0.6931 | 0.4802 / 0.7090 |
| MBPP base pass@1 / pass@10 | 0.5323 / 0.7963 | 0.5209 / 0.7778 | 0.5291 / 0.7937 | 0.5463 / 0.7884 |
| LCB latest-175 think pass@1 (ctx 8192) | 0.0800 (14/175) | 0.0971 (17/175) | 0.0857 (15/175, ctx 4096) | 0.0857 (ctx 4096) |
| LCB latest-175 no-think pass@1 (ctx 4096) | 0.1086 (19/175) | 0.1257 (22/175) | 0.1257 (22/175) | 0.1200 |

EvalPlus improved over 50,688 in both suites; LCB moved the other way by 3 tasks
in each mode (single-sample 175-task noise; think cap hits 123 vs 121, closed
52 vs 54, so most of the headroom is still consumed by truncated reasoning).
Artifacts: `eval/evalplus/native_instinctv2_sft_santitized_2b_step66048_pass10/`,
`..._step66048_lcb_provenance/`, and
`eval/livecodebench/native_instinctv2_sft_santitized_2b_step66048_release_v6_{think_ctx8192,nothink_ctx4096}_latest175/`.
Report: `eval/auto_eval_native_instinctv2_sft_santitized_2b/REPORT.md`.
Training was then resumed from the 65,536 resume and paused through the
save-and-pause flow at step 66,052 / 1,072,586,204 tokens (weights SHA-256
`a18c70f4b997a6b8f618c5caee06383c5aa17a3f5abbe09a4447a6ad36595fa7`, resume
`6bc3d5313d6b3d4b93959f289bbb47380614daab14008cfbf77e0ba34e40bf7b`), so that npz
path now holds the 66,052 snapshot and no longer the evaluated 66,048 state (the
converted `step66048.pth` is retained for reproduction). Logs for this run are
archived under `docs/reports/20261125_instinctv2_sft_santitized_2b/`.

## Critical gotchas

### LongRoPE switch modes

LongRoPE now combines its short/long factor tables per logical position by
default (`rope_scaling.switch_mode: "position"`, implemented in
`model/rope.py::select_rope_cache` and
`model/dense_cublas/rope.py::mixed_longrope_tables`): a token's encoding depends
only on its own position, so packed document composition and KV-cache decoding
never change an already emitted position. The legacy Phi-3 batch-global rule is
still available as `switch_mode: "batch"` (or `INSTINCT_ROPE_SWITCH_MODE=batch`).
Checkpoints trained with the old rule (all SFT stages through InstinctR1) must be
evaluated with that override to reproduce their recorded numbers, while new runs
should train and evaluate under `position`. Details: `docs/LongRoPE.md`.

### `__package__` hack
Training scripts and `scripts/` files set `__package__` + `sys.path.append` to resolve imports from the repo root. This is intentional — do NOT refactor away without understanding the import chain.

### Working directory matters
- **Training scripts**: MUST run from repo root. Data paths default to `./dataset/`, model paths to `./model/`, output to `./out/`, checkpoints to `./checkpoints/`. Reward model (`../internlm2-1_8b-reward`) lives as a sibling directory of the repo
- **API server / Config WebUI / Chat WebUI**: launch from `scripts/` or use the root BAT launchers. **Eval WebUI** uses the repo-root command in `start_eval_webui.bat`.

### Windows workaround
`trainer/` scripts import `datasets` before `torch` to work around a known pyarrow/torch DLL conflict on Windows. They also import `trainer.compile_cache` before `torch` to configure Inductor (compile cache). Do NOT reorder or remove either.

### Windows + torch.compile (`--use_compile 1`)
`torch.compile` on Windows **requires UTF-8 mode** — torch's own inductor template files (e.g. `torch/_inductor/kernel/mm_grouped.py`) crash with `UnicodeDecodeError: 'gbk' codec can't decode` otherwise. Set `PYTHONUTF8=1` in the environment of the training process (WebUI launches already inject it).

`model/compile_policy.py` sets per-region/accumulated specialization limits to
128/4096, configurable with `INSTINCT_COMPILE_RECOMPILE_LIMIT` and
`INSTINCT_COMPILE_ACCUMULATED_LIMIT`. Limit hits and compiler errors raise instead
of silently using eager training. Do not hide failures with `suppress_errors`,
reset caches per batch, or change shape policy just to avoid the limit.

### Packed and single-document attention

- `INSTINCT_PACKED_ATTENTION_BACKEND=auto|flex|sdpa` controls document-isolated
  packed attention; `INSTINCT_CAUSAL_ATTENTION_BACKEND=auto|flex|sdpa` controls
  plain causal dispatch. They are separate selectors. Preserve the exact
  same-document + causal predicate, label masks, RoPE resets and padding semantics.
- Build shared masks before checkpointed layers. For V2 Dense's 96-wide heads,
  FlexAttention stays traceable inside the outer compiled checkpoint; inserting a
  `torch.compiler.disable` boundary there can leave the whole layer eager.
- The loader intentionally drops `sequence_ids` for one document per row. V2's
  standard-residual training prepares a shared plain causal mask at model entry
  for that branch. Packed Flex alone does not cover the single-document bucket.
- Automatic 96-wide selection is gated on BF16, zero dropout, 16 Q / 4 KV heads
  and the validated PyTorch 2.13 / Blackwell SM12 stack with Triton. CPU, explicit
  caller masks and unsupported modes retain their existing paths. Explicit `flex`
  still checks eligibility and raises for missing dependencies; eligible runtime
  compilation errors are not silently swallowed. Use `sdpa` to select the fallback.
- See `docs/packed_flex_attention.md`, `model/packed_attention.py` and
  `model/flash_attn_4.py`. CUDA output/gradient/isolation and compiled-checkpoint
  tests are needed for dispatch/kernel changes; microbenchmarks alone do not
  establish full-training speed or quality.

### Muon split weights and momentum precision

- General defaults remain FP32 parameters/momentum. Explicit mantissa mode needs
  optimizer `muon` and BF16 parameters. BF16 high bits + uint16 low bits preserve
  the reconstructed FP32 weight update; forward sees truncated BF16 high bits,
  so exact update arithmetic does not imply FP32-master training equivalence.
- BF16 momentum is optional and requires mantissa mode. Momentum/update arithmetic
  stays FP32; the new EMA is stored in BF16 for the next step. This quantization
  changes the trajectory relative to FP32 momentum. Embeddings, tied heads, norms
  and biases assigned to the companion AdamW stay FP32.
- CLI controls override `INSTINCT_MUON_MANTISSA`,
  `INSTINCT_MUON_MOMENTUM_DTYPE`, `INSTINCT_MUON_BATCH_SIZE` and
  `INSTINCT_MUON_WORKSPACE_MB`; zero/omitted chunk limits retain defaults.
  Resume must preserve the saved precision and raw uint16 state. A precision
  change requires a new stage from weights, not silent resume-state conversion.
- Fused V1 and V2 shapes are explicitly gated in `trainer/batched_muon.py` and
  `trainer/muon_kernels.py`; other shapes retain the reference implementation.
  Report measured peak memory separately from per-element storage estimates.
  See `docs/muon_mantissa_fusion.md`, `docs/muon_bf16_momentum.md` and
  `tests/test_muon_v2.py` for evidence and its limits.

### Training CUDA fast paths (Muon + MoE)

Offline whole-step autotuning: `python trainer/autotune.py --config trainer/autotune_pretrain.json`.
Config WebUI exposes this in the **自动调优** tab (prepare/search, progress, results): snapshot the shared
training command/model, launch a detached CPU supervisor, monitor/cancel its owned
process tree, export/apply validated profiles. Profiles also propagate into the
pipeline's pretrain snapshot only. Tuning blocks concurrent panel training;
autotune trial processes must never be recovered as formal training. Keep UI
integration CPU-only and let trainer children enforce full compatibility/audits.
Use `--plan-only` to inspect the search without training. It runs isolated real
pretrain trials, keeps checkpointing enabled, gates on common validation and
training losses, and writes a machine/source/corpus-bound `profile.json` plus
the full launch command. Token-budget feasibility uses binary search separately
for each execution strategy; only OOM/driver-budget failures prune the interval.
Nearby smaller batches still compete on throughput, and nonmonotonic evidence
disables pruning. There is no required or hardcoded throughput target.
Production accepts `--autotune_profile PATH`; explicit
conflicts or changed fingerprints fail, and resume retains its saved batch cursor.
Search is bounded by trial count only, with no total or per-trial timeouts;
manual cancellation still stops the owned process tree.
Current scope is single-GPU standard Dense/MoE from-scratch bucket-streaming
pretraining; not SFT/RL/DDP. See `docs/training_autotune.md` for budgets, supported
search axes and cache behavior. Tests: `python -m pytest tests/test_autotune.py`.

On PyTorch 2.13 / Blackwell SM12 with Triton, shared training code automatically
uses validated Muon NS kernels/graphs, fused FP32 momentum/update operations,
expert BF16 packing and SwiGLU. Gradient checkpointing stays enabled. CPU and
unsupported shapes/dtypes/layouts retain their original paths. See `PLAN.md` for
measured MFU and correctness evidence; do not infer the same speed on other GPUs.

- `INSTINCT_MUON_NS_BACKEND=auto|torch|triton|triton_graph`; default `auto`.
- `INSTINCT_MUON_FUSED_UPDATES=auto|0|1`, `INSTINCT_MOE_FUSED_PACK=auto|0|1`,
  `INSTINCT_MOE_FUSED_SWIGLU=auto|0|1`; all default `auto`.
- Normalized top-2 local production baseline (2026-10-13): 444.821 ms/step,
  34.471% estimated useful BF16 MFU in the recorded 80-step warm window.
  It mixes 2x4096 and 4x2928 batches from the real pretrain_coder_12b Arrow loader.
  See PLAN.md for exclusions and paired 100-step training/validation evidence.
- New validated local defaults: `INSTINCT_MOE_FUSED_ROUTING=auto`,
  `INSTINCT_CAUSAL_ATTENTION_BACKEND=auto` (training causal Flex on Windows SM120),
  `INSTINCT_FLEX_AUTOTUNE=auto`, `INSTINCT_MOE_TRANSPOSED_DW=auto`;
  local CPU training threads default to 1 after initialization and FP32 Muon
  workspace to 256 MiB. Overrides are `INSTINCT_TRAINING_CPU_THREADS` (0 preserves
  platform settings) and `INSTINCT_MUON_WORKSPACE_MB`.
- `INSTINCT_MOE_SELECTIVE_CHECKPOINT`, `INSTINCT_MOE_DIRECT_WEIGHTS`, and
  `INSTINCT_MOE_INNER_CHECKPOINT` are opt-in experiments, default 0. Inner mode
  checkpoints gate/up inside the fused operator; never also replay the whole FFN.
- Inner checkpoint accepts `1` (retain the down-projection input) and `2`
  (recompute it inside backward, reusing an operator-owned temporary). Fixed
  tensor speedups did not transfer to the real larger-batch loader; keep both
  opt-in. `INSTINCT_MUON_PREALLOCATE=1` reserves zero momentum before activation
  allocation without taking an optimizer step; default 0.
- On the validated local Windows RTX 5070 Ti V1 top-2 path, automatic packing
  caps the memory-derived budget at 16,384 tokens for throughput. The final
  value can be lower when memory is tighter; explicit and saved resume budgets
  retain precedence. CLI allocator limits also respect a uniquely matched
  adapter's DXGI process budget. Unsupported/ambiguous adapters fall back.
  Do not assume fully occupied VRAM maximizes MFU or extrapolate this curve to
  unmeasured systems. See PLAN.md for the selective-checkpoint/batch sweep.
- FP8 conversion counts do not establish execution coverage: grouped MoE reads
  expert weights directly and currently executes BF16. Verify kernel traces before
  claiming FP8 speedups. Unsloth FP8 LoRA / NVFP4 inference results do not establish
  full-parameter pretraining support; local probe is experiments/probe_fp8_training.py.
- For the original NS/update/pack/SwiGLU comparison, set NS to `torch` and
  `INSTINCT_MUON_FUSED_UPDATES`, `INSTINCT_MOE_FUSED_PACK`,
  `INSTINCT_MOE_FUSED_SWIGLU` to `0`. Other attention/routing controls are separate.
  `INSTINCT_MUON_BACKEND=native` remains the native optimizer option.
- Preserve explicit FMA, BF16 intermediate rounding, FP32 decay rounding, and
  subnormal handling in these kernels. The symmetric NS GEMMs do **not** change
  the iteration into the rejected Gram recurrence. NS graphs contain only the
  pure transform: never capture a Python LR or replace grad=None with zero.
- Tests: `python -m pytest tests/test_muon_kernels.py`; full compiled parity:
  `python experiments/validate_paired_training_kernels.py --deterministic --output experiments/results/parity.json`.
  Ordinary compiled training has nondeterministic gradients even between
  reference repeats; use the deterministic control when diagnosing kernel drift.

### SwanLab logging
The legacy flag is `--use_wandb`, but the shared logger imports `swanlab as wandb`.
Remote experiment logging is disabled unless that flag is supplied and runs on
the main process. Preserve local logs and the saved run ID used on resume.

### `max_seq_len` is in tokens, not characters
Measure lengths with the repo's tokenizer; character/token ratios vary by
language and code. In bucket packing, also check `bucket_max_seq_len` and the
actual bucket shapes. Keep training lengths within the selected model's context
and distinguish native training context from inference-only RoPE extrapolation.

### Checkpoint paths
- Simple saves: `out/{weight}_{hidden_size}{_moe}.pth`
- Resume checkpoints: `checkpoints/{weight}_{hidden_size}{_moe}_resume.pth`
- Matching configuration: `checkpoints/{weight}_{hidden_size}{_moe}.json`.
  Preserve full resume states (model, optimizer, scaler, epoch/step and data state) alongside
  lightweight inference weights; the latter do not provide an exact resume.
- The `--from_resume 1` flag handles auto-detection; works across GPU count changes

### WebUI model discovery
`web_demo.py` scans `out/` and `checkpoints/` for non-resume `.pth` files and also
accepts a custom path. `scripts/web_demo_utils.py::resolve_model_config_path`
prefers a JSON beside the weight, then the matching JSON in `checkpoints/`, then
legacy `trainer/config_pretrain.json`. Check that fallback before diagnosing a
topology mismatch. The default tokenizer is the repo's `model/` directory.

### Reward model location (RLAIF training)
For PPO/GRPO, the reward model (`internlm2-1_8b-reward`) must be placed **alongside** the instinct repo (sibling directory), not inside it:
```
parent/
├── instinct/
└── internlm2-1_8b-reward/
```

### Instinct V3 LCBv6 CPT / SFT / RLVR / OPD Lessons (Dec 2026)
- **Generic/docstring CPT hits diminishing returns on LCBv6 Medium/Hard:** Across six CPT runs (`Stage 2 690k` → `CPT v1 147k` → `CPT v3 155k` → `CPT v6-L3CoT v2 m10`), HumanEval jumped `+14.0 pp` (`48.2% → 62.2%`) and MBPP `+3.1 pp` (`64.6% → 67.7%`), yet matched 33.1M fast-SFT-probe LCBv6 `full1055` `think@8192` only rose `+18` tasks (`221 → 239`, `20.95% → 22.65%`; Medium stayed `50–59/383`, Hard `3–5/350`). `CPT v6-L3CoT v2 m10` is the strongest base so far (`239` think / `203` nothink / `296` union / `603` submissions); do not burn hours on more generic docstring CPT unless post-trained `pass@8` proves an algorithmic-primitive gap.
- **SFT length distribution governs closure:** `sft_hard_v3` (`1.33B` tok, `54%` `6K–13.2K` monologues, `12%` `crisp_2k`) reached `272/1,055` (`think16k`) but collapsed code coverage to `40.5%` (`628` unclosed). `sft_best_medhard_32k` (`81%` `6K–27K` monologues, `0%` crisp/nothink) worsened closure further. Conversely, `sft_crisp_v1` (`300M`, `≤3.5K` only) lacked deep Hard derivations. Use a **budgeted bell-curve mix** (`sft_budget16k_v5`: `50%` `≤4K`, `19%` `4K–7.5K`, `8%` clean `7.5K–11.5K`, `0%` `>11.5K`, `12%` compcode `nothink`, shortest-clean selection per `problem_hash`) and remember to clear `--exclude_hashes ""` when starting from a fresh CPT base like `m10.npz`.
- **Off-policy 30B SFT monologues crash 1B; on-policy OPD works:** Raw `7.5K`-tok off-policy `Muse-Glimmer-1.5-30B-NVFP4` SFT (`muse_offpolicy_c3`) collapsed to `26/175` (`think16k`) from exposure bias and infinite loops. Keep off-policy Muse traces strictly concise (`≤11.5K`, echo-stripped, abrupt-rejected, WASI-verified) and transfer 30B algorithmic strength primarily via **on-policy `train_opd.py`** (`--teacher_backend http --teacher_vllm_sleep 1`, `cross_vocab_byte_span_kl` `99.9%` coverage).
- **Never run OPD with `--overlong_penalty 0.0` or `--pass_len_bonus 0.0` or from a bloated init:** `opd_v1_stage4b_s100` (`MiniCPM5-2B` OPD+RLVR) proved 1B can reach `85.7%` Easy / `66.4%` Medium / `36.4%` Hard conditional accuracy (`313/1,055` all-time record), but zero length shaping let `avg_tok` balloon `1,330 → 7,250`, crashing closure `79% → 39%` and `nothink` code `1,029 → 546`. `muse_opd_phase2c` started from `avg_tok=8,043` with zero length penalties and hit `9,897` tok/rollout. Always initialize OPD from a high-closure DAPO+MGPO RLVR checkpoint (`avg_tok ≤ 3.5K`), enable `--overlong_buffer_frac 0.20 --overlong_penalty 0.25 --pass_len_bonus 0.20 --unclosed_think_penalty 0.35 --curriculum_mode mgpo`, and keep `--think_ratio 0.85` to preserve `nothink`.
- **Two-GPU live probing:** Save milestones every `20%` in SFT and every `25` steps in RLVR/OPD; pull finished milestones to the local RTX 5070 Ti (`scripts/probe_remote_ckpt_local.py`) to run `latest175` WASI probes in parallel with zero interruption to remote RTX 5090 training. Use the local 4K and 16K settings in Badcase #5. Local 32K and 64K batches remain 12 and 6. Remote RTX 5090 batches remain 48 / 32 / 16 for 16K / 32K / 64K.
- **Pure-SFT unclosed `<think>` is verbatim repetition looping, not tag bugs or inference-only context limits:** Diagnostics on `sft_budget16k_v5` `p0200` (`119/175` unclosed) and `final` (`100/175` unclosed) showed `0` EOS-without-`</think>` cases and `74–81%` hard verbatim/paragraph loops (`tail6k u5` median `0.05–0.12`, onset `12K–18K` chars) when stuck on Medium/Hard dead ends. Paired `16K → 32K` eval on 16K-trained `p0200` gave identical `56/175` closure (`0` closures `>15.5K`, `118/119` loops). Extending coherent depth requires **training** on 32K hard-CoT traces (`sft_best_medhard_32k`), and killing loops requires RLVR negative gradient (`--mask_truncated_nonloop 1` + loop/overlong penalties) + length-guarded OPD. Single-trajectory Muon SFT soups (`soup(p0800, final)`) also regressed (`31` vs `36/175`, `closed 61` vs `75`).
- **Lock every LCBv6 `latest175` selection gate to deterministic greedy (`T=0, seed=42`) + `pass@5` (`--num_samples 5`, `T=0.6`) — never reject checkpoints on a single `T=0.6, n=1` draw (see Badcase #4):** On identical weights (`opd_v1_stage4b_s100`, `sha256: 952ad8361ae3...`), standalone `n=1` `T=0.6` hit `50/175 (28.57%)` vs `39/175 (22.29%)` inside `full1055`, `23.66%` (`207/875` = `41.4/175`; `pass@5=31.43%`) on `n=5`, and `36/175 (20.57%)` greedy `T=0` (`±4–5` passes on `N=175` is 1σ noise). Use **deterministic greedy (`T=0, seed=42`)** for fast, zero-variance checkpoint gating (`nothink@4K` + `think@16K`), pair with **`--num_samples 5 --temperature 0.6 --k 1,5`** (`pass@1` averaged over 5 draws + `pass@5` ceiling; cuts sampling variance 5× and captures ~96% of `pass@10` signal at half the GPU time; verified on `p0800` `nothink`: `pass@5=24.60%` vs `pass@10=25.71%`), and confirm final promotion on **`full1055`** (`N=1,055`) + greedy `nothink@4096 full1055` (`97s` on RTX 5090). Never retire a candidate or claim a regression/lift from a single `T=0.6, n=1` `latest175` draw.
- **Select Base/CPT milestones with greedy (`batch_size=16`) + sampled `pass@5` (`T=0.6, n=5`) on HumanEval & MBPP+ (`scripts/eval_cpt_pass5.py`):** Across all 14 preserved Base/CPT checkpoints (`docs/reports/2026-12-28-v3-cpt-pass5-audit/REPORT.md`), Spearman rank correlation between greedy `T=0` and `pass@5` was only `0.610` on HumanEval and `0.066` on MBPP+, and even greedy `T=0` on `N=164` was sensitive to BF16 batch-GEMM rounding (`v2 m10` dropped `62.20% → 59.76% → 59.15%` across `batch_size 16 → 32 → 64`). Re-evaluating with `n=5` overturned the greedy ranking: **`CPT v6-L3CoT v2 m30`** (`73.16%` Macro `pass@5`, `76.22%` HE `pass@5`) and **`CPT v4 UltraCode Final`** (`72.90%` Macro `pass@5`, `76.22%` HE `pass@5`) beat `v2 m10` (`71.94%` Macro `pass@5`, `73.78%` HE `pass@5`) on RLVR ceiling; **`CPT m10 Pilot s2004`** ranked #1 on strict `MBPP+ T=0.6 pass@1` (`54.44%`) and Macro `p@1` (`53.14%`) via sharpening; and `v2 m39` late degradation (`73.16% → 71.28%` Macro `pass@5`) was confirmed genuine.
- **FP32-Master AdamW RLVR + OPD two-phase rhythm & length-balance fixes (Dec 27–28, 2026):**
  - **FP32 CPU master weights (`--fp32_master_weights 1 --optimizer adamw`)** broke BF16 update deadlock and lifted `Stage 4B s100` monotonically from `36 → 41 → 43/175 (+4.00 pp)` locked greedy `think@16K` and set a new all-time `latest175 pass@5` record **`58/175 (33.14%)`** (vs Stage 4B's `55/175 = 31.43%`) in 19 steps (`rlvr_fp32_s4c_step00019`, `sha256=abe0a708607a...`). Always verify `≥2×` resume size (`~28 GiB`) free in `/dev/shm` before launching full-1B FP32-master runs so atomic `14G` saves never fail.
  - **Versioned weight sync for MoE/fused inference caches:** Never sync FP32 master weights via `p.data.copy_()` (bypasses PyTorch `_version`, leaving cached expert/fused projections stale); always use `p.copy_(mp)` under `torch.no_grad()` + `refresh_fused_decode_projections(model)` and allocate inference stacks outside `torch.inference_mode()`.
  - **OPD length balance & two-phase cadence:** Always enable `--length_norm_pos 1 --length_norm_neg 1 --neg_ratio 0.85 --align_eos 0` in `train_opd.py` (legacy `--neg_ratio 0.50` without `length_norm_pos` forced `+0.05/tok` positive length drift and zeroed negative penalties on 0-pass steps). Even with length normalization, cross-tokenizer `MiniCPM5-2B` OPD (teacher locked greedy `latest175`: `75/175 = 42.86%`, median win length `7,731` tok) injects Medium/Hard precision (`64.2%→69.2%`, `+6` new solves in 25 steps, `nothink 33→36`) while drifting CoT length upward if launched before high closure (`avg_tok ≤ 3.5K`); run **Pure FP32 DAPO+MGPO RLVR** (`train_code_rlvr.py`, zero OPD) first/after to drive closure high and harvest greedy wins.
  - **Controlled 8L Shared+Zero-Init MoE vs Dense Control 8M pilot:** `1.189B / 1.076B active` cleared the speed gate (`93%` train / `95%` decode of Dense Control) and won `nothink@4K` (`38` vs `36/175`), but pure SFT on long R1 traces increased greedy `think@16K` loops (`28` vs `33/175`), failing the `REPORT.md` §5 MoE promotion gate.
  - **Remote 208-core WASI grading & `MiniCPM5-2B` eval:** Install `wasmtime` + `wasi-python` directly via Aliyun PyPI mirror (bypass `network_turbo` proxy) and `chmod 700 wasi_cache` for ~0–2s pipelined drain; use `--model_backend hf` (`add_special_tokens=False`, auto `enable_thinking`, dual EOS `[1, 130073]`) or `vLLM` for fast `MiniCPM5-2B` calibration.
  - **Breakthrough GitHub sync (mandatory):** Commit and push updated reports, audit certificates, and code fixes to GitHub every time a verified breakthrough is achieved (never stage weights, resume states, raw datasets, or binaries).

## Dataset formats

- **Pretrain**: `{"text": "..."}` (one row per line in JSONL)
- **SFT / LoRA / RLAIF**: `{"conversations": [{"role": "...", "content": "..."}, ...]}` (OpenAI chat format). Tool calls embedded in `conversations` with `tools`, `tool_calls`, `tool` roles.
- **DPO**: `{"chosen": [...], "rejected": [...]}`; **Agent RL**: `{"conversations": [...], "gt": [...]}`.
- The compiled `.parquet` form of any of these carries the same rows under the
  same key names (see `dataset_compiler/README.md` for the column types).

### Dataset identity hygiene (mandatory)

Every dataset added or reused for pretraining, CPT, SFT, LoRA, DPO, RLAIF,
Agent RL, or distillation MUST pass an identity-oriented data-cleaning step
before it is used for training. Do not assume that a public, filtered, or
Qwen-generated dataset is free of model-identity contamination.

- The target model identity is **InstinctV1Moe**. Training data must not teach
  the assistant to claim that it is Qwen, 通义千问, 千问, Alibaba Cloud, 阿里云,
  阿里巴巴, or another unrelated model/provider. Also remove or normalize
  self-referential answers that identify the assistant as a different named
  model, unless the sample is explicitly an evaluation-only example.
- For chat/SFT-style data, inspect both user prompts and assistant targets.
  Drop identity-centric samples with contaminated targets, or rewrite them to
  a canonical InstinctV1Moe answer. Apply the same check to both `chosen` and
  `rejected` responses in DPO data and to generated assistant turns in RLAIF,
  Agent RL, and distillation data.
- For pretraining/CPT text, do not blindly delete every factual mention of a
  third-party model. Preserve ordinary knowledge when appropriate, but remove
  self-identification passages, model-card-style promotional text, and
  question/answer examples that make the trained assistant adopt that identity.
- Never perform a blind string replacement such as `Qwen` -> `InstinctV1Moe`;
  this creates false facts. A Qwen/Alibaba factual answer should be removed,
  retained as non-identity knowledge, or rewritten by a reviewed transformation.
- Add a small, reviewed identity anchor set to the final SFT mix. It should
  consistently answer variants of “你是谁/What model are you?” with
  `我是 InstinctV1Moe，一个从头训练的语言模型。` and should state that the
  model has no subjective consciousness or personal experiences. Keep identity
  anchors small (normally about 0.5%--2% of the final SFT mix) so they do not
  dominate normal behavior.
- Every cleaning run MUST emit provenance and audit information: source
  repository and revision, input/output row counts, dropped/rewritten counts,
  identity-keyword hit counts, schema/length-filter counts, and output SHA-256.
  Keep the original source data; name the cleaned training artifact with an
  explicit `clean` or `identity_clean` suffix and do not overwrite raw data.
- Use `scripts/data_builder/filter_anomaly_candidates.py` as the first-pass triage
  CLI for suspicious questions and identity contamination. It supports JSONL,
  gzip JSONL, Parquet, and shard directories; it emits whole rows with source
  path, row number, rule hits, reviewer instructions, and a companion hash
  report. Treat its output as AI/human review candidates, never as automatic
  deletion decisions. Example:

  ```bash
  python scripts/data_builder/filter_anomaly_candidates.py dataset/sft_t2t_mini.jsonl \
    --profile all --output dataset/review_candidates/t2t_mini_candidates.jsonl
  ```

- Before training, audit every selected artifact, including generated JSONL,
  compressed JSONL, and compiled Parquet. Review keyword hits instead of
  treating a zero-hit grep as sufficient proof. A basic text audit can start
  with:

  ```bash
  rg -i -n "qwen|通义千问|千问|alibaba cloud|阿里云|阿里巴巴|通义万相|通义听悟" dataset/
  ```

  Matches in tokenizer vocabulary, compatibility code, or conversion configs
  do not establish model identity and must not be “cleaned” by changing the
  tokenizer or the Qwen3-compatible serialization path. The check is for
  trainable content and generated assistant behavior.

## Key arguments for `eval_llm.py`

| Flag | Purpose |
|------|---------|
| `--load_from model` | Use raw `.pth` weights |
| `--load_from ./instinct-3` | Use transformers-format model |
| `--weight full_sft` | Weight name prefix (only with `--load_from model`) |
| `--checkpoint_path PATH --config_path PATH` | Explicit raw weight and its matching topology/RoPE JSON |
| `--use_moe 1` | MoE model |
| `--lora_weight lora_medical` | Apply LoRA on top |
| `--inference_rope_scaling` | Enable default YaRN; use `--config_path` for saved LongRoPE settings |
| `--open_thinking 1` | Adaptive thinking mode |
| `--inference_compile auto\|full\|off` | Inference optimization mode |
| `--benchmark livecodebench` | LiveCodeBench generation/evaluation; see `--lcb_*` options |

## Model conversion
`scripts/convert_model.py` provides torch/Transformers conversion and LoRA merge.
The compatibility export selects Qwen3 Dense or Qwen3 MoE classes. Its functions
use the module-level `lm_config`; the example main block hardcodes the legacy
8-layer Dense model. Load the real checkpoint configuration and set paths before
running it. `convert_torch2transformers_instinct` preserves custom Instinct code
and LongRoPE semantics that the Qwen3 export explicitly rejects (retained-start
thresholds or separate short/long attention factors).

## Where to read more
- `data_relay/README.md` / `data_relay/config.example.toml` — relay deployment, AutoDL token refresh, transfer channels, and disk management (verify implementation when comments differ)
- `PLAN.md` — dated performance experiments, correctness gates and historical baselines; match the recorded topology/hardware before reusing a number
- `scripts/config_template_defaults.json` / `scripts/config_templates.py` — shared presets, recipes and template migration; `trainer/config_*.json` — standalone model configurations
- `docs/training_pipeline.md` — pipeline, stage/resume distinctions and ETA; `docs/compact_dataset_cache.md` — cache design; `scripts/data_loader/README.md` — loader entry points
- `docs/packed_flex_attention.md` — packed/causal Flex dispatch and V2 compiled checkpointing
- `docs/training_autotune.md` — isolated search, profiles and production compatibility
- `docs/muon_bf16_momentum.md` / `docs/muon_mantissa_fusion.md` — precision contracts and measured validation; `docs/muon_low_precision_audit.md` includes historical pre-fusion results
- `dataset_compiler/README.md` / `scripts/data_builder/README.md` — Rust compilation/verification and data preparation/audit entry points
- `data_relay/deploy/ONLINE.md` — monitor/proxy deployment; keep its private staging archives and credentials out of the repository
- `docs/gsm8k.md` / `docs/humaneval.md` / `docs/eval_webui.md` — benchmark harness and Eval WebUI details
- `docs/repo_layout.md` — repository map: training / data acquisition / artifacts & checkpoints / tools, tracked-vs-ignored status, stable-path contract and cleanup rules
