# Instinct V3 1B Dense — Stage 2 16K Decay Operational SOP

**Last verified against live server & codebase:** `2026-12-13 20:54 CST` (`feat/jax-optimized` @ `8471ad1`, 21/21 patched files byte-for-byte identical on remote host).  
**Scope:** Operating, monitoring, checkpoint-souping, downloading, converting, and gating the **live** 12.00B `pretrain_v3_wsd_decay_16k_v2_xz` Stage 2 Decay run (11-component LCB v6-specialized mix in `scripts/data_builder/v3_wsd_plan.py`).  
**Target:** Deliver the strongest verified native-16K base checkpoint before post-training (SFT / OPD / WASI-RLVR), without risking unsaved progress, OOMs, LR cliffs, or `/` overlay exhaustion.

---

## Live Server Baseline & Hard Safety Invariants

| Resource | Verified Live State (`2026-12-13 ~20:54 CST`) |
|---|---|
| **Remote Host** | `root@connect.westc.seetacloud.com:11015` (`autodl-container-e76b459451-576995ec`) |
| **GPU / RAM** | 1× RTX 5090 (`32,607 MiB` VRAM, Driver `595.71.05`, CUDA `13.2`), `100%` util, `575W`, `84°C`, **`27,086 MiB` used** (`~5.4 GiB` headroom) · `754 GiB` RAM (`641 GiB` avail) |
| **Live Processes** | `v3_stage2_watcher.py` (PID `206955`) → `trainer/train_cublas.py` (PID `207167`, launched `13:42:31`) · `v3_decay_status_reporter.py` (PID `206639`) |
| **Code & Python** | `/root/autodl-tmp` is **not a git repo** (patched via `/root/instinct-runtime/stage2_staging/apply_stage2_patch.py`). Default non-login SSH `$PATH` has **no `python3`** — always use `/root/instinct-runtime/venv/bin/python` (Torch-free) or launch via `/root/instinct-runtime/run_v3_decay_16k.sh` (loads `runtime_environment.json` and unsets empty `CUDA_VISIBLE_DEVICES`). Helper scripts live in `/root/instinct-runtime/` (`prepare_cublas_stage2_resume.py`, `average_cublas_checkpoints.py`); `convert_cublas_checkpoint.py` runs **locally** (requires `torch` + `datasets`). |
| **Live Training Recipe** | Tier 0: `--config_path /root/instinct-runtime/config_instinct_v3_16k.json`, `--data_path /tmp/autodl/pretrain_v3_wsd_decay_16k_v2_xz`, `--tokenizer_path ./model_v3`, `--compute_profile v2_mxfp8_16k --fp8 1 --fp8_filter auto --dtype bfloat16 --param_dtype bf16`, `--fused_ops --attention_backend cudnn --attention_cudnn_min_seq 4096`, `--optimizer muon --muon_mantissa 1 --muon_momentum_dtype fp32 --muon_batch_size 16 --muon_workspace_mb 512 --muon_gemm_backend cublas`, `--allocator_backend async --allocator_cache_mib 128 --allocator_release_mib 30720`, `--batch_size 1 --max_seq_len 16384 --sequence_buckets 16384 --accumulation_steps 6` (`98,304` tok/step), `--learning_rate 0.0002657 --lr_schedule sqrt --lr_min_ratio 0.005 --weight_decay 0.1 --adam_beta2 0.95 --z_loss_coef 1e-4`, `--packing --packed_attention --copy_prefetch --async_checkpoint --tune`, `--use_grad_checkpoint 5 --ckpt5_hybrid_layers 24 --loss_chunk_size 2048`, `--save_weight pretrain_v3_wsd_decay_16k_v2 --log_interval 12 --save_interval 6000` |
| **Disk Split (CRITICAL)** | **`/` overlay (`30 GiB` total, `~20 GiB` free):** holds `/root/instinct-runtime/{checkpoints,out}`. Note `/root/autodl-tmp/{checkpoints,out}` are **symlinks onto `/`**. The live `8.1 GiB` resume `.npz` needs `~8.1 GiB` transient `.tmp` headroom on every save (plus `2.15 GiB` final weights at 100%). **Never place extra resume copies, soup files, or `.pth` exports under `checkpoints/` or `out/` on `/`.**<br>**`/root/autodl-tmp` (`/dev/md0`, `50 GiB` total, `~31 GiB` free):** holds `stage1_final/` (`8.3 GiB`), `dataset/` (`11 GiB`), and weights-only Model Soup snapshots under `/root/autodl-tmp/stage2_soup/` (`~2.15 GiB` each; reporter requires `>= 10 GiB` free).<br>**`/dev/shm` (`45 GiB` total, `~43 GiB` free):** XZ ring buffer (`/dev/shm/instinct_xz_decay`). |

> [!CAUTION]
> **Operational Safety Rules (Non-Negotiable)**
> 1. **Never kill or signal `train_cublas.py` directly.** Always pause cleanly with `/root/instinct-runtime/checkpoints/.pause_request` and wait for `Native training paused: verified full state at step ...` + exit code `42`.
> 2. **Windows PowerShell 5.1 SSH Rule (`AGENTS.md`):** Never pass pipes (`|`), embedded double quotes (`"`), `;`, `$()`, or destructive command names in a PowerShell argument to `ssh.exe`. Run minimal, pipe-free remote commands (`nvidia-smi`, `df -h`, `cat`, `tail`, `ls`) and filter locally — or open an interactive SSH shell (`ssh -p 11015 root@connect.westc.seetacloud.com`) / run base64-encoded UTF-8 LF scripts via Python `subprocess.run`.
> 3. **Do not re-run `prepare_cublas_stage2_resume.py`** against an active Stage 2 checkpoint (`steps > 0`).

---

## 0. Completed Pre-Launch & Handoff Milestones (Already Verified)

- [x] **Codebase parity verified:** `feat/jax-optimized` @ `8471ad1` contains `8889ebb`, `945e4bd`, `0f7d586`, `8471ad1`; `git diff --stat origin/feat/jax-optimized...origin/master` is empty. All 21 remote patched files match `8471ad1` byte-for-byte.
- [x] **Stage 1 completed & archived (`2026-12-13 13:37–13:38`):** `epoch=1`, `steps=3,246,744`, `processed_tokens=39,895,990,272` (`39.90B`), `accumulated=0`, `0` pending `gradient/` entries. Read-only archive + `SHA256SUMS.json` verified at `/root/autodl-tmp/stage1_final/pretrain_v3_wsd_stable_ckpt5_1536{,_resume}.npz`.
- [x] **Stage 2 dataset intact:** `/root/autodl-tmp/dataset/pretrain_v3_wsd_decay_16k_v2_xz` has all 23 shards (`10.58 GiB`) and `manifest.json` (`total_tokens=11,998,528,634`, `vocab_size=24576`, `eos_id=2`).
- [x] **Stage 1 → Stage 2 handoff materialized (`13:42:31`):** 224 Muon momentum tensors upcast `bf16 → fp32`, companion AdamW `betas=[0.9, 0.95]`, native 16K config (`rope_theta=1e6`, `rope_scaling=null`, `use_grad_checkpoint=5`) verified at `/root/instinct-runtime/checkpoints/pretrain_v3_wsd_decay_16k_v2_1536_resume.npz`.
- [x] **4K → 16K transition settled cleanly (`0.0B → 0.81B`):** `0` NaN/Inf across 4,107 log points; mean loss dropped smoothly (`1.178 → 1.039 → 0.990 → 0.961 → 0.923`) at steady `~31.1k tok/s`. **No restart for a 2B constant-LR bridge is needed** (and inserting one in `train_cublas.py` without code changes would cause an instant `-40.4%` LR cliff drop at 2.0B because `scheduled_lr` always indexes `u = processed_tokens / total_tokens` from `0`).

---

## 1. Live Run Monitoring (`0.8B → 12.0B`, Default Uninterrupted Path)

Let PID `207167` run uninterrupted to `epoch=1` (`732,376` micro-steps, `12.00B` tokens, ETA `~100.3h` / `~4.18 days` from `0.81B` at `~31.1k tok/s`).

### 1.1 Safe Read-Only Health Checks (Windows PowerShell 5.1 Safe — Pipe-Free)

Run these minimal commands from local PowerShell (zero pipes, zero quotes, zero writes):

```powershell
# GPU temperature, power, VRAM (~27.1 / 32.6 GiB expected)
ssh -p 11015 root@connect.westc.seetacloud.com nvidia-smi

# Disk headroom (KEEP / >= 10 GiB free and /root/autodl-tmp >= 10 GiB free)
ssh -p 11015 root@connect.westc.seetacloud.com df -h / /root/autodl-tmp /dev/shm

# Structured progress JSON (steps, updates, processed_valid_tokens, latest loss)
ssh -p 11015 root@connect.westc.seetacloud.com cat /root/instinct-runtime/logs/v3_decay_16k_v2.status.json

# Latest 30 training log lines + async checkpoint writes
ssh -p 11015 root@connect.westc.seetacloud.com tail -n 30 /root/instinct-runtime/logs/v3_decay_16k_v2.log

# Check Model Soup auto-archived weights once progress >= 85% (~10.2B tok)
ssh -p 11015 root@connect.westc.seetacloud.com cat /root/autodl-tmp/stage2_soup/soup_manifest.json
```

> [!NOTE]
> `trainer/train_cublas.py` logs `loss`, `learning_rate`, `epoch_time`, and `tokens/s` — it **does not log `grad_norm`** (`optimizer.step()` return dict is discarded at `train_cublas.py:677`). Monitor for `NaN`/`Inf` loss, sustained loss regression across multiple 12k-step windows, sustained `tokens/s < 25,000`, VRAM spikes near `32 GiB`, or disk headroom dropping below `10 GiB`.

### 1.2 Expected Live `sqrt` LR Schedule (`lr0=2.657e-4`, `lr_min_ratio=0.005`)

| Progress | Tokens | Micro-Step (`B=1, L=16384`) | Expected LR | Milestone / Action |
|---:|---:|---:|---:|---|
| `6.7%` | `0.81B` | `49,284` | `1.97e-4` | Baseline verified (`2026-12-13 20:54`) |
| `16.7%` | `2.00B` | `122,070` | `1.58e-4` | Routine health + disk check |
| `41.7%` | `5.00B` | `305,176` | `9.50e-5` | Optional mid-run weights extraction & fast eval (Section 2) |
| `70.8%` | `8.50B` | `518,799` | `4.32e-5` | Verify `/root/autodl-tmp` has `>= 15 GiB` free before 85% soup starts |
| **`85.0%`** | **`10.20B`** | `~622,520` | `2.19e-5` | **Auto Soup #1** → `/root/autodl-tmp/stage2_soup/weights_p85_step*.npz` |
| **`90.0%`** | **`10.80B`** | `~659,138` | `1.49e-5` | **Auto Soup #2** → `/root/autodl-tmp/stage2_soup/weights_p90_step*.npz` |
| **`95.0%`** | **`11.40B`** | `~695,757` | `8.01e-6` | **Auto Soup #3** → `/root/autodl-tmp/stage2_soup/weights_p95_step*.npz` |
| **`100.0%`** | **`12.00B`** | `732,376` | `1.33e-6` | **Final weights** → `/root/instinct-runtime/out/pretrain_v3_wsd_decay_16k_v2_1536.npz` |

### 1.3 Clean Pause & Resume (Only If Intervention Is Required)

Run **inside an interactive SSH session** on the server:

```bash
# 1. Request clean pause at the next optimizer boundary (accumulated == 0)
touch /root/instinct-runtime/checkpoints/.pause_request

# 2. Wait until PID exits cleanly with code 42 and writes both weights + resume
tail -f /root/instinct-runtime/logs/v3_decay_16k_v2.log
# Expected line: "Native training paused: verified full state at step <N>."

# 3. Verify watcher recorded PAUSED and no trainer process remains
cat /root/instinct-runtime/v3_stage2_watcher_state.json
```

To resume later without rebuilding the checkpoint:

```bash
rm -f /root/instinct-runtime/checkpoints/.pause_request
bash /root/instinct-runtime/start_v3_stage2_watcher.sh
```

---

## 2. Optional Mid-Run Base Checkpoint Probe (`~5.0B–6.0B` Tokens, Zero GPU Impact)

Do **not** pause training for the mid-run check. Because `checkpoint.write()` atomically replaces `pretrain_v3_wsd_decay_16k_v2_1536_resume.npz` every `6,000` steps, you can stream-extract a lightweight weights-only `.npz` (`~2.15 GiB`) on CPU into `/root/autodl-tmp/stage2_mid/` while training continues at full speed.

- [ ] **Remote (interactive SSH session):** verify `/root/autodl-tmp` has `>= 15 GiB` free, then extract weights-only `.npz`:
  ```bash
  df -h /root/autodl-tmp
  /root/instinct-runtime/venv/bin/python -c "
  import sys; sys.path.insert(0, '/root/instinct-runtime')
  from average_cublas_checkpoints import extract_weights_from_resume
  print(extract_weights_from_resume(
      '/root/instinct-runtime/checkpoints/pretrain_v3_wsd_decay_16k_v2_1536_resume.npz',
      '/root/autodl-tmp/stage2_mid/stage2_mid_weights.npz',
  ))
  "
  ```
- [ ] **Local (Windows repo root):** download `/root/autodl-tmp/stage2_mid/stage2_mid_weights.npz` via AutoDL JupyterLab HTTPS (fast, `10–50+ MiB/s`) to `out/stage2_mid_weights.npz`, convert locally to BF16 `.pth`, and run fast HumanEval + GSM8K checks:
  ```powershell
  python scripts/convert_cublas_checkpoint.py `
    --input out/stage2_mid_weights.npz `
    --output out/stage2_mid_weights.pth `
    --dtype bf16

  python eval_humaneval.py --mode all `
    --load_from model_v3 `
    --checkpoint_path out/stage2_mid_weights.pth `
    --prompt_style base --temperature 0.0 --batch_size 16 `
    --output eval/stage2_mid_humaneval.jsonl

  python eval_gsm8k.py --mode all `
    --load_from model_v3 `
    --checkpoint_path out/stage2_mid_weights.pth `
    --prompt_style base --temperature 0.0 --limit 300 `
    --output eval/stage2_mid_gsm8k.jsonl
  ```
- [ ] **Confirm healthy trajectory** over Stage 1 pre-decay (`HumanEval 25.0%`, `GSM8K 10.33%`), then remove the temporary remote probe file so `/root/autodl-tmp` keeps full headroom for the late-decay soup:
  ```bash
  # Remote (interactive SSH session)
  rm -rf /root/autodl-tmp/stage2_mid
  ```

---

## 3. Late-Decay Snapshots & Optional Pure-BF16 Tail Gate

### 3.1 Default Path (Recommended): Automatic Weights-Only Soup Snapshots

`v3_decay_status_reporter.py` (PID `206639`) already watches the persisted resume archive every 5s and extracts weights-only `.npz` files into `/root/autodl-tmp/stage2_soup/` at **85% (`10.2B`), 90% (`10.8B`), and 95% (`11.4B`)** (`3 × 2.15 = 6.45 GiB` on `/dev/md0`, leaving `~24.5 GiB` free). Combined with the final **100% (`12.0B`)** weights, this gives **4 clean late-decay checkpoints** with zero code changes and zero GPU pause.

- [ ] *(Optional — only if you want 5 checkpoints at `10.0B / 10.5B / 11.0B / 11.5B / 12.0B`)*: before progress reaches `83%`, update `SOUP_MILESTONES` in `/root/instinct-runtime/v3_decay_status_reporter.py` from `(85, 90, 95)` to `(83.33, 87.5, 91.67, 95.83)` and restart **only** `v3_decay_status_reporter.py` (never touch PID `207167`). Verify `/root/autodl-tmp` keeps `>= 22 GiB` free (`4 × 2.15 = 8.6 GiB`).

### 3.2 Optional Engineering Gate: Pure-BF16 Precision Tail (`8.5B → 12.0B`) or Larger `accumulation_steps`

> [!WARNING]
> **Do NOT attempt the original draft's `--compute_profile tensorwise --fp8 0` or `--legacy_accumulation_steps 6` workarounds.**
> - `--compute_profile tensorwise` skips `training_profile.apply()`, disabling `mxfp8_cache_ffn` (`+3.79 GiB` VRAM at `ckpt5_hybrid_layers=24`, risking OOM on 32 GiB), disabling `attention_frost_backward`, and dropping `attention_plan_limit` from `320 → 128` (skipping 16K warmup and causing cuDNN plan eviction stalls, plus ~2× BF16 slowdown = `~57–70h` for 3.5B tokens).
> - `--legacy_accumulation_steps` is only used for legacy `.pth` imports (`model/dense_cublas/legacy_checkpoint.py:23`), **not** native `.npz` resumes (`trainer/train_cublas.py:524-526` hard-fails on `accumulation_steps` change).
> - Weights-only tail restart (dropping optimizer state + 16-bit Muon mantissas + restarting `sqrt` on 3.5B shards) introduces truncation/cold-start shock and over-collapses LR (`0.60×` at midpoint, `0.33×` at floor).

Only pursue a BF16 tail or accumulation-step change **after** implementing and unit-testing these prerequisites locally first:
1. Add a dedicated `v2_bf16_16k` profile in `model/dense_cublas/training_profile.py` (`--fp8 0`, `mxfp8_training=False`, `mxfp8_cache_ffn=False`, keeping `attention_plan_limit=320`, `attention_frost_backward=True`, `attention_frost_max_docs=48`, `activation_token_capacities=[16384]`), and validate a lowered `--ckpt5_hybrid_layers` (`8`–`12` or `0`) fits `< 29 GiB` on RTX 5090.
2. Add a tested resume-metadata migration script that (at `accumulated == 0`):
   - sets `meta['fp8'] = False` (required by `model/dense_cublas/checkpoint.py:351`);
   - removes the 6 `NATIVE_PRECISION_KEYS` from `meta['config']`;
   - sets `meta['progress']['compute_options']['compute_profile'] = 'v2_bf16_16k'` (inside `meta['progress']`, **not** top-level `meta`);
   - if changing `accumulation_steps`, updates `meta['progress']['accumulation_steps']`;
   - keeps `meta['progress']['xz_cursor']`, `meta['progress']['processed_tokens']`, and all FP32 Muon/AdamW tensors + uint16 mantissas intact;
   - passes `--fp8_filter auto` and every matching `compute_options` / `data_options` flag from `run_v3_decay_16k.sh`.
3. Keep all Model Soup inputs within the **same** compute profile (or exclude `native_*` keys from the config equality check in `scripts/average_cublas_checkpoints.py:196-201`).

---

## 4. Stage 2 Completion, Model Soup, Download & Local BF16 Conversion

### 4.1 Verify Completion & Archive on `/root/autodl-tmp` (`50 GiB` `/dev/md0`)

Run **inside an interactive SSH session** after `v3_stage2_watcher_state.json` shows `"phase": "COMPLETED"`:

- [ ] Confirm clean Stage 2 exit (`epoch=1`, `steps=732376`, `accumulated=0`, `0` pending `gradient/` entries):
  ```bash
  cat /root/instinct-runtime/v3_stage2_watcher_state.json
  cat /root/instinct-runtime/logs/v3_decay_16k_v2.status.json
  ls -lh /root/instinct-runtime/out /root/instinct-runtime/checkpoints /root/autodl-tmp/stage2_soup
  ```
- [ ] Generate `/root/instinct-runtime/SHA256SUMS.json` (matching `scripts/download_remote_checkpoint.py --stage stage2` schema) so fast JupyterLab HTTPS download works with full SHA-256 verification:
  ```bash
  /root/instinct-runtime/venv/bin/python -c "
  import hashlib, json, time
  from pathlib import Path

  root = Path('/root/instinct-runtime')
  rels = [
      'out/pretrain_v3_wsd_decay_16k_v2_1536.npz',
      'checkpoints/pretrain_v3_wsd_decay_16k_v2_1536_resume.npz',
  ]
  files = {}
  for rel in rels:
      p = root / rel
      h = hashlib.sha256()
      with p.open('rb') as f:
          for chunk in iter(lambda: f.read(16 * 1024 * 1024), b''):
              h.update(chunk)
      files[rel] = {'bytes': p.stat().st_size, 'sha256': h.hexdigest()}
  out = {'archived_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'files': files}
  (root / 'SHA256SUMS.json').write_text(json.dumps(out, indent=2, sort_keys=True) + '\n', encoding='utf-8')
  print(json.dumps(out, indent=2))
  "
  ```

### 4.2 Build Late-Decay Model Soups on Remote CPU (`/root/autodl-tmp/stage2_soup/`)

Verify `df -h /root/autodl-tmp` has `>= 10 GiB` free before writing the two `2.15 GiB` soup outputs (`~4.3 GiB` total). Never write soup outputs under `/root/instinct-runtime/checkpoints` (`/` overlay).

- [ ] Inspect exact archived snapshot filenames in `/root/autodl-tmp/stage2_soup/soup_manifest.json`:
  ```bash
  cat /root/autodl-tmp/stage2_soup/soup_manifest.json
  ```
- [ ] Build **4-checkpoint recency-weighted soup** (`85% / 90% / 95% / 100%`, FP64 → BF16 IEEE RTNE):
  ```bash
  P85=$(ls /root/autodl-tmp/stage2_soup/weights_p85_step*.npz)
  P90=$(ls /root/autodl-tmp/stage2_soup/weights_p90_step*.npz)
  P95=$(ls /root/autodl-tmp/stage2_soup/weights_p95_step*.npz)
  P100=/root/instinct-runtime/out/pretrain_v3_wsd_decay_16k_v2_1536.npz

  /root/instinct-runtime/venv/bin/python /root/instinct-runtime/average_cublas_checkpoints.py \
    --inputs "$P85" "$P90" "$P95" "$P100" \
    --weights 0.10 0.20 0.30 0.40 \
    --output /root/autodl-tmp/stage2_soup/instinct_v3_stage2_soup_w4.npz
  ```
- [ ] Build **3-checkpoint uniform tail soup** (`90% / 95% / 100%`) for comparison:
  ```bash
  /root/instinct-runtime/venv/bin/python /root/instinct-runtime/average_cublas_checkpoints.py \
    --inputs "$P90" "$P95" "$P100" \
    --output /root/autodl-tmp/stage2_soup/instinct_v3_stage2_soup_u3.npz
  ```
  *(If you expanded `SOUP_MILESTONES` to 4 pre-final snapshots at `10.0B / 10.5B / 11.0B / 11.5B`, pass all 5 inputs with `--weights 0.10 0.15 0.20 0.25 0.30` to build `instinct_v3_stage2_soup_w5.npz`.)*
- [ ] Record remote SHA-256 checksums for the soup archives:
  ```bash
  sha256sum /root/autodl-tmp/stage2_soup/instinct_v3_stage2_soup_*.npz
  ```

### 4.3 Download Candidates & Convert Locally to BF16 `.pth`

`scripts/convert_cublas_checkpoint.py` requires `torch` + `datasets` and is not installed in the remote Torch-free venv. Download weights-only `.npz` files (~2.15 GiB each) to the local workstation first.

- [ ] Download final Stage 2 weights (and optionally full `8.1 GiB` resume if archiving locally) via fast JupyterLab HTTPS:
  ```powershell
  # Weights only (~2.15 GiB, fast 10-50+ MiB/s over AutoDL JupyterLab HTTPS)
  python scripts/download_remote_checkpoint.py --stage stage2 --files weights --channel jupyter --workers 16
  ```
- [ ] Download `instinct_v3_stage2_soup_w4.npz` and `instinct_v3_stage2_soup_u3.npz` from `/root/autodl-tmp/stage2_soup/` (via AutoDL JupyterLab file download or HTTP push) into `out/` and verify their SHA-256 checksums match Section 4.2.
- [ ] Convert all three candidates locally to BF16 `.pth` (each writes its matching sanitized `.json` config sidecar automatically):
  ```powershell
  python scripts/convert_cublas_checkpoint.py `
    --input out/pretrain_v3_wsd_decay_16k_v2_1536.npz `
    --output out/pretrain_v3_wsd_decay_16k_v2_1536.pth `
    --dtype bf16

  python scripts/convert_cublas_checkpoint.py `
    --input out/instinct_v3_stage2_soup_w4.npz `
    --output out/instinct_v3_stage2_soup_w4.pth `
    --dtype bf16

  python scripts/convert_cublas_checkpoint.py `
    --input out/instinct_v3_stage2_soup_u3.npz `
    --output out/instinct_v3_stage2_soup_u3.pth `
    --dtype bf16
  ```

---

## 5. Final Base Evaluation & Calibrated Go / No-Go Gate

Evaluate all three local BF16 checkpoints (`12.0B final`, `soup_w4`, `soup_u3`) using the **V3 `model_v3` tokenizer** and identical protocol to the Stage 1 `ckpt5` report (`docs/reports/2026-12-13-v3-wsd-stable-ckpt5-eval/REPORT.md`).

### 5.1 Verified Local Benchmark Commands (Repeat per Candidate `$NAME`)

```powershell
# 1. HumanEval (official 164 tasks, base prompt, greedy T=0)
python eval_humaneval.py --mode all `
  --load_from model_v3 `
  --checkpoint_path out/$NAME.pth `
  --prompt_style base --temperature 0.0 --batch_size 16 `
  --output eval/${NAME}_humaneval.jsonl

# 2. GSM8K (first 300 test tasks, zero-shot base CoT via eval_gsm8k.py)
#    Note: Stage 1 report's 10.33% used 4-shot base CoT; record exact prompt protocol in report.
python eval_gsm8k.py --mode all `
  --load_from model_v3 `
  --checkpoint_path out/$NAME.pth `
  --prompt_style base --temperature 0.0 --limit 300 `
  --output eval/${NAME}_gsm8k.jsonl
```

Also run the weight-health check (`0` NaN/Inf, global `max |w|`, `q_norm`/`k_norm` RMS), WikiText-2 PPL/BPB, 0-shot full MMLU (14,042), and `4K → 8K → 16K` long-context PPL progression.

### 5.2 Calibrated Go / No-Go Gate (Anchored to V3 Stage 1 Pre-Decay Baseline)

| Check | Stage 1 Pre-Decay (`39.9B`) | Post-Decay Base Target Gate | Action if Missed |
|---|---:|---|---|
| **Weight Health** | `0` NaN/Inf, `max \|w\| = 3.797` | `0` NaN/Inf, global `max \|w\| < 5.0` | Inspect late-tail checkpoints (`p85`/`p90`/`p95`); fall back to last healthy snapshot |
| **HumanEval (base, greedy)** | `25.0%` (41/164) | **>= 38–45%** *(stretch >= 48%; note V2's `48.60%` was **post-SFT+RLVR** `rlvr_r3_step00100`, not pretrain base)* | If `< 35%`, diagnose loss/contamination/tokenization before considering an extra clean `ultradata_l3` cooldown |
| **GSM8K (base CoT, 300+)** | `10.33%` *(4-shot)* | **>= 22–30%** *(report 0-shot vs 4-shot explicitly)* | Increase verified math QA weight in SFT / OPD mix |
| **MMLU (0-shot, full 14,042)** | `28.91%` *(STEM `27.72%`)* | **>= 32–36%** *(STEM `>=` overall)* | Keep EN STEM replay in SFT |
| **16K Long-Context PPL** | N/A (`4K` trained) | Flat or declining PPL from `4K → 8K → 16K` | Extend native 16K adaptation before 8K/16K Long-CoT SFT |

- [ ] Select the winning candidate (`12.0B`, `soup_w4`, or `soup_u3`), archive its SHA-256 checksums, sanitized `.json` config, and benchmark JSON/report under `docs/reports/2026-12-XX-v3-wsd-decay-16k-eval/` before launching post-training.
- [ ] *(Optional remote cleanup after local download & SHA-256 verification)*: keep `/root/autodl-tmp/stage1_final` and winning Stage 2 archive intact until local backup is verified; shut down or transition the AutoDL instance only after confirming no training process is running.

---

## 6. Audit Change Log (Corrections Applied vs. Prior Draft SOP)

| Prior Draft Issue | Root Cause Verified in Code / Server | Correction in This SOP |
|---|---|---|
| Assumed Stage 2 not started; wrong checkpoint/script paths | Stage 2 PID `207167` already live at `0.81B` tok; remote uses `/root/instinct-runtime/` + `stage1_final/pretrain_v3_wsd_stable_ckpt5_1536_resume.npz` + `venv/bin/python` (no `python3` in SSH `$PATH`) | Aligned all paths, PIDs, watcher/reporter state, and commands to the live server |
| Phase 2a constant LR (`0→2B`) → Phase 2b `sqrt` (`2→8.5B`) | `scheduled_lr` (`optim.py:294`, `train_cublas.py:633`) has no bridge offset → instant `-40.4%` LR cliff drop at `2.0B`; live 4K→16K already settled with zero spike | Removed constant-LR bridge restart; continue uninterrupted live `sqrt` schedule (`lr_min_ratio=0.005`) |
| `--accumulation_steps 12` + `--legacy_accumulation_steps 6` | `train_cublas.py:524-526` hard-fails on native `.npz` `accumulation_steps` change; `--legacy_accumulation_steps` is `.pth`-import only (`legacy_checkpoint.py:23`) | Documented metadata/code prerequisite; kept live `accumulation_steps=6` |
| Phase 2a & 2c commands omitted required flags | Missing `--fused_ops`, `--packed_attention`, `--attention_backend cudnn`, `--allocator_backend async`, `--loss_chunk_size 2048`, `--fp8_filter auto`, `--data_path`, `--config_path` → validation crash or OOM | Pinned exact verified live flag set and validation contracts |
| Phase 2c Path A metadata edits & `tensorwise --fp8 0` | `compute_options` is under `meta['progress']`; missed `meta['fp8']=False`; `tensorwise` drops `mxfp8_cache_ffn` (`+3.79 GiB` VRAM), `attention_frost_backward`, and drops `attention_plan_limit` `320→128` | Replaced with gated `v2_bf16_16k` engineering checklist; deprecated broken Path B weights-only restart |
| Saving 5+ checkpoints + soups under `/root/autodl-tmp/checkpoints/` | `checkpoints` symlinks to `/` overlay (`20 GiB` free, `8.1 GiB` needed per atomic write) → `ENOSPC` crash | Directed all extra snapshots/soups to `/root/autodl-tmp/stage2_soup/` (`/dev/md0`, `31 GiB` free) using existing zero-GPU-impact reporter |
| Assumed `grad_norm` logs, milestone saves, remote `convert_cublas_checkpoint.py` | `train_cublas.py` discards `grad_norm` & overwrites one resume; converter requires `torch`/`datasets` locally + `--input`/`--output` | Replaced with verified monitoring, local conversion, and `eval_humaneval.py`/`eval_gsm8k.py` commands |
| Claimed `48.6%` was V2 pretrain base HumanEval; "10-source mix" | `48.60%` was V2 post-SFT+RLVR (`rlvr_r3_step00100`, `2026-11-26-instinctv2-compcode-sft-rlvr.md:19`); `DECAY_SPECS_V2` has 11 components | Recalibrated base HumanEval gate against Stage 1's `25.0%` baseline and corrected component count to 11 |
