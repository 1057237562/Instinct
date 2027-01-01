# Instinct V3 Clean Medium/Hard Stage 2 (`sft_ssp_v9`) Build & Verification Runbook

**Date:** 2027-01-01  
**Branch:** `feat/jax-optimized`  
**Audit basis:** [`docs/reports/2027-01-01-ssp-stage2-v8-audit/REPORT.md`](../2027-01-01-ssp-stage2-v8-audit/REPORT.md)  
**Components:**
- Rust builder: [`scripts/data_builder/compcode_builder/examples/sft_ssp_v9.rs`](../../../scripts/data_builder/compcode_builder/examples/sft_ssp_v9.rs) (`sft_ssp_v8.rs` preserved untouched)
- Oracle helper update: [`scripts/data_builder/compcode_builder/examples/audit_stage2_ssp.rs`](../../../scripts/data_builder/compcode_builder/examples/audit_stage2_ssp.rs) (`rlvr_exact_match` + cross-platform module path)
- Isolated WASI verifier & prompt-example screener: [`scripts/data_builder/verify_ssp_v9_wasi.py`](../../../scripts/data_builder/verify_ssp_v9_wasi.py)
- Unit test suite: [`tests/test_verify_ssp_v9_wasi.py`](../../../tests/test_verify_ssp_v9_wasi.py)

---

## 1. v8 Audit Defect → v9 Fix Map

| v8 Audit Finding | Observed v8 Failure | v9 Fix |
|---|---|---|
| **#1. Unverified `rstar:synth:*` leakage into `>8.5K`** | `9,824` rows (`118.00M` tok, `35.4%` of `>8.5K`, `0%` WASI) passed only **25/95 (`26.3%`)** in isolated WASI (`5/33` in `extreme_30k`, `20/62` in `hard_14k`) vs **136/145 (`93.8%`)** for all other long sources. | Quarantined by default (`--include-rstar-synth=false`). Even if opted in, demoted to Tier 3 and hard-banned from `>8.5K` unless locally WASI-verified. Hard post-selection invariant asserts `rstar_synth_tokens == 0` when quarantined. |
| **#2. Thin M/H coverage (`15.55%` rated M/H; `1.98%` truly new M/H)** | `83.19%` (`774.75M`) unrated; `med_4k` only `0.6%` rated M/H, `deep_8k` only `3.9%`; selection sorted by payload-only `seen_tier` ahead of `diff_rank`. | Dual exact oracle join (stripped + raw prompt) + direct `codeforces_cots` `rating`/`cf_rating` + `onpolicy`/`rlvr_v4` difficulty fallback. Two-phase **M/H-first + `fn`-first** lane selector (`sort_key_v9` + `select_pool_mh_fn`), plus `--strict-mh-long` (default `true`: `>8.5K` requires rated M/H or local WASI; `>14.5K` requires rated M/H + Tier 0/1 or OCR-2), optional `--strict-mh-deep` and `--strict-mh-only`. |
| **#3. Collapsed `fn`-call share in long traces** | `9.85%` `fn` in `>8.5K` (`5.5%` in `extreme_30k`). | Per-lane `target_fn_share` floors prioritized inside Phase 1 & Phase 2 selection (`0.20` in `extreme_30k`, `0.25` in `hard_14k`, `0.35` in `deep_8k`, `0.45` in `med_4k`). |
| **#4. Restart-density violations (`22,294` rows `>2.5/1K`, `23.1%` `>=10` restarts)** | Absolute caps `8/12/18/24/30` allowed up to `4.0/1K` density despite the report claiming `<2.5/1K`. | Dual gate (`restarts_ok`): enforces BOTH tighter absolute caps (`6/8/12/16/20`, or `4/6/8/10` with `--strict-restarts`) AND density `<= --max-restarts-per-1k` (default `2.5/1K`), plus `--min-u5-tail` (default `0.80`). Asserts `over_restart_rate_rows == 0` and `low_u5_tail_rows == 0`. |
| **#5. Conflated novelty (`80.34%` unseen payload vs `48.29%` new problem)** | Payload-only SHA-256 novelty hid `242M` tokens of new solutions on already-seen Stage 1 problems. | Explicit 3-way novelty classification (`new_problem`, `new_solution_same_problem`, `exact_s1_replay`) with separate metrics and global `--max-replay-share` (default `0.20`). |
| **#6. Misleading `q01` tiers & thin WASI receipts (`3.92%`)** | `rstar:synth:*` was Tier 2; `ud_think:OCR-2` (`92.8%` WASI pass) was Tier 3; `verify_ssp_v7.py` didn't rewrite post-prune reports. | Evidence-calibrated quality tiers (`Tier 0`: WASI/onpolicy; `Tier 1`: `rstar:seed_passed`, `synthetic2:prime_rl_code`, `ocr2_pass1:*`; `Tier 2`: `ud_think:OCR-2`, `r1_0528:TACO`, `am_thinking:code`, `cf_py/cf_ed`, clean `ud_nothink`, rated M/H `r1_0528:OCR <=14.5K`). `verify_ssp_v9_wasi.py` verifies 100% of `rlvr_test_id` matches in isolated WASI + optionally screens unmatched `stdio` prompt examples with failure quarantine. |
| **#7. Stale pre-prune `build.report.json`** | Pre-prune report remained on disk after WASI pruning. | `sft_ssp_v9` tags `"report_phase": "pre_wasi_prune"`; `verify_ssp_v9_wasi.py` writes a fresh `--out-dir` with 1-to-1 SHA-256 parity and one authoritative `"report_phase": "post_wasi_prune"` `build.report.json`. |
| **#8. Build 3 Wait/mid-trace/prompt-hygiene hardening** | Pre-cap Build 1 exposed `rstar:seed_passed` `Wait,` (`p50=25`, `max=44`); Build 2 audits caught `189` sliding-512w `u5<0.80`, `104` collapsed-digit `<0.70`, `38` `>150x` bloat, `26` `dup_para_ge3`, `2` dup blocks, `88–90` `<image>`, `7` Q#, `5` Cyrillic CoT; Build 3 audits caught `31` `[Image]`, `23` statement-less / `6` April Fools, `4` full-Russian prompts, `1` blank-line `dup_para_ge3`. | Uniform Wait caps (`--max-wait-comma-per-1k 1.5`, `--max-wait-comma-abs 12`, `--max-wait-any-per-1k 2.5`, `--max-wait-any-abs 18`, `max_hesit=250`), sliding-512w step-128 `mid_digit_u5_loop` (`>=0.80`) & collapsed-digit `\d+ -> #` (`>=0.70`), `restart_cluster_loop` (`5` in `2,500` chars), `rc/code <= 120x`, `extreme_medium_bloat`, blank-line `dup_para_ge3`, dup fenced blocks `>=90` chars, zero Q# / `<image>` / `[Image]` / statement-less / April Fools / lookup hacks / Cyrillic CoT / full-Russian prompts (`>=20` Cyrillic chars). |

---

## 2. Workstation Execution Commands (`D:\AI\Instinct`, Windows PowerShell)

All commands assume the repo root `D:\AI\Instinct` and preserve `dataset/instinctv3_sft_ssp_v6_32k_clean` and `dataset/instinctv3_sft_ssp_v8_32k_fixed` untouched.

### Step 1: Compile release Rust binary & verify unit tests

```powershell
Set-Location D:\AI\Instinct\scripts\data_builder\compcode_builder
cargo test --example sft_ssp_v9
cargo build --release --example sft_ssp_v9 --example audit_ssp_transfer
Set-Location D:\AI\Instinct
```

### Step 2: Dry-run supply audit (fast read-only supply check before writing shards)

Inspect the exact clean rated M/H + `fn` + WASI supply on `D:` before committing to `--target-scale`:

```powershell
.\scripts\data_builder\compcode_builder\target\release\examples\sft_ssp_v9.exe `
  --stage 32k `
  --root D:\AI\Instinct `
  --target-scale 1.0 `
  --strict-mh-long `
  --max-wait-comma-per-1k 1.5 `
  --max-wait-comma-abs 12 `
  --max-wait-any-per-1k 2.5 `
  --max-wait-any-abs 18 `
  --dry-run
```

> **Decision check from `--dry-run` output:**
> - If `rated_mh_token_share` on the `med_4k`/`deep_8k` lanes is still diluted by unrated fallback at `--target-scale 1.0` (`~649M`), either run the **controlled `~260M` M/H-dense pilot** (`--target-scale 0.40 --strict-mh-deep`) first, or pass `--strict-mh-only` to build a **100% externally rated M/H + WASI coding corpus** sized strictly to actual verified M/H supply.
> - *Clap flag note:* `--strict-mh-long`, `--strict-mh-deep`, and `--strict-mh-only` are valueless `SetTrue` flags — do **not** pass a trailing `true`/`false`.

### Step 3: Build pre-prune v9 corpus

#### Option A (Recommended first): Controlled `~260M` M/H-dense pilot (`--target-scale 0.40`, strict M/H from `4.5K` up)

Matches the matched-token pilot recommendation in `SOP.md §3.3` and `v8-audit/REPORT.md` so you can measure real `LCBv6` Medium/Hard pass@1/pass@5 lift before spending a full `~900M` epoch:

```powershell
.\scripts\data_builder\compcode_builder\target\release\examples\sft_ssp_v9.exe `
  --stage 32k `
  --root D:\AI\Instinct `
  --out-dir D:\AI\Instinct\dataset\instinctv3_sft_ssp_v9_32k_mh_pilot_pre `
  --target-scale 0.40 `
  --strict-mh-long `
  --strict-mh-deep `
  --max-restarts-per-1k 2.5 `
  --min-u5-tail 0.80 `
  --max-wait-comma-per-1k 1.5 `
  --max-wait-comma-abs 12 `
  --max-wait-any-per-1k 2.5 `
  --max-wait-any-abs 18 `
  --threads 24
```

#### Option B: Full clean Medium/Hard Stage 2 (`~649M` target, or add `--strict-mh-only` for pure rated M/H)

```powershell
.\scripts\data_builder\compcode_builder\target\release\examples\sft_ssp_v9.exe `
  --stage 32k `
  --root D:\AI\Instinct `
  --out-dir D:\AI\Instinct\dataset\instinctv3_sft_ssp_v9_32k_mh_pre `
  --target-scale 1.0 `
  --strict-mh-long `
  --strict-mh-deep `
  --max-restarts-per-1k 2.5 `
  --min-u5-tail 0.80 `
  --max-wait-comma-per-1k 1.5 `
  --max-wait-comma-abs 12 `
  --max-wait-any-per-1k 2.5 `
  --max-wait-any-abs 18 `
  --threads 24
```

*(Note: Built-in audit remediation gates run unconditionally during scanning: `max_hesit=250`, sliding-512w step-128 `mid_digit_u5_loop >= 0.80`, collapsed-digit `\d+ -> #` `>= 0.70`, `restart_cluster_loop` `5` in `2,500` chars, `rc/code <= 120x`, `extreme_medium_bloat`, blank-line `dup_para_ge3`, duplicate fenced blocks `>=90` chars, zero Q# / `<image>` / `[Image]` / statement-less / April Fools / lookup hacks / Cyrillic CoT / full-Russian prompts. Once Step 4 produces `verdicts.jsonl`, optionally pass `--wasi-verdicts ...,D:\AI\Instinct\dataset\instinctv3_sft_ssp_v9_32k_mh_pilot\verdicts.jsonl` on any rebuild so previously verified traces immediately promote to Tier 0 and failed traces are excluded pre-selection.)*

### Step 4: Isolated WASI full-suite verification + prompt-example consistency screen

Runs 100% of `rlvr_test_id`-matched rows in isolated WASI (reusing cached v7 verdicts), drops every failing suite row, screens unmatched long-lane (`>=8.5K`) `stdio` prompt examples in isolated WASI, writes `quarantined_example_failures.jsonl` for review, and outputs the single canonical post-prune `build.report.json`:

```powershell
$env:INSTINCT_JUDGE_BACKEND = "wasi"
python scripts\data_builder\verify_ssp_v9_wasi.py `
  --in-dir D:\AI\Instinct\dataset\instinctv3_sft_ssp_v9_32k_mh_pilot_pre `
  --out-dir D:\AI\Instinct\dataset\instinctv3_sft_ssp_v9_32k_mh_pilot `
  --tests D:\AI\Instinct\dataset\instinctv3_rlvr_v4\code_train_preverified.jsonl `
  --verdict-cache "D:\AI\Instinct\tmp\ssp_v7_0101\orig4\verdicts.jsonl,D:\AI\Instinct\tmp\ssp_v7_0101\fresh4\verdicts.jsonl" `
  --workers 16 `
  --timeout 3 `
  --screen-examples `
  --example-min-tokens 8500
```

> **Inspect `quarantined_example_failures.jsonl` before deciding whether to add `--prune-example-fails`:**
> - If quarantined rows show broken solutions (wrong logic / TLE / runtime error), re-run Step 4 with `--prune-example-fails` (Pass 1 verdicts are cached via `--verdict-cache D:\AI\Instinct\dataset\instinctv3_sft_ssp_v9_32k_mh_pilot\verdicts.jsonl` so it finishes rapidly).
> - Rows that passed Pass 1 full-suite WASI are **never** pruned by Pass 2.

### Step 5: Independent transfer & quality audit

```powershell
.\scripts\data_builder\compcode_builder\target\release\examples\audit_ssp_transfer.exe `
  --prior D:\AI\Instinct\dataset\instinctv3_sft_ssp_v6_16k `
  --source D:\AI\Instinct\dataset\instinctv3_sft_ssp_v9_32k_mh_pilot `
  --out D:\AI\Instinct\docs\reports\2027-01-01-ssp-stage2-v9-medhard\transfer_audit.json `
  --threads 20
```

Verify post-prune `build.report.json` acceptance gates before packing:
- `report_phase == "post_wasi_prune"`
- `rstar_synth_tokens == 0`
- `over_restart_rate_rows == 0` and `low_u5_tail_rows == 0`
- `exact_s1_replay_share <= 0.20`
- `rated_mh_token_share` dramatically higher than v8's `15.55%` (target `>= 60%` overall, `>= 90%` in `>8.5K`)
- `fn_token_share` in `>8.5K` materially higher than v8's `9.85%`

### Step 6: Pack fixed-`32K` Arrow IPC shards & certify `0/0/0/0` LCBv6 zero leakage

```powershell
python scripts\data_builder\pack_v3_sft_16k.py `
  --input-jsonl D:\AI\Instinct\dataset\instinctv3_sft_ssp_v9_32k_mh_pilot\train_jsonl `
  --parquet-dir D:\AI\Instinct\dataset\instinctv3_sft_ssp_v9_32k_mh_pilot_parquet `
  --out-dir D:\AI\Instinct\dataset\instinctv3_sft_ssp_v9_32k_mh_pilot_packed `
  --tokenizer D:\AI\Instinct\model_v3 `
  --max-length 32768 `
  --num-export-shards 16 `
  --compiler-threads 16 `
  --num-proc 8

python scripts\data_builder\certify_sft_lcbv6.py `
  --sft-dir D:\AI\Instinct\dataset\instinctv3_sft_ssp_v9_32k_mh_pilot `
  --packed-dir D:\AI\Instinct\dataset\instinctv3_sft_ssp_v9_32k_mh_pilot_packed `
  --tokenizer D:\AI\Instinct\model_v3 `
  --out-json D:\AI\Instinct\docs\reports\2026-12-27-v3-lcb60\audits\audit_sft_ssp_v9_32k_mh_pilot.json `
  --workers 16
```

Require `discarded_long_sample_count == 0`, `supervised_empty_thinking_blocks == 0`, and **`PASS_ZERO_LEAKAGE` (`0 / 0 / 0 / 0`)** before uploading or launching training.

### Step 7: Safe Remote RTX 5090 Deployment & Restart (from `D:\AI\Instinct`)

> **Policy & Safety:** Never run Step 7 with the partial VM Build 3 slice (`18.38M` tok, `pre_wasi_prune`, unpacked). Only deploy after Steps 1–6 produce a `post_wasi_prune`, fixed-`32,768` Arrow IPC, `PASS_ZERO_LEAKAGE`-certified directory on `D:\AI\Instinct`. Follow the **PowerShell 5.1 SSH rule** (`AGENTS.md` badcase #1): never pass embedded quotes, pipes, or destructive words directly in raw PowerShell `ssh.exe` args — encode multi-step remote scripts as base64 via Python `subprocess.run`.

1. **Check / cleanly finish or pause the live `v8` Stage 2 run (NEVER `kill` / `pkill`):**
   - **Recommended** (per `v8-audit/REPORT.md`): let `v8` finish and preserve both `p0500` and `final`.
   - **If stopping early:** request save-and-pause and wait until the trainer flushes optimizer state, saves `v8` weights + resume checkpoint, and exits cleanly before starting `v9`:
     ```powershell
     python -c "import base64, subprocess; s='set -e\ntouch /dev/shm/sft_ssp_v8_32k_ckpt/.pause_request\nls -la /dev/shm/sft_ssp_v8_32k_ckpt/.pause_request\n'; b=base64.b64encode(s.encode()).decode(); r=subprocess.run(['ssh','-p','11015','root@connect.westc.seetacloud.com',f'printf %s {b} | base64 -d | bash'],check=True,text=True,capture_output=True); print(r.stdout)"
     ```
     Confirm via remote `ps -ef` (filtered locally with `Select-String`) and `/root/instinct-runtime/logs/sft_ssp_v8_32k.log` that the save succeeded and the process exited cleanly.
2. **Upload packed `32K` `v9` shards (SHA-256 verified, `manifest.json` last):**
   *(Pass `--skip-remote-load-check` because the uploader's built-in check loads `PackedSFT(..., 16384)`, then verify at `32768`.)*
   ```powershell
   python scripts/upload_sft_packed_remote.py `
     --local-dir D:\AI\Instinct\dataset\instinctv3_sft_ssp_v9_32k_mh_pilot_packed `
     --remote-dir /root/autodl-tmp/dataset/instinctv3_sft_ssp_v9_32k_mh_pilot_packed `
     --skip-remote-load-check `
     --workers 4
   ```
   Then run a base64-wrapped remote `PackedSFT('/root/autodl-tmp/dataset/instinctv3_sft_ssp_v9_32k_mh_pilot_packed', tok, 32768)` check to confirm exact block/valid/supervised token counts and fingerprint match `packing.report.json`.
3. **Launch `v9` fresh from Stage 1 final (keep all `v8` checkpoints untouched):**
   - Initialize `--from_weight` from Stage 1 final (`instinctv3_sft_ssp_v6_16k_1536.npz`, verify SHA-256 `51ff8ad44af344d5dd52b0e84f43873caf8ed8b5e1037f56644fd2217b5e1115`).
   - Use fresh output paths (`--save_dir /root/autodl-tmp/sft_ssp_v9_32k_out`, `--checkpoint_dir /dev/shm/sft_ssp_v9_32k_ckpt`, `--milestone_dir /root/autodl-tmp/sft_ssp_v9_32k_milestones`, `--save_weight instinctv3_sft_ssp_v9_32k`) and exact Stage 2 `train_cublas.py` hyperparameters/seed. Use `scripts/install_v3_sft_medhard_32k_p0200_remote.py` as the base64-SSH launch template.

---

## 3. Matched-Token Pilot Evaluation Protocol

Per `docs/reports/2026-12-29-ssp-stage1-to-rlvr/SOP.md` §3.3 and `docs/reports/2027-01-01-ssp-stage2-v8-audit/REPORT.md`:

1. Initialize from the exact same Stage 1 final checkpoint (`instinctv3_sft_ssp_v6_16k_1536.npz`) and identical `train_cublas.py` hyperparameters/seed.
2. Compare the `~260M`-token `v9` M/H-dense pilot directly against the `v8` `50%` / matched-token checkpoint on `LCBv6` (`175` problems, `32K` `pass@1` & `pass@5`) stratified by **Easy / Medium / Hard** and **`stdio` vs `fn`**, plus context-cap rate and `<0.70` tail-loop rate.
3. Only promote to a full-scale Stage 2 run or RLVR handoff if `v9` beats `v8` on Medium + Hard `pass@1`/`pass@5` while keeping Easy and retention anchors intact.
