# Antigravity Cloud Computer Handoff — Instinct V3 SSP Campaign (`sft_ssp_v8_32k_fixed`)

- **Handoff Time:** 2027-01-01 `10:16 CST`
- **Branch:** `feat/jax-optimized`
- **Campaign Goal:** Fixed **`1.038B` Dense** Instinct V3 (zero architecture changes, strict `0/0/0/0` zero LCBv6 pollution) toward LCBv6 `full1055` (`60%` / `633/1,055` long-term, `≥ 250/1,055` `nothink@4K` floor; intermediate `latest175` `40%–45%` `pass@5` / `30%+` `pass@1` after RLVR).
- **Authoritative Campaign SOP:** [docs/reports/2026-12-29-ssp-stage1-to-rlvr/SOP.md](../2026-12-29-ssp-stage1-to-rlvr/SOP.md)
- **Full Campaign Log:** [docs/reports/2026-12-27-v3-lcb60/CAMPAIGN_LOG.md](../2026-12-27-v3-lcb60/CAMPAIGN_LOG.md)

---

## 1. Live Training Process on Remote RTX 5090 (DO NOT INTERRUPT WITHOUT SAVE-AND-PAUSE)

- **Remote Host:** `root@connect.westc.seetacloud.com` (port `11015`) — *ensure SSH key/connectivity to AutoDL is configured in the Cloud Computer environment.*
- **Active Job:** **`sft_ssp_v8_32k_fixed`** (`PID 315592`, launcher `/root/instinct-runtime/run_v3_sft_ssp_v8_32k.sh`)
  - **Dataset:** `dataset/instinctv3_sft_ssp_v8_32k_fixed` (`30,023 × 32,768` packed blocks = `925.80M` valid / `782.51M` supervised tok, `80.34%` brand-new unseen, `100.00%` WASI-verified `19,482/19,482`, **`PASS_ZERO_LEAKAGE`** [audit_sft_ssp_v8_32k_fixed.json](../2026-12-27-v3-lcb60/audits/audit_sft_ssp_v8_32k_fixed.json))
  - **Init:** Stage 1 final (`instinctv3_sft_ssp_v6_16k_1536.npz`, `sha256: 51ff8ad44af344d5dd52b0e84f43873caf8ed8b5e1037f56644fd2217b5e1115`)
  - **Snapshot at `10:16 CST`:**
    - `step 15,392 / 30,023` (`51.3%`), `lr = 5.44e-6`, `loss = 0.45–0.64`, `22.1K–26.5K tok/s`, `close_rate = 1.000` (`0` unclosed)
    - GPU: `100%` util, `25,836 MiB / 32 GiB`, `575 W`, `77°C`
    - Disk headroom: **`9.0 GiB` free on `/root/autodl-tmp`** (`83%`), **`26 GiB` free on `/dev/shm`** (`44%`)
    - Latest full resume: `/dev/shm/sft_ssp_v8_32k_ckpt/instinctv3_sft_ssp_v8_32k_1536_resume.npz` (`6.2G`, updated `10:07`)
  - **Saved `p0500` Milestone (READY):**
    - `/root/autodl-tmp/sft_ssp_v8_32k_milestones/instinctv3_sft_ssp_v8_32k_1536_p0500_step15012.npz` (`2.2G`, written `10:08`)
    - **SHA-256:** `5a5bf5e86a418ba390c9d24da5c1d29fae7e151ac64d68b1fc89e26aa4c0e4c9`
  - **Estimated `final` (`step 30,023`) Completion:** **`~15:26 CST` (`2027-01-01`)** (`~5h 10m` remaining from `10:16 CST`)
    - Final weights path: `/root/autodl-tmp/sft_ssp_v8_32k_out/instinctv3_sft_ssp_v8_32k_1536.npz`
    - Log path: `/root/autodl-tmp/sft_ssp_v8_32k_out/train.log`

---

## 2. Hard Safety & Operational Rules (From `AGENTS.md` & `SOP.md`)

1. **NEVER kill/interrupt training without save-and-pause:** To pause native `train_cublas.py`, touch `/dev/shm/sft_ssp_v8_32k_ckpt/.pause_request`, wait for exit code `42`, and verify matching resume + weight files before stopping.
2. **Remote Python runtime (`AGENTS.md` Badcase #3):**
   - Native `train_cublas.py` uses `/root/instinct-runtime/venv/bin/python`.
   - Triton-JIT eval / RLVR / OPD (`eval_lcbv6.py`, `train_code_rlvr.py`, `train_opd.py`) **MUST** use `/root/miniconda3/bin/python` with:
     `PYTHONPATH=/root/miniconda3/lib/python3.12/site-packages:/root/instinct-runtime/venv/lib/python3.12/site-packages:/root/autodl-tmp` and `INSTINCT_JUDGE_BACKEND=wasi`.
3. **Never touch `/dev/shm` with `nohup /dev/shm/...`** (`/dev/shm` is `noexec`); invoke via `bash ...` or keep launchers in `/root/instinct-runtime/`.
4. **Never compare cross-batch or cross-device scores, and never reject a checkpoint on a single `T=0.6, n=1` draw.** Keep `remote5090_` prefixes unique per `(checkpoint, ctx, batch, mode, seed)`.
5. **Keep local RTX 5070 Ti off-limits** — all evaluations run on the remote RTX 5090 (`SOP.md` §3.3).

---

## 3. Matched Remote RTX 5090 Reference Baselines (`latest175`, `seed=42`, `--no_pipeline_wasi`)

| Checkpoint | `nothink@4K` (`b64`) | Greedy `16K` (`b48`) | Sampled `16K` (`b48, n=5`) | Greedy `32K` (`b32`) | Sampled `32K` (`b32, n=5`) |
|---|---:|---:|---|---:|---|
| **`Stage 1 final`** (`v6_16k`) | — *(local: 36)* | — *(local: 35)* | **`56/175`** · `194/875 (22.17%)` · `nc=585` | — *(local ext: 29)* | **`54/175`** *(ext)* · `191/875 (21.83%)` · `nc=438` |
| **`Stage 2 final`** (`v6_32k`) | — *(local: 37)* | — *(local: 31)* | `47/175` · `171/875 (19.54%)` · `nc=618` | — *(local: 25)* | `50/175` · `185/875 (21.14%)` · `nc=530` |
| **`P0 s08`** (`v6` `mgpo` 8s) | `35` | `36` | `50/175` · `178/875 (20.34%)` · `nc=634` | `28` | *(skipped)* |
| **`P1 s08`** (`v6` `frontier` 8s) | `34` | `36` | `51/175` · `181/875 (20.69%)` · `nc=625` | `34` | **`55/175`** · **`203/875 (23.20%)`** · `H=2` · `9 >16K` M/H |

---

## 4. Next Steps Once `sft_ssp_v8_32k_fixed` Finishes (`~15:26 CST`)

1. **Verify completion & integrity:** Confirm `PID 315592` exited cleanly (`step 30,023/30,023`, `0` NaN/Inf) and record SHA-256 of both `instinctv3_sft_ssp_v8_32k_1536.npz` (`final`) and `p0500_step15012.npz`.
2. **Convert on CPU on remote 5090** (check `df -h /root/autodl-tmp` first; `final` NPZ will bring free space from `9.0 GiB` to `~6.8 GiB`, enough for one `2.1 GiB` `.pth` conversion at a time, or convert into `/dev/shm` if evaluating immediately):
   ```bash
   cd /root/autodl-tmp
   /root/miniconda3/bin/python scripts/convert_cublas_checkpoint.py \
     --input /root/autodl-tmp/sft_ssp_v8_32k_out/instinctv3_sft_ssp_v8_32k_1536.npz \
     --output /dev/shm/instinctv3_sft_ssp_v8_32k_final.pth
   ```
   Verify sidecar JSON has `"max_position_embeddings": 32768`.
3. **Run SOP §3.3 matched remote RTX 5090 evaluations (`final` first, then `p0500` if needed):**
   - **Row 1 (Greedy `4K` + `16K`, ~10 min):** `--modes nothink,think16k --batch_nothink 64 --batch_think16k 48 --temperature 0 --num_samples 1 --seed 42 --wasi_workers 12 --no_pipeline_wasi --out_prefix /root/autodl-tmp/eval/livecodebench/remote5090_sft_ssp_v8_32k_final_b64_48_greedy_s42`
   - **Row 2 (Sampled `16K pass@5`, ~35 min):** `--modes think16k --batch_think16k 48 --temperature 0.6 --top_p 0.95 --num_samples 5 --k 1,5 --seed 42 --wasi_workers 12 --no_pipeline_wasi --out_prefix /root/autodl-tmp/eval/livecodebench/remote5090_sft_ssp_v8_32k_final_b48_pass5_s42`
   - **Row 3 & Row 4 (Native `32K b32` greedy + `pass@5`):** Only if Rows 1–2 hold `nothink@4K ≥ 33` and show reduced `no_code` + strong `16K` coverage (`SOP.md` §3.3).
4. **Decision Gate (`SOP.md` §3.3 & §4B):**
   - If `sft_ssp_v8_32k_fixed` (`final` or `p0500`) beats `Stage 2 v6` (`47/50`) and passes §3.3 against `Stage 1 final` (`56/54`) with lower `no_code` and verified `>16K` M/H wins (confirm borderline leads with `seed=43`), launch **`frontier` `32K` RLVR (`SOP §4B`)** from the winning `v8` checkpoint (since `frontier` `P1` already proved `+37%` update-groups/GPU-h and `+2.06 pp` `32K pass@1` in 8 steps even on top of `v6`).
   - Hold promotion / publishing until `SOP §5.3` (`full1055` + `eval_base_suite.py`) completes and the user authorizes.
