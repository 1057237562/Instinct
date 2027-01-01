# Stage 1 SSP SFT operating procedure

**Keep the 5090 training. Finish the 20% evaluation on the 5070 Ti. Collect the 40% snapshot. Hold Stage 2 and RLVR until the evidence is in.**

Runbook for Instinct V3 Dense, m30 → SSP 16K, one epoch. Snapshot taken 29 December 2026 at 00:54 China Standard Time (UTC+8). The trainer had reached 67,552 / 190,975 microsteps (35.4%). The last verified periodic resume contained step 65,000. The next milestone is expected near **step 76,392, about 02:20 CST**. Follow the file and log, as the clock estimate can drift.

## 1. Do now

**Next decision time:** after both p0200 and p0400 have complete greedy and sampled reports. Until then, keep training normally unless a technical fault requires a verified pause. At 00:56 CST the local five-sample run had written 31 of 875 responses. That count measures progress only.

- [ ] Leave Stage 1 data, learning rate, optimizer, and context unchanged. Keep the Stage 2 packing job separate. Its completion does not authorize training.
- [ ] Let the existing `p0200` five-sample evaluation finish. Run one evaluator at a time on the local GPU. Keep the training GPU dedicated to training.
- [ ] Check the remote log, space and milestone directory. Recheck in 10–15 minutes. Compare actual step numbers. Training `close_rate` describes the target labels. Only generated answers show whether the model finishes.
- [ ] Preserve the step-38,200 NPZ, PTH, config, raw responses and scores. Do not overwrite a run directory. If GPU utilization stays high while the output file is stationary, check the evaluator console and host memory before intervening. Avoid launching a duplicate.

Run Windows commands from `D:\AI\Instinct` in PowerShell. Each SSH call below sends a single simple read-only command. Use the configured SSH key and verified host key.

```powershell
$hostName = 'root@connect.westc.seetacloud.com'
$sshArgs = @('-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-p','11015',$hostName)
ssh @sshArgs tail -n 6 /root/autodl-tmp/sft_ssp_v6_16k_out/train.log
if ($LASTEXITCODE) { throw 'Remote log check failed' }
ssh @sshArgs ls -lh /root/autodl-tmp/sft_ssp_v6_16k_milestones/
if ($LASTEXITCODE) { throw 'Milestone check failed' }
ssh @sshArgs df -h /root/autodl-tmp /dev/shm
if ($LASTEXITCODE) { throw 'Storage check failed' }
$run20 = 'eval/livecodebench/sft_ssp_v6_16k_p0200_pass5_think_ctx16384_latest175'
Get-ChildItem -LiteralPath $run20 | Select-Object Name,Length,LastWriteTime
```

**If 40% arrives first**, transfer and verify it now. Queue its GPU runs behind the existing evaluation. If evaluation falls behind by a full milestone, use the save-and-pause procedure in §5 to bound unreviewed compute.

## 2. Confirm that a score is complete

Use the [20% audit](REPORT.md) and [paired task IDs](paired.json) as the reference. At the time of writing, only the two greedy scores below were final.

| Latest175 metric | 20% SSP | s19 reference | 40% SSP |
|---|---:|---:|---|
| Greedy direct 4K | 33 | 33 | Record |
| Greedy think 16K | 29 | 43 | Record |
| Think Easy / Medium / Hard | 26 / 3 / 0 | 34 / 8 / 1 | Record |
| Think no-code | 134 | 108 | Record |
| Think sampled pass@1 | Pending | 23.43% | Record |
| Think pass@5 | Pending | 58 | Record |
| Think pass@5 LeetCode / AtCoder | Pending | 22 / 36 | Record |

For each mode, require a complete `latest.metrics.json`, `latest.results.jsonl`, and `latest.run_signature.json`. Check the checkpoint and config hashes against the evaluated files. Confirm the same test6 SHA-256 as the [20% greedy run](../../../eval/livecodebench/sft_ssp_v6_16k_p0200_greedy_think_ctx16384_latest175/latest.metrics.json). Use a fresh output prefix for any changes to config, hardware, batches or decoding.

For five samples, require 175 distinct tasks and 875 distinct task/sample pairs, with indices 0–4 for every task. The evaluator reports **sampled pass@1 = passing samples / 875** and **pass@5 = tasks with a pass / 175**. A partial response count, running process or single sampled answer cannot establish either score. Use this read-only check with `$run20` or the analogous 40% path.

```powershell
function Read-SspPassFive([string]$RunDir) {
    $m = Get-Content -Raw -LiteralPath "$RunDir/latest.metrics.json" -ErrorAction Stop | ConvertFrom-Json
    $sig = Get-Content -Raw -LiteralPath "$RunDir/latest.run_signature.json" -ErrorAction Stop | ConvertFrom-Json
    $samples = @(Get-Content -LiteralPath "$RunDir/latest.sample_results.jsonl" -ErrorAction Stop | ForEach-Object { $_ | ConvertFrom-Json })
    $groups = @($samples | Group-Object question_id)
    $bad = @($groups | Where-Object { (($_.Group.sample | Sort-Object) -join ',') -ne '0,1,2,3,4' })
    $won = @($samples | Where-Object passed)
    $solved = @($won.question_id | Sort-Object -Unique)
    if ($groups.Count -ne 175 -or $samples.Count -ne 875 -or $bad.Count -or
        $m.metrics.tasks -ne 175 -or $m.metrics.samples -ne 875 -or
        $m.metrics.passed_samples -ne $won.Count -or $m.metrics.tasks_passed -ne $solved.Count -or
        $m.generation.temperature -ne 0.6 -or $m.generation.seed -ne 42 -or
        $m.generation.samples_per_task -ne 5 -or $m.generation.batch_size -ne 48 -or
        $m.generation.context_tokens -ne 16384 -or !$m.generation.open_thinking -or
        $m.generation.top_p -ne 0.95 -or $m.split -ne 'latest175' -or
        $m.dataset_sha256.'test6.jsonl' -ne 'bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5' -or
        $sig.weights_sig -ne $m.checkpoint_sha256 -or
        (Get-FileHash -LiteralPath $m.checkpoint -Algorithm SHA256 -ErrorAction Stop).Hash -ne $m.checkpoint_sha256 -or
        (Get-FileHash -LiteralPath $m.model_config -Algorithm SHA256 -ErrorAction Stop).Hash -ne $m.model_config_sha256) {
        throw 'Incomplete or mismatched run. Hold the decision.'
    }
    [pscustomobject]@{ Pass1 = '{0:P2}' -f ($won.Count / 875); Pass5 = '{0:P2}' -f ($solved.Count / 175); Solved = $solved.Count; Checkpoint = $m.checkpoint }
}
Read-SspPassFive $run20
```

## 3. At 40%, collect and evaluate once

Confirm the actual filename in §1. The native trainer writes asynchronously. A queued message alone does not prove completion. Wait for the final NPZ, then use a checksum-verified transfer. The commands assume the expected step. Substitute the actual step if the log differs. If an existing copy or job already covers this milestone, verify and reuse it.

```powershell
$stem = 'instinctv3_sft_ssp_v6_16k_1536_p0400_step76392'
$remoteFile = "/root/autodl-tmp/sft_ssp_v6_16k_milestones/$stem.npz"
$localStem = "out/sft_ssp_v6_16k_milestones/$stem"
$remoteHash = ssh @sshArgs sha256sum $remoteFile
if ($LASTEXITCODE) { throw 'Snapshot unavailable' }
if (!(Test-Path "$localStem.npz")) {
    if (Test-Path "$localStem.partial") { throw 'Inspect the existing partial transfer first' }
    scp -o BatchMode=yes -o StrictHostKeyChecking=yes -P 11015 "${hostName}:$remoteFile" "$localStem.partial"
    if ($LASTEXITCODE) { throw 'Transfer failed' }
    if ((Get-FileHash "$localStem.partial").Hash -ne ($remoteHash -split ' ')[0]) { throw 'Transfer hash mismatch' }
    Move-Item -LiteralPath "$localStem.partial" -Destination "$localStem.npz"
}
if ((Get-FileHash "$localStem.npz").Hash -ne ($remoteHash -split ' ')[0]) { throw 'Local NPZ mismatch' }
if ((Test-Path "$localStem.pth") -or (Test-Path "$localStem.json")) { throw 'Check existing conversion before reusing it' }
python scripts/convert_cublas_checkpoint.py --input "$localStem.npz" --output "$localStem.pth"
if ($LASTEXITCODE) { throw 'Conversion failed' }
```

Only after the local GPU is idle, run these sequentially. Reuse the same 5070 Ti, BF16, MXFP8 KV, model_v3 tokenizer, 6-second WASI limit, and batch geometry as p0200. If a run fails, preserve its outputs and investigate before retrying.

```powershell
$prefix = 'eval/livecodebench/sft_ssp_v6_16k_p0400'
if (Get-ChildItem -Path "${prefix}_*" -ErrorAction SilentlyContinue) { throw 'Review existing evaluation outputs first' }
$common = @('--weights', "$localStem.pth", '--config_path', "$localStem.json",
            '--tokenizer', 'model_v3', '--split', 'latest175', '--seed', '42',
            '--batch_nothink', '64', '--batch_think16k', '48', '--wasi_workers', '10')
python -u scripts/eval_lcbv6.py @common --modes nothink,think16k --temperature 0 --num_samples 1 --out_prefix "${prefix}_greedy"
if ($LASTEXITCODE) { throw 'Greedy evaluation failed' }
python -u scripts/eval_lcbv6.py @common --modes think16k --temperature 0.6 --top_p 0.95 --num_samples 5 --k 1,5 --out_prefix "${prefix}_pass5"
if ($LASTEXITCODE) { throw 'Five-sample evaluation failed' }
Read-SspPassFive "${prefix}_pass5_think_ctx16384_latest175"
```

## 4. Decide after both probes finish

These are proposed engineering rules for this campaign. Record the choice before looking at p0400. Pair by question ID and count new solves, lost solves and losses to no-code. The early comparison is p0400 versus p0200. Use s19 as a release reference because it already received RLVR.

| Observation | Action |
|---|---|
| Think greedy improves above 29, no-code falls below 134, Medium + Hard rises above 3, pass@5 holds or improves, and direct stays at least 33 | Continue to 60% and repeat the same checks. |
| Pass@5 grows but greedy stalls, or fewer loops mostly become wrong code | Preserve both snapshots. Test one small corrective branch on independent tasks with verified concise reasoning, direct-code replay and failure corrections. Keep its output paths separate. |
| Think greedy stays at or below 29, pass@5 is flat or worse and Medium + Hard stays at or below 3 | After validating the reports, save and pause before spending the remaining epoch. Diagnose the training mix before committing more compute. |
| Results conflict, a tiny change drives the decision, or files are incomplete | Hold promotion. Inspect paired losses and compare on fresh tasks. Do not retire a checkpoint on one sampled draw. |

**Stage 2 release gate.** Reassess the best retained checkpoint against the proposed thresholds of 48/175 greedy thinking, 35/175 direct and 68/175 pass@5, with at least 26/63 LeetCode and 42/112 AtCoder pass@5. Require clean independent validation and a completed packing and contamination audit for the exact 32K shards. Exclude the retired 200-task v4 split. The 78 screened public-example candidates are an easy-heavy diagnostic set with no Codeforces coverage. They cannot establish balanced generalization. Avoid reusing the exploratory fallback's 35/175 as a benchmark.

For final promotion run the full 1,055, retain the no-thinking floor of 250, and compare greedy 16K against s19's 293. Its 322 was a single sampled draw. Keep 32K and YaRN results separate. The longer-term greedy target remains 633.

## 5. Protect progress if a pause is needed

**Only when the decision is to pause**, run the following inside the AutoDL Linux shell for this job. Verify the live command still names this checkpoint directory first. The marker is consumed at an optimizer boundary.

```bash
cd /root/autodl-tmp
touch /dev/shm/sft_ssp_v6_16k_ckpt/.pause_request
tail -f sft_ssp_v6_16k_out/train.log
```

1. Wait for `Native training paused: verified full state at step N.` and confirm the trainer exited with pause status 42 where recorded. A periodic snapshot or an old marker is insufficient. If saving fails, keep the process alive, resolve the storage problem and verify the new save.
2. Confirm matching step N in the metadata of both files below, with optimizer state, RNG, sampler order and cursor in the resume file. The native job uses BF16/Muon. A milestone NPZ alone cannot resume it.
   - `/root/autodl-tmp/sft_ssp_v6_16k_out/instinctv3_sft_ssp_v6_16k_1536.npz`
   - `/dev/shm/sft_ssp_v6_16k_ckpt/instinctv3_sft_ssp_v6_16k_1536_resume.npz`
3. Before any shutdown or mode change, copy the matching pair to persistent storage under a new step-specific name, verify SHA-256 at both ends, and retain the packed shards. Shared memory is volatile. At inspection the resume alone was about 8.1 GiB. Allow space for a temporary replacement.
4. To resume, restore the verified resume file to the expected location and use a separate copy of `/root/instinct-runtime/run_v3_sft_ssp_v6_16k.sh` with `--from_resume 1`. The existing launcher starts fresh. Keep the data fingerprint, seed, batch 1, accumulation 8, tokenizer, precision and native interpreter unchanged. Verify the restored cursor before leaving the job unattended.

[Trainer save and pause implementation](../../../trainer/train_cublas.py#L973) · [Earlier dataset audit](../2026-12-28-ssp-plan-audit/REPORT.md)
