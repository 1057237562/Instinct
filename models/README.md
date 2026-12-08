# External Pretrained Models (`models/`)

This directory holds **third-party pretrained models** downloaded for post-training (OPD/KD teachers and external reward models). It is **separate** from:

- `model/` and `model_v3/` — **tracked** Instinct architecture code & tokenizers
- `out/` — **ignored** Instinct-trained inference weights (scanned by Chat WebUI)
- `checkpoints/` — **ignored** Instinct full training resume states (`*_resume.pth`)
- `.cache/` — **ephemeral** tool caches (`torch_compile`, `datasets` scratch)

All model weights and upstream metadata under `models/` are **git-ignored** (only this `models/README.md` is tracked).

## Directory Layout

```text
models/
├─ README.md                        # Tracked guide
├─ teachers/                        # External teacher models for OPD / KD
│  └─ <org>/<model>/                #   e.g. models/teachers/openbmb/MiniCPM5-2B/
│     ├─ config.json                #   Flat HuggingFace / ModelScope files
│     ├─ tokenizer.json             #   (no opaque blobs/<sha256> or snapshots/<rev> maze)
│     ├─ model-*.safetensors
│     └─ download_manifest.json     #   Pinned commit SHA, source endpoint, per-file SHA-256
├─ reward/                          # External reward models for PPO / GRPO / Agent RL
│  └─ <org>/<model>/
└─ _archive/                        # Retired / superseded external models (archive, don't overwrite)
```

## Downloading & Auto-Discovery

- Run `start_download_minicpm5_2b.bat` (or `python scripts/download_opd_teacher.py --repo <org>/<model>`) to download with **16 MiB chunk-bitmap resume** and **SHA-256 verification** into `models/teachers/<org>/<model>/` (works uniformly for `hf-mirror.com`, `huggingface.co`, HTTP proxies, and ModelScope).
- Temporary `.part` and `.chunks.json` resume files live inside `<model>/_tmp/` and are deleted automatically after SHA-256 verification succeeds.
- If you download a weight shard manually (browser / IDM / aria2), drop `model-*.safetensors` directly into `models/teachers/<org>/<model>/`.
- `trainer/train_opd.py` automatically resolves `--teacher_model openbmb/MiniCPM5-2B` to `models/teachers/openbmb/MiniCPM5-2B/` before attempting any network lookup.
