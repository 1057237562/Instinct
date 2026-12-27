#!/usr/bin/env bash
# Default action is an offline CPU preflight. Neither check nor upload starts training.
set -euo pipefail
cd /root/autodl-tmp
export PYTHONUTF8=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=/root/miniconda3/lib/python3.12/site-packages:/root/instinct-runtime/venv/lib/python3.12/site-packages:/root/autodl-tmp
export INSTINCT_PACKED_ATTENTION_BACKEND=flex INSTINCT_CAUSAL_ATTENTION_BACKEND=flex
export INSTINCT_FLEX_AUTOTUNE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py=/root/miniconda3/bin/python
run=instinctv3_target4m_s19
base=dataset/instinctv3_target16m_s19
weights=instinctv3_rlvr_fp32_s4c_out/instinctv3_rlvr_fp32_s4c_step00019
out=/root/autodl-tmp/${run}_out
ckpt=${S19_PILOT_CKPT_DIR:-/dev/shm/instinctv3_target4m_s19_ckpt}
action=${1:-check}
case "$action" in
  check|start) resume=0 ;;
  resume) resume=1 ;;
  *) echo 'usage: bash run_s19_target4m.sh [check|start|resume]' >&2; exit 2 ;;
esac
args=(--init_weights "$weights.pth" --config_path "$weights.json"
  --tokenizer_path model_v3 --data_path "$base/pilot4m/packed/manifest.json"
  --save_dir "$out" --checkpoint_dir "$ckpt" --save_weight "$run"
  --train_policy full --max_seq_len 16384 --batch_size 1 --accumulation_steps 4
  --max_opt_steps 0 --learning_rate 1.5e-6 --lr_warmup_ratio 0.05
  --lr_init_ratio 0.1 --lr_min_ratio 0.1 --weight_decay 0.01
  --grad_clip 1.0 --z_loss_coef 0.0001 --loss_chunk_size 2048
  --use_grad_checkpoint 2 --fp32_master_weights 1 --cpu_threads 20
  --log_interval 2 --save_interval 25 --from_resume "$resume" --seed 42)
(cd "$base" && sha256sum --quiet -c SHA256SUMS)
sha256sum --quiet -c "$base/parent.sha256"
CUDA_VISIBLE_DEVICES='' "$py" - "$base" "${args[@]}" <<'PY'
import sys,json,math
from pathlib import Path
from trainer import train_packed_sft_pt as pt
import torch
root=Path(sys.argv[1])
args=pt.build_parser().parse_args(sys.argv[2:])
tok=pt.NativeTokenizer(args.tokenizer_path)
for name, expected in [('pilot4m',4000000),('full16m',16000000)]:
    packed=pt.PackedSFT(root/name/'packed',tok,max_length=args.max_seq_len)
    info=json.loads((root/name/'packed/packing.report.json').read_text())
    assert packed.total_tokens==expected and packed.total_supervised_tokens==info['audit']['total_supervised_tokens']
    assert info['discarded_long_sample_count']==0 and info['audit']['supervised_empty_thinking_blocks']==0
    ids,labels,segments=packed.batch([0,len(packed)-1])[:3]
    assert ids.shape==labels.shape==segments.shape==(2,16384)
    print(name,len(packed),packed.total_tokens,packed.total_supervised_tokens,packed.fingerprint)
    if name=='pilot4m':
        print('updates',math.ceil(len(packed)/(args.batch_size*args.accumulation_steps)))
cfg=json.loads(Path(args.config_path).read_text())
cfg={k:v for k,v in cfg.items() if not k.startswith(('native_','selective_cache_'))}
cfg['use_grad_checkpoint']=args.use_grad_checkpoint
torch.set_num_threads(4)
model=pt.InstinctForCausalLM(pt.InstinctConfig(**cfg)).to(dtype=torch.bfloat16)
sd=torch.load(args.init_weights,map_location='cpu',weights_only=True,mmap=True)
pt._load_state_dict_strict(model,sd.get('model',sd),label='pilot-preflight')
p=pt.apply_train_policy(model,args.train_policy,router_active=True)
assert p['total_params']==p['trainable_params']
print('CPU preflight OK',p['trainable_params'],'parameters')
PY
if [[ "$action" == check ]]; then exit 0; fi
if [[ -e "$ckpt/.pause_request" || -e checkpoints/.pause_request ]]; then
  echo 'Pause marker present. Leaving it intact.' >&2; exit 1
fi
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; then
  echo 'GPU occupied. No training started.' >&2; exit 1
fi
if pgrep -f 'python[^ ]* .*trainer/train_[[:alnum:]_]+\.py' >/dev/null; then
  echo 'Another trainer is active.' >&2; exit 1
fi
mkdir -p "$out" "$ckpt"
exec 9>"$out/.pilot.lock"
flock -n 9 || exit 1
state="$ckpt/${run}_resume.pth"
if [[ $resume == 0 ]]; then
  [[ ! -e "$state" && ! -e "$out/$run.pth" ]] || { echo 'Existing run, use resume.' >&2; exit 1; }
else
  [[ -s "$state" && -s "$out/$run.pth" ]] || { echo 'Missing resume pair.' >&2; exit 1; }
fi
"$py" - "$ckpt" "$out" "$resume" <<'PY'
from pathlib import Path
import sys,os,shutil,torch
assert torch.cuda.is_available()
ck,out,resume=sys.argv[1:]
required={}
for path,gb in [(ck,16 if int(resume) else 29),(out,5)]:
    dev=os.stat(path).st_dev
    required[dev]=required.get(dev,0)+gb
    if shutil.disk_usage(path).free<required[dev]*2**30:raise RuntimeError('Insufficient atomic-save space on '+path)
PY
exec "$py" -u trainer/train_packed_sft_pt.py "${args[@]}" >>"$out/train.log" 2>&1
