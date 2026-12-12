"""Atomic, pickle-free native weights and complete training checkpoints."""
import ctypes as ct
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter
import numpy as np

_STAGING_CHUNK_BYTES = 32 * 1024 * 1024
_DIRECT_DTYPE = {'bf16': (np.uint16, True), 'u16': (np.uint16, False), 'fp32': (np.float32, False)}


def _json(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    raise TypeError(type(value).__name__)


def _pinned_staging(backend, max_bytes):
    """Return a bounded reusable pinned host buffer (addr, cap) on CUDA backends."""
    if (max_bytes <= 0 or getattr(backend, '_dtoh', None) is None
            or not hasattr(backend, '_bind') or getattr(backend, '_context', None) is None):
        return None, 0
    target = min(int(max_bytes), _STAGING_CHUNK_BYTES)
    if backend._host_pointer is None or backend._host_capacity < target:
        allocate = backend._bind('cuMemHostAlloc', [ct.POINTER(ct.c_void_p), ct.c_size_t, ct.c_uint])
        backend._host_free = backend._bind('cuMemFreeHost', [ct.c_void_p])
        pointer = ct.c_void_p()
        allocate(ct.byref(pointer), target, 0)
        if backend._host_pointer is not None:
            backend._host_free(backend._host_pointer)
        backend._host_pointer, backend._host_capacity = pointer, target
    return backend._host_pointer.value, backend._host_capacity


def _dtoh_copy(backend, tensor, raw, pinned=None):
    nbytes = raw.nbytes
    if nbytes == 0:
        return
    dst_addr = raw.ctypes.data
    pinned_ptr, pinned_cap = pinned if pinned is not None else (None, 0)
    if pinned_ptr and pinned_cap > 0:
        offset = 0
        while offset < nbytes:
            chunk = min(pinned_cap, nbytes - offset)
            backend._dtoh(pinned_ptr, tensor.storage + offset, chunk)
            ct.memmove(dst_addr + offset, pinned_ptr, chunk)
            offset += chunk
    else:
        backend._dtoh(dst_addr, tensor.storage, nbytes)


def _snapshot_tensor(engine, value, *, synced=False, pinned=None, alloc=None):
    """Export device tensor preserving exact bit patterns; BF16 uses 2-byte uint16."""
    tensor = value.data if hasattr(value, 'data') else value
    backend = engine.backend
    direct = _DIRECT_DTYPE.get(tensor.dtype)
    if (direct is not None and getattr(backend, '_dtoh', None) is not None
            and hasattr(backend, '_check_tensor')):
        np_dtype, is_bf16 = direct
        if not synced:
            backend.synchronize()
        backend._check_tensor(tensor, check_context=not synced)
        raw = alloc(tensor.shape, np_dtype) if alloc is not None else np.empty(tensor.shape, dtype=np_dtype)
        _dtoh_copy(backend, tensor, raw, pinned)
        return raw, is_bf16
    if tensor.dtype == 'bf16':
        arr = np.ascontiguousarray(engine.numpy(value), dtype=np.float32)
        return (arr.view(np.uint32) >> np.uint32(16)).astype(np.uint16), True
    if tensor.dtype == 'u16':
        return engine.numpy(value).astype(np.uint16, copy=False), False
    return engine.numpy(value).astype(np.float32, copy=False), False


def decode_array(archive, key, bf16_keys=()):
    """Decode a checkpoint array, reconstructing float32 from uint16 when listed in bf16_keys."""
    arr = archive[key]
    if key in bf16_keys:
        return (np.asarray(arr, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)
    return arr


def _prepare_staging(models, optimizers, adapters_only, staging_slab):
    """Synchronize each active CUDA backend once and prepare contiguous + pinned staging."""
    backends = {}
    for m in models.values():
        b = m.e.backend
        if getattr(b, '_dtoh', None) is not None and hasattr(b, '_check_tensor'):
            backends[id(b)] = b
    for opt in optimizers.values():
        if opt is None:
            continue
        b = opt.e.backend
        if getattr(b, '_dtoh', None) is not None and hasattr(b, '_check_tensor'):
            backends[id(b)] = b
    if not backends:
        return {}, None, staging_slab
    for b in backends.values():
        b.synchronize()

    total_bytes = 0
    max_by_backend = {bid: 0 for bid in backends}

    def account(engine, value):
        nonlocal total_bytes
        b = engine.backend
        bid = id(b)
        if bid not in backends:
            return
        tensor = value.data if hasattr(value, 'data') else value
        direct = _DIRECT_DTYPE.get(tensor.dtype)
        if direct is None:
            return
        nbytes = int(tensor.numel) * np.dtype(direct[0]).itemsize
        total_bytes = (total_bytes + 63) & ~63
        total_bytes += nbytes
        if nbytes > max_by_backend[bid]:
            max_by_backend[bid] = nbytes

    for m in models.values():
        for name, p in m.params.items():
            if not adapters_only or '.lora.' in name:
                account(m.e, p)
    for opt in optimizers.values():
        if opt is None:
            continue
        for p, state in opt.state.items():
            for name, value in state.items():
                if name != 'step' and not isinstance(value, np.ndarray):
                    account(opt.e, value)
            if p in opt.present:
                account(opt.e, opt.gradients[p])

    pinned_by_backend = {
        bid: _pinned_staging(b, max_by_backend[bid]) for bid, b in backends.items()
    }
    if total_bytes <= 0:
        return pinned_by_backend, None, staging_slab

    if staging_slab is None or staging_slab.nbytes < total_bytes:
        slab = np.empty(total_bytes, dtype=np.uint8)
    else:
        slab = staging_slab
    cursor = [0]

    def alloc(shape, np_dtype):
        dtype = np.dtype(np_dtype)
        nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        start = (cursor[0] + 63) & ~63
        end = start + nbytes
        cursor[0] = end
        return slab[start:end].view(dtype).reshape(shape)

    return pinned_by_backend, alloc, slab


def snapshot(model,optimizer=None,progress=None,rng=None,extra_models=None,extra_optimizers=None,adapters_only=False,*,_slab_holder=None):
    arrays={};models={'model':model,**(extra_models or {})};optimizers={'model':optimizer,**(extra_optimizers or {})}
    metadata=dict(format='instinct-cublas-v1',config=model.config,progress=progress or {},
        engine_rng={'seed':model.e.seed,'counter':model.e.counter},rng=None if rng is None else rng.bit_generator.state,
        precision=dict(param_dtype=model.param_dtype,activation_dtype=model.activation_dtype,kv_cache_dtype=model.kv_cache_dtype),
        fp8=model.e.ops.fp8,fp8_filter=model.e.fp8_filter,optimizers={})
    if hasattr(model,'cache_precision_reference'):
        metadata['cache_precision_reference']=model.cache_precision_reference
    prior_slab=_slab_holder[0] if _slab_holder is not None else None
    pinned_by_backend,alloc,slab=_prepare_staging(models,optimizers,adapters_only,prior_slab)
    if _slab_holder is not None:
        _slab_holder[0]=slab
    synced_backends=set(pinned_by_backend)
    bf16_keys=[]
    for group,m in models.items():
        bid=id(m.e.backend);synced=bid in synced_backends;pinned=pinned_by_backend.get(bid)
        for name,p in m.params.items():
            if not adapters_only or '.lora.' in name:
                key=f'{group}/{name}'
                arr,is_bf16=_snapshot_tensor(m.e,p,synced=synced,pinned=pinned,alloc=alloc if synced else None)
                arrays[key]=arr
                if is_bf16:bf16_keys.append(key)
    for group,opt in optimizers.items():
        if opt is None:continue
        bid=id(opt.e.backend);synced=bid in synced_backends;pinned=pinned_by_backend.get(bid)
        info=opt.metadata();info['steps']={};info['present']=[p.name for p in opt.present]
        for p,state in opt.state.items():
            info['steps'][p.name]=state['step']
            for name,value in state.items():
                if name!='step':
                    key=f'optimizer/{group}/{p.name}/{name}'
                    if isinstance(value,np.ndarray):
                        arrays[key]=np.array(value,dtype=np.float32,copy=True)
                    else:
                        arr,is_bf16=_snapshot_tensor(opt.e,value,synced=synced,pinned=pinned,alloc=alloc if synced else None)
                        arrays[key]=arr
                        if is_bf16:bf16_keys.append(key)
            if p in opt.present:
                gkey=f'gradient/{group}/{p.name}'
                garr,is_bf16=_snapshot_tensor(opt.e,opt.gradients[p],synced=synced,pinned=pinned,alloc=alloc if synced else None)
                arrays[gkey]=garr
                if is_bf16:bf16_keys.append(gkey)
        metadata['optimizers'][group]=info
    if bf16_keys:
        metadata['bf16_keys']=sorted(bf16_keys)
    arrays['__metadata__']=np.asarray(json.dumps(metadata,default=_json,ensure_ascii=False))
    return arrays


def write(path,arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            np.savez(f,**arrays);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def save(path,*args,**kwargs):
    write(path,snapshot(*args,**kwargs))


def _write_training(resume, weights, adapter, arrays, report, on_complete=None):
    started = perf_counter()
    if weights is not None:
        info = json.loads(str(arrays['__metadata__']))
        info.update(optimizers={}, rng=None)
        model = {key: array for key, array in arrays.items() if key.startswith('model/')}
        if 'bf16_keys' in info:
            model_bf16 = [key for key in info['bf16_keys'] if key in model]
            if model_bf16:
                info['bf16_keys'] = model_bf16
            else:
                info.pop('bf16_keys', None)
        write(weights, {**model, '__metadata__': np.asarray(json.dumps(info, ensure_ascii=False))})
        if adapter is not None:
            info['progress'] = {}
            adapters = {key: array for key, array in model.items() if '.lora.' in key}
            if 'bf16_keys' in info:
                adapter_bf16 = [key for key in info['bf16_keys'] if key in adapters]
                if adapter_bf16:
                    info['bf16_keys'] = adapter_bf16
                else:
                    info.pop('bf16_keys', None)
            write(adapter, {**adapters, '__metadata__': np.asarray(json.dumps(info, ensure_ascii=False))})
    # Publish resume last. Each archive is written and replaced individually,
    # so the temporary files never require room for two checkpoint archives.
    write(resume, arrays)
    if report:
        print(f'[Native Checkpoint] step={report} background write completed in '
              f'{perf_counter() - started:.2f}s', flush=True)
    if on_complete is not None:
        on_complete()


class AsyncCheckpointer:
    """One immutable CPU snapshot in flight; IO errors surface at next save/close."""
    def __init__(self,enabled=True):
        from concurrent.futures import ThreadPoolExecutor
        self.executor=ThreadPoolExecutor(max_workers=1) if enabled else None
        self.pending=None
        self._slab=[None]
    def __enter__(self):return self
    def flush(self):
        if self.pending is not None:
            pending,self.pending=self.pending,None;pending.result()
    def save(self,path,*args,**kwargs):
        self.flush()  # Bound host memory and preserve overwrite ordering.
        arrays=snapshot(*args,_slab_holder=self._slab,**kwargs)
        if self.executor:self.pending=self.executor.submit(write,path,arrays)
        else:write(path,arrays)
    def save_training(self, resume, model, optimizer, progress, rng,
                      extra_models=None, extra_optimizers=None, *, weights=None, adapter=None,
                      on_complete=None):
        self.flush()
        started = perf_counter()
        arrays = snapshot(model, optimizer, progress, rng, extra_models, extra_optimizers, _slab_holder=self._slab)
        if self.executor:
            step = progress['steps']
            size = sum(array.nbytes for array in arrays.values()) / 2**30
            print(f'[Native Checkpoint] step={step} staged {size:.2f} GiB in '
                  f'{perf_counter() - started:.2f}s; writing in background', flush=True)
            self.pending = self.executor.submit(_write_training, resume, weights, adapter, arrays, step, on_complete)
        else:
            _write_training(resume, weights, adapter, arrays, None, on_complete)

    def __exit__(self,*exc):
        try:self.flush()
        finally:
            self._slab[0]=None
            if self.executor:self.executor.shutdown(wait=True)


def metadata(path):
    with np.load(path,allow_pickle=False) as z:return json.loads(str(z['__metadata__'])) if '__metadata__' in z else {}


def validate_resume_config(saved,current):
    """Allow only ckpt4 saved-activation budget changes during full resume.

    These fields select transient forward caches, not persistent training state.
    In particular, changing the checkpoint mode or MXFP8 precision is still an
    error. MXFP8 resumes pin the original compressed layer selection separately;
    additional cached FFN outputs stay BF16 to avoid new quantization error.
    """
    if isinstance(saved,dict) and isinstance(current,dict):
        saved={'freeze_embeddings':False,**saved}
        current={'freeze_embeddings':False,**current}
    if saved==current:return None
    budgets=('selective_cache_mib','selective_cache_by_seq')
    if (not isinstance(saved,dict) or not isinstance(current,dict)
            or saved.get('use_grad_checkpoint')!=4 or current.get('use_grad_checkpoint')!=4
            or {k:v for k,v in saved.items() if k not in budgets}
                != {k:v for k,v in current.items() if k not in budgets}):
        if isinstance(saved,dict) and isinstance(current,dict):
            old_ckpt,new_ckpt=saved.get('use_grad_checkpoint'),current.get('use_grad_checkpoint')
            old_ffn,new_ffn=bool(saved.get('native_mxfp8_cache_ffn',False)),bool(current.get('native_mxfp8_cache_ffn',False))
            if old_ckpt!=new_ckpt or old_ffn!=new_ffn:
                raise ValueError(
                    f'model configuration differs: cannot resume checkpoint across '
                    f'use_grad_checkpoint ({old_ckpt} -> {new_ckpt}) / '
                    f'native_mxfp8_cache_ffn ({old_ffn} -> {new_ffn}); checkpoint mode and FFN cache '
                    f'precision contract must match (use --from_weight for weight-only initialization)')
        raise ValueError('model configuration differs from the native resume checkpoint')
    return dict(previous={k:saved[k] for k in budgets if k in saved},
                current={k:current[k] for k in budgets if k in current})


def load(path,model,optimizer=None,rng=None,extra_models=None,extra_optimizers=None,adapters_only=False):
    if str(path).endswith('.pth'):
        raise ValueError('Convert .pth weights first: python scripts/convert_cublas_checkpoint.py --input PATH --output PATH.npz')
    e=model.e;models={'model':model,**(extra_models or {})};optimizers={'model':optimizer,**(extra_optimizers or {})}
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(str(z['__metadata__'])) if '__metadata__' in z else {}
        cache_change=None
        cache_reference=None
        if optimizer is not None:
            cache_change=validate_resume_config(meta.get('config'),model.config)
            cache_reference=meta.get('cache_precision_reference')
            if model.config.get('native_mxfp8_cache_ffn') and cache_change and cache_reference is None:
                cache_reference={k:meta['config'][k] for k in ('selective_cache_mib','selective_cache_by_seq') if k in meta['config']}
            if cache_reference is not None:
                from .selective import CACHE_BYTES
                current=model.config
                lengths=set(cache_reference.get('selective_cache_by_seq',{}))|set(current.get('selective_cache_by_seq',{}))
                for length in (None,*lengths):
                    def budget(values):
                        return values.get('selective_cache_by_seq',{}).get(length,values.get('selective_cache_mib',CACHE_BYTES/2**20))
                    if budget(current)<budget(cache_reference):
                        raise ValueError('cache budget is below the saved compressed-cache precision reference')
            precision=dict(param_dtype=model.param_dtype,activation_dtype=model.activation_dtype,kv_cache_dtype=model.kv_cache_dtype)
            if meta.get('precision') != precision or meta.get('fp8') != model.e.ops.fp8:
                raise ValueError('precision/FP8 recipe differs from the native resume checkpoint')
            if meta.get('fp8_filter','eligible')!=model.e.fp8_filter:
                raise ValueError('FP8 filter differs from the native resume checkpoint')
        # Validate all names/shapes before mutating any device buffers.
        bf16_keys=set(meta.get('bf16_keys',()))
        assignments=[]
        zero_targets=[]
        for group,m in models.items():
            opt=optimizers.get(group)
            offloaded=getattr(opt,'cpu_offload',()) if opt is not None else ()
            for name,p in m.params.items():
                if adapters_only and '.lora.' not in name:continue
                key=f'{group}/{name}'
                if key not in z:
                    if '.lora.' in name and not adapters_only:continue
                    if optimizer is None and name.startswith(('model.exit_head.','model.loop_gate.')):continue
                    raise ValueError('missing checkpoint parameter: '+key)
                master_key=f'optimizer/{group}/{p.name}/master'
                if opt is not None and p.dtype=='fp32' and master_key in z:
                    key=master_key
                if tuple(z[key].shape)!=p.shape:raise ValueError('checkpoint shape mismatch: '+key)
                if opt is not None and p in offloaded and 'master' in opt.state.get(p,{}):
                    continue
                assignments.append((p,key))
        for group,opt in optimizers.items():
            if opt is None:continue
            info=meta.get('optimizers',{}).get(group)
            if not info or info['kind']!=opt.kind:raise ValueError('optimizer type/state does not match resume checkpoint')
            if (info.get('muon_mantissa',False)!=opt.muon_mantissa or
                    info.get('muon_momentum_dtype','fp32')!=opt.muon_momentum_dtype):
                raise ValueError('Muon mantissa/momentum precision differs from resume checkpoint')
            present_names=set(info.get('present',()))
            for p,state in opt.state.items():
                for name,value in state.items():
                    if name=='step':continue
                    key=f'optimizer/{group}/{p.name}/{name}'
                    if name=='master' and key not in z:
                        key=f'{group}/{p.name}'
                    if key not in z or tuple(z[key].shape)!=value.shape:raise ValueError('missing or incompatible optimizer state: '+key)
                    if not isinstance(value,np.ndarray) and value.dtype=='u16' and (z[key].dtype!=np.uint16 or key in bf16_keys):
                        raise ValueError('mantissa must contain raw uint16 state: '+key)
                    assignments.append((value,key))
                gkey=f'gradient/{group}/{p.name}'
                if p.name in present_names or gkey in z:
                    assignments.append((opt.gradients[p],gkey))
                else:
                    zero_targets.append(opt.gradients[p])
        for target,key in assignments:
            if key not in z or tuple(z[key].shape)!=target.shape:
                raise ValueError('missing or incompatible checkpoint tensor: '+key)
            if key in bf16_keys and z[key].dtype!=np.uint16:
                raise ValueError('BF16 checkpoint tensor must have uint16 storage: '+key)
        for target,key in assignments:
            if isinstance(target,np.ndarray):
                np.copyto(target,np.asarray(decode_array(z,key,bf16_keys),dtype=target.dtype))
                continue
            if (key in bf16_keys and target.dtype=='bf16'
                    and getattr(e.backend,'_htod',None) is not None
                    and hasattr(e.backend,'copy_from_numpy')):
                e.backend.copy_from_numpy(target.data,np.ascontiguousarray(z[key],dtype=np.uint16))
                continue
            mark=e.backend.mark()
            with e.no_grad():
                source=(e.wrap(e.backend.from_numpy(z[key])) if target.dtype=='u16'
                        else e.array(decode_array(z,key,bf16_keys)))
                e.copy(target,source)
            e.backend.release_since(mark)
        if zero_targets:
            import triton
            from model.dense_triton.runtime import Scalar
            from . import tensor_kernels as tk
            for target in zero_targets:
                e.backend.launch(tk.fill,(triton.cdiv(target.size,256),),(target.data,Scalar(0.)),N=target.size)
        from .optim import upload_parameter
        for group,opt in optimizers.items():
            if opt is None:continue
            for p in getattr(opt,'cpu_offload',()):
                master=opt.state[p].get('master')
                if master is not None:
                    upload_parameter(e,p,master)
            info=meta['optimizers'][group]
            for name in opt.metadata():
                if name in info and name!='embed_cpu_offload':setattr(opt,name,info[name])
            opt.present={p for p in opt.parameters if p.name in info['present']}
            for p,state in opt.state.items():state['step']=info['steps'][p.name]
        if optimizer is not None:
            e.seed,e.counter=meta['engine_rng']['seed'],meta['engine_rng']['counter']
            if rng is not None and meta.get('rng') is not None:rng.bit_generator.state=meta['rng']
            if cache_reference is not None:model.cache_precision_reference=cache_reference
            elif hasattr(model,'cache_precision_reference'):del model.cache_precision_reference
        if cache_change:
            print('Native ckpt4 cache budget changed on full resume: '+json.dumps(cache_change,sort_keys=True)
                  +'; weights, optimizer, RNG and data progress restored unchanged; compressed-cache precision reference='
                  +json.dumps(cache_reference,sort_keys=True)+'.',flush=True)
        return meta.get('progress',{})
