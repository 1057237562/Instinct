"""Tensorwise FP8 FFN: reduce statistics, then write GEMM layouts directly."""
import triton
import triton.language as tl
from model.dense_triton import linear as lin
from . import tensor_kernels as tk


@triton.jit
def values(G,U,DY,offset,mask,BACKWARD:tl.constexpr):
    g=tl.load(G+offset,mask,0).to(tl.float32)
    u=tl.load(U+offset,mask,0).to(tl.float32)
    denominator=1.+tl.exp(-g)
    a=(g/denominator).to(G.dtype.element_ty).to(tl.float32)
    y=(a*u).to(G.dtype.element_ty).to(tl.float32)
    dg=tl.full(offset.shape,0.,tl.float32);du=dg
    if BACKWARD:
        dy=tl.load(DY+offset,mask,0).to(tl.float32)
        sig=1./denominator
        derivative=sig*(1.+g*(1.-sig))
        dg=((dy*u)*derivative).to(G.dtype.element_ty).to(tl.float32)
        du=(dy*a).to(U.dtype.element_ty).to(tl.float32)
    return y,dg,du


@triton.jit
def statistics(G,U,DY,MY,MG,MU,N:tl.constexpr,BACKWARD:tl.constexpr,B:tl.constexpr=1024):
    i=tl.program_id(0)*B+tl.arange(0,B);mask=i<N
    y,dg,du=values(G,U,DY,i,mask,BACKWARD)
    tl.store(MY+tl.program_id(0),tl.max(tl.where(mask,tl.abs(y),0.),0))
    if BACKWARD:
        tl.store(MG+tl.program_id(0),tl.max(tl.where(mask,tl.abs(dg),0.),0))
        tl.store(MU+tl.program_id(0),tl.max(tl.where(mask,tl.abs(du),0.),0))


@triton.jit
def cached_statistics(G,U,DY,MY,MG,MU,Y,DG,DU,N:tl.constexpr,BACKWARD:tl.constexpr,B:tl.constexpr=1024):
    i=tl.program_id(0)*B+tl.arange(0,B);mask=i<N
    y,dg,du=values(G,U,DY,i,mask,BACKWARD)
    tl.store(Y+i,y,mask)
    tl.store(MY+tl.program_id(0),tl.max(tl.where(mask,tl.abs(y),0.),0))
    if BACKWARD:
        tl.store(DG+i,dg,mask);tl.store(DU+i,du,mask)
        tl.store(MG+tl.program_id(0),tl.max(tl.where(mask,tl.abs(dg),0.),0))
        tl.store(MU+tl.program_id(0),tl.max(tl.where(mask,tl.abs(du),0.),0))


@triton.jit
def quantized_values(G,U,DY,SY,SG,SU,Y,QG,QGT,QU,QUT,
                     ROWS:tl.constexpr,COLS:tl.constexpr,BACKWARD:tl.constexpr,TILE:tl.constexpr=32,
                     FLAT_FORWARD:tl.constexpr=False, COL_TILE:tl.constexpr=0, COL_MAJOR_GRID:tl.constexpr=False,
                     PRECOMPUTED:tl.constexpr=False):
    if FLAT_FORWARD and not BACKWARD:
        pos=tl.program_id(0)*1024+tl.arange(0,1024);valid=pos<ROWS*COLS
    else:
        width:tl.constexpr=COL_TILE if COL_TILE else TILE
        row=tl.program_id(1 if COL_MAJOR_GRID else 0)*TILE+tl.arange(0,TILE)
        col=tl.program_id(0 if COL_MAJOR_GRID else 1)*width+tl.arange(0,width)
        pos=row[:,None]*COLS+col[None,:];valid=(row[:,None]<ROWS)&(col[None,:]<COLS)
    if PRECOMPUTED:
        y=tl.load(G+pos,valid,0).to(tl.float32);dg=y;du=y
        if BACKWARD:
            dg=tl.load(U+pos,valid,0).to(tl.float32);du=tl.load(DY+pos,valid,0).to(tl.float32)
    else:y,dg,du=values(G,U,DY,pos,valid,BACKWARD)
    yq=tl.minimum(tl.maximum(y*tl.load(SY),-448.),448.).to(Y.dtype.element_ty,fp_downcast_rounding='rtne')
    if BACKWARD:
        tl.store(Y+col[None,:]*ROWS+row[:,None],yq,valid)
        gq=tl.minimum(tl.maximum(dg*tl.load(SG),-57344.),57344.).to(QG.dtype.element_ty,fp_downcast_rounding='rtne')
        uq=tl.minimum(tl.maximum(du*tl.load(SU),-57344.),57344.).to(QU.dtype.element_ty,fp_downcast_rounding='rtne')
        tl.store(QG+pos,gq,valid);tl.store(QGT+col[None,:]*ROWS+row[:,None],gq,valid)
        tl.store(QU+pos,uq,valid);tl.store(QUT+col[None,:]*ROWS+row[:,None],uq,valid)
    else:tl.store(Y+pos,yq,valid)


@triton.jit
def quantized_backward_staged(G,U,DY,SY,SG,SU,Y,QG,QGT,QU,QUT,
                              ROWS:tl.constexpr,COLS:tl.constexpr,TILE:tl.constexpr=64,
                              COL_TILE:tl.constexpr=64,COL_MAJOR_GRID:tl.constexpr=False,
                              BARRIERS:tl.constexpr=False):
    row=tl.program_id(1 if COL_MAJOR_GRID else 0)*TILE+tl.arange(0,TILE)
    col=tl.program_id(0 if COL_MAJOR_GRID else 1)*COL_TILE+tl.arange(0,COL_TILE)
    pos=row[:,None]*COLS+col[None,:];valid=(row[:,None]<ROWS)&(col[None,:]<COLS)
    transposed=col[None,:]*ROWS+row[:,None]
    g=tl.load(G+pos,valid,0).to(tl.float32);u=tl.load(U+pos,valid,0).to(tl.float32)
    denominator=1.+tl.exp(-g)
    activated=(g/denominator).to(G.dtype.element_ty).to(tl.float32)
    y=(activated*u).to(G.dtype.element_ty).to(tl.float32)
    yq=tl.minimum(tl.maximum(y*tl.load(SY),-448.),448.).to(Y.dtype.element_ty,fp_downcast_rounding='rtne')
    tl.store(Y+transposed,yq,valid)
    if BARRIERS:tl.debug_barrier()
    dy=tl.load(DY+pos,valid,0).to(tl.float32);sig=1./denominator
    derivative=sig*(1.+g*(1.-sig))
    dg=((dy*u)*derivative).to(G.dtype.element_ty).to(tl.float32)
    gq=tl.minimum(tl.maximum(dg*tl.load(SG),-57344.),57344.).to(QG.dtype.element_ty,fp_downcast_rounding='rtne')
    tl.store(QG+pos,gq,valid);tl.store(QGT+transposed,gq,valid)
    if BARRIERS:tl.debug_barrier()
    du=(dy*activated).to(U.dtype.element_ty).to(tl.float32)
    uq=tl.minimum(tl.maximum(du*tl.load(SU),-57344.),57344.).to(QU.dtype.element_ty,fp_downcast_rounding='rtne')
    tl.store(QU+pos,uq,valid);tl.store(QUT+transposed,uq,valid)


def _scale(ops,partial,maximum):
    if getattr(ops.backend,'fused_scale_inverse',False):
        from .quantization import make_scale
        return make_scale(ops,partial,maximum)
    while partial.numel>1024:
        reduced=ops.empty((triton.cdiv(partial.numel,1024),),'fp32')
        ops.backend.launch(lin.amax_partial,(reduced.numel,),(partial,reduced),SIZE=partial.numel,BLOCK=1024)
        partial=reduced
    scale=ops.empty((1,),'fp32')
    ops.backend.launch(lin.scale_from_amax,(1,),(partial,scale),COUNT=partial.numel,
                       FP8_MAX=maximum,BLOCK=triton.next_power_of_2(partial.numel))
    return scale


def quantize_swiglu(ops,gate,up,dy=None):
    if getattr(ops.backend,'mxfp8_training',False):
        from .mxfp8 import quantize_swiglu as mx_swiglu
        return mx_swiglu(ops,gate,up,dy)
    rows,cols=gate.shape;backward=dy is not None
    block=getattr(ops.backend,'ffn_statistics_block',1024)
    partials=[ops.empty((triton.cdiv(gate.numel,block),),'fp32') for _ in range(3 if backward else 1)]
    py,pg,pu=(partials+[partials[0]]*3)[:3]
    cached=getattr(ops.backend,'ffn_materialize_backward' if backward else 'ffn_materialize_forward',False)
    operands=(gate,up,dy or gate)
    if cached:
        intermediates=[ops.empty(gate.shape,gate.dtype) for _ in range(3 if backward else 1)]
        cy,cg,cu=(intermediates+[intermediates[0]]*3)[:3]
        ops.backend.launch(cached_statistics,(py.numel,),(*operands,py,pg,pu,cy,cg,cu),N=gate.numel,BACKWARD=backward,B=block)
        operands=(cy,cg,cu)
    else:ops.backend.launch(statistics,(py.numel,),(*operands,py,pg,pu),N=gate.numel,BACKWARD=backward,B=block)
    sy=_scale(ops,py,448.)
    y=ops.empty((cols,rows) if backward else (rows,cols),'fp8e4nv')
    if backward:
        sg,su=(_scale(ops,p,57344.) for p in (pg,pu))
        qg,qu=[ops.empty((rows,cols),'fp8e5') for _ in range(2)]
        qgt,qut=[ops.empty((cols,rows),'fp8e5') for _ in range(2)]
        qg.transpose_data,qu.transpose_data=qgt,qut
    else:sg=su=sy;qg=qgt=qu=qut=y
    tile=getattr(ops.backend,'ffn_quant_tile',32)
    flat=getattr(ops.backend,'ffn_flat_forward',False)
    width=getattr(ops.backend,'ffn_quant_col_tile',tile)
    col_major=getattr(ops.backend,'ffn_col_major_grid',False)
    grid=(triton.cdiv(rows,tile),triton.cdiv(cols,width))
    if col_major:grid=grid[::-1]
    if flat and not backward:grid=(triton.cdiv(rows*cols,1024),)
    stage=getattr(ops.backend,'ffn_backward_stage',0)
    if backward and stage and not cached:
        ops.backend.launch(quantized_backward_staged,grid,
            (*operands,sy,sg,su,y,qg,qgt,qu,qut),ROWS=rows,COLS=cols,TILE=tile,COL_TILE=width,
            COL_MAJOR_GRID=col_major,BARRIERS=stage==2)
    else:
        ops.backend.launch(quantized_values,grid,
            (*operands,sy,sg,su,y,qg,qgt,qu,qut),ROWS=rows,COLS=cols,BACKWARD=backward,
            TILE=tile,FLAT_FORWARD=flat,COL_TILE=width,COL_MAJOR_GRID=col_major,PRECOMPUTED=cached)
    return (y,sy,qg,sg,qu,su) if backward else (y,sy)


def eligible(model,x,prefix):
    e=model.e
    if (not getattr(e.backend,'fused_ffn',False) or not e.ops.fp8 or x.dtype!='bf16'
        or model.adapters or model.fuse_projections or model.config['hidden_act']!='silu'
        or e.backend.weight_stream!=e.backend.main_stream):return False
    for name in ('gate_proj.weight','up_proj.weight','down_proj.weight'):
        w=model.params[prefix+name];n,k=w.shape
        if w.dtype!='bf16' or n%16 or k%16:return False
        if e.fp8_filter=='auto' and k<=4096 and n<=1024:return False
    return True


def _release_live(backend, tensors):
    if not hasattr(backend, 'release_owned'):
        return
    live = getattr(backend, '_live', None)
    pinned = getattr(backend, '_pinned', ())
    if live is None:
        return
    seen = set()
    owned = []
    for t in tensors:
        if t is None or getattr(t, 'owner', None) is not backend:
            continue
        ptr = t.storage
        if ptr in seen or ptr not in live or ptr in pinned:
            continue
        seen.add(ptr)
        owned.append(t)
    if owned:
        backend.release_owned(owned)


def _release_norm_forward(backend, tensor):
    prepared = getattr(tensor, 'mx32_quantized', None)
    if prepared is None:
        return
    q, s = prepared
    if not hasattr(q, 'transpose_data'):
        return
    _release_live(backend, (tensor, q, s, getattr(tensor, 'amax_partial', None)))
    q.mx32_source = None
    q.storage = 0
    q._released = True
    tensor.mx32_quantized = None
    if hasattr(tensor, 'amax_partial'):
        tensor.amax_partial = None


def _filter_uncached(ops, weights, candidates):
    """Exclude quantized weights/scales owned by persistent weight caches."""
    cached_ptrs = set()
    wcache = getattr(ops, '_weight_cache', None)
    if isinstance(wcache, dict):
        for entry in wcache.values():
            for item in (entry if isinstance(entry, tuple) else (entry,)):
                if hasattr(item, 'storage'):
                    cached_ptrs.add(item.storage)
    for wparam in weights:
        qs = getattr(wparam, 'quant_scale_storage', None)
        if qs is not None:
            cached_ptrs.add(qs.storage)
    return [c for c in candidates if c is not None and getattr(c, 'storage', None) not in cached_ptrs]


def apply(model,x,prefix,*,residual=None,output=None,lean=False):
    e,ops=model.e,model.e.ops
    b=e.backend
    can_reclaim=(lean and hasattr(b,'release_owned') and b._commands is None
                 and b.main_stream==b.weight_stream==b.stream)
    wg,wu,wd=[model.params[prefix+n+'_proj.weight'] for n in ('gate','up','down')]
    cache=e.replay_cache
    def project(w):
        selected=cache is not None and w.name in cache.linear_names
        if selected and cache.replay:
            value=cache.values[w.name]
            return (value[0] if isinstance(value,tuple) else value),ops.linear_saved(x.data,w.data)
        y,saved=ops.linear(x.data,w.data)
        if selected:cache.values[w.name]=y
        return y,saved
    prev_layouts=ops.save_activation_layouts
    if lean:
        ops.save_activation_layouts=bool(getattr(b,'fused_activation_layouts',False))
    try:
        with ops.reuse_scope():
            gate,gs=project(wg);up,us=project(wu)
    finally:
        ops.save_activation_layouts=prev_layouts
    if can_reclaim and getattr(b,'mxfp8_training',False):
        _release_norm_forward(b,x.data)
    rows=gate.numel//gate.shape[-1]
    if gate.shape!=(rows,gate.shape[-1]):gate=gate.view(rows,gate.shape[-1])
    if up.shape!=(rows,up.shape[-1]):up=up.view(rows,up.shape[-1])
    if output is None:
        compress=(cache is not None and cache.compress_ffn and not cache.replay
                  and wg.name in cache.linear_names and wu.name in cache.linear_names)
        lean_compress=(can_reclaim and getattr(b,'mxfp8_training',False)
                       and getattr(b,'mxfp8_cache_ffn',False))
        if compress:
            from .mxfp8 import quantize_swiglu as quantize_cached
            qa,sa,cg,sg,cu,su=quantize_cached(ops,gate,up,save_inputs=True)
            cache.values[wg.name]=(cg,sg);cache.values[wu.name]=(cu,su)
            qw,sw=ops.quantize(wd.data)
            output=ops.mm(qa,qw,transpose_b=True,scales=(sa,sw),out_dtype=x.dtype).view(*x.shape)
        elif lean_compress:
            from .mxfp8 import quantize_swiglu as quantize_cached
            qa,sa,cg,sg,cu,su=quantize_cached(ops,gate,up,save_inputs=True)
            qw,sw=ops.quantize(wd.data)
            output=ops.mm(qa,qw,transpose_b=True,scales=(sa,sw),out_dtype=x.dtype).view(*x.shape)
            _release_live(b,(gate,up,qa,sa,*_filter_uncached(ops,(wd.data,),(qw,sw))))
            gate,up=cg,cu
        else:
            qa,sa=quantize_swiglu(ops,gate,up)
            qw,sw=ops.quantize(wd.data)
            output=ops.mm(qa,qw,transpose_b=True,scales=(sa,sw),out_dtype=x.dtype).view(*x.shape)
            if can_reclaim:
                _release_live(b,(qa,sa,*_filter_uncached(ops,(wd.data,),(qw,sw))))
    def backward(g):
        with ops.reuse_scope():
            b=e.backend
            reclaim_ckpt4=(getattr(b,'ffn_reclaim_intermediates',False) and getattr(e,'consume_checkpoint_cache',False)
                           and cache is not None and cache.replay and b._commands is None
                           and b.main_stream==b.weight_stream==b.stream)
            reclaim_lean=(can_reclaim and getattr(b,'ffn_reclaim_intermediates',False))
            reclaim=reclaim_ckpt4 or reclaim_lean
            temporary=b.mark() if reclaim else None
            dy=ops.cast_for_quantize(g,x.dtype).view(rows,x.shape[-1]);qd,sd=ops.quantize(dy,'fp8e5')
            qw,sw=ops.quantize(wd.data)
            prior=ops._role
            try:
                ops._role='dX'
                dh=ops.mm(qd,qw,scales=(sd,sw),out_dtype=x.dtype)
                ya,sy,qg,sg,qu,su=quantize_swiglu(ops,gate,up,dh)
                if reclaim:
                    # The quantized operands now contain every value needed by
                    # the remaining FFN VJP. Their producer temporaries and the
                    # private gate/up outputs have no later readers.
                    keep=(qd,sd,ya,sy,qg,sg,qu,su)
                    keep+=tuple(t.transpose_data for t in (qd,qg,qu) if hasattr(t,'transpose_data'))
                    keep+=tuple(t.mx32_scale for t in keep if hasattr(t,'mx32_scale'))
                    b.release_since(temporary,keep=keep)
                    _release_live(b,(gate,up,getattr(gate,'mx32_scale',None),getattr(up,'mx32_scale',None)))
                    if reclaim_ckpt4:
                        cache.values.pop(wg.name,None);cache.values.pop(wu.name,None)
                ops._role='dW'
                dd=ops.mm(qd,ya,transpose_a=True,transpose_b=True,scales=(sd,sy),out_dtype=wd.dtype)
                if reclaim:_release_live(b,(ya,sy))
                dxg,dg=ops.linear_backward_quantized(gs,qg,sg)
                if reclaim:
                    storage=(qg,qg.transpose_data,sg)
                    if hasattr(qg.transpose_data,'mx32_scale'):storage+=(qg.transpose_data.mx32_scale,)
                    _release_live(b,storage)
                dxu,du=ops.linear_backward_quantized(us,qu,su)
                if reclaim_lean:
                    qx_t=getattr(gs[3],'transpose_data',None)
                    to_free=[qx_t,getattr(qx_t,'mx32_scale',None)]
                    to_free.extend(_filter_uncached(
                        ops,(wg.data,wu.data),
                        (gs[4],gs[5][1] if gs[5] else None,us[4],us[5][1] if us[5] else None),
                    ))
                    _release_live(b,to_free)
                if getattr(e.backend,'fused_norm_backward',False):
                    from .autograd import GradientSum
                    dx=GradientSum((dxg,dxu))
                else:
                    dx=ops.empty(x.shape,'fp32')
                    e.backend.launch(tk.gradient_sum,(triton.cdiv(x.size,1024),),(dxg,dxu,dxg,dxg,dx),N=x.size,COUNT=2)
            finally:ops._role=prior
        result=(dx,dg,du,dd)
        return result if residual is None else (*result,g)
    parents=(x,wg,wu,wd) if residual is None else (x,wg,wu,wd,residual)
    return e._node(output,parents,backward,x.dtype if residual is None else 'preserve')
