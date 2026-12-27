"""Native optimizer state, accumulation, loss scaling and updates."""
import math
import numpy as np
import triton
import triton.language as tl
from model.dense_triton.runtime import Scalar
from . import tensor_kernels as tk


def _fp32_to_bf16_u16(array):
    arr=np.ascontiguousarray(array,dtype=np.float32)
    bits=arr.view(np.uint32)
    nan=(bits&np.uint32(0x7fffffff))>np.uint32(0x7f800000)
    rounding=np.uint32(0x7fff)+((bits>>np.uint32(16))&np.uint32(1))
    rounded=(bits+rounding)>>np.uint32(16)
    return np.where(nan,(bits>>np.uint32(16))|np.uint32(0x0040),rounded).astype(np.uint16)


def upload_parameter(engine,parameter,values):
    arr=np.ascontiguousarray(values,dtype=np.float32)
    if getattr(engine.backend,'_htod',None) is not None and hasattr(engine.backend,'copy_from_numpy'):
        if parameter.dtype=='bf16':payload=_fp32_to_bf16_u16(arr)
        elif parameter.dtype=='fp16':payload=arr.astype(np.float16)
        else:payload=arr
        engine.backend.copy_from_numpy(parameter.data,payload)
        if hasattr(parameter.data,'quant_scale_valid'):parameter.data.quant_scale_valid=False
        return
    if parameter.dtype=='bf16':
        arr=(_fp32_to_bf16_u16(arr).astype(np.uint32)<<np.uint32(16)).view(np.float32)
    mark=engine.backend.mark()
    with engine.no_grad():
        engine.copy(parameter,engine.array(arr))
    engine.backend.release_since(mark)


def _is_embed_param(parameter):
    name=parameter.name or ''
    return 'embed_tokens' in name or 'lm_head' in name


def _is_moe_routed_param(parameter):
    name=parameter.name or ''
    return '.mlp.experts.' in name or '.mlp.gate.' in name or name.endswith('mlp.gate.weight')


def _no_weight_decay(parameter):
    return len(parameter.shape)<2 or _is_embed_param(parameter)


@triton.jit
def adamw_update(P,G,M,V,lr,decay,b1,b2,bc1,bc2,epsilon,scale,N:tl.constexpr,BLOCK:tl.constexpr=256):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);valid=i<N
    g=tl.load(G+i,valid,0).to(tl.float32)*scale
    m=b1*tl.load(M+i,valid,0)+(1.-b1)*g
    v=b2*tl.load(V+i,valid,0)+(1.-b2)*g*g
    p=tl.load(P+i,valid,0).to(tl.float32)*(1.-lr*decay)-lr*(m/bc1)/(tl.sqrt(v/bc2)+epsilon)
    tl.store(P+i,p,valid);tl.store(M+i,m,valid);tl.store(V+i,v,valid)
    tl.store(G+i,0.,valid)


class Optimizer:
    def __init__(self,engine,parameters,kind='adamw',lr=5e-4,weight_decay=.01,grad_clip=1.,
                 betas=(.9,.95),eps=1e-8,loss_scaling=False,momentum=.95,ns_steps=5,
                 muon_mantissa=False,muon_momentum_dtype='fp32',muon_batch_size=16,muon_workspace_mb=512,
                 embed_cpu_offload=False,adam_embed_lr_scale=1.,moe_routed_lr_scale=1.):
        if kind not in ('adamw','adafactor','muon'): raise ValueError('unknown optimizer')
        self.e,self.parameters,self.kind=engine,list(parameters),kind
        self.muon_mantissa=bool(muon_mantissa);self.muon_momentum_dtype=muon_momentum_dtype
        self.muon_batch_size=muon_batch_size;self.muon_workspace_mb=muon_workspace_mb
        self.embed_cpu_offload=bool(embed_cpu_offload)
        self.adam_embed_lr_scale=float(adam_embed_lr_scale)
        self.moe_routed_lr_scale=float(moe_routed_lr_scale)
        if not (math.isfinite(self.adam_embed_lr_scale) and self.adam_embed_lr_scale>=0.):
            raise ValueError('adam_embed_lr_scale must be finite and >= 0')
        if not (math.isfinite(self.moe_routed_lr_scale) and self.moe_routed_lr_scale>=0.):
            raise ValueError('moe_routed_lr_scale must be finite and >= 0')
        if self.muon_mantissa and kind != 'muon':raise ValueError('mantissa requires Muon')
        if muon_momentum_dtype not in ('fp32','bf16') or (muon_momentum_dtype=='bf16' and not self.muon_mantissa):
            raise ValueError('BF16 momentum requires Muon mantissa')
        if muon_batch_size<1 or muon_workspace_mb<=0:raise ValueError('Muon chunk limits must be positive')
        from .muon import hidden_matrix
        self.lr,self.weight_decay,self.grad_clip=lr,weight_decay,grad_clip
        self.betas,self.eps,self.momentum,self.ns_steps=betas,eps,momentum,ns_steps
        self.scale=65536. if loss_scaling else 1.;self.loss_scaling=loss_scaling
        self.good_steps,self.updates,self.accumulated=0,0,0
        self.growth_factor,self.backoff_factor,self.growth_interval=2.,.5,2000
        self.param_options,self.scheduler={},None
        self.distributed=None
        self._pending_alignment_damp=None
        self.last_hotswap_alignment=None
        self.present=set();self.state={};self.gradients={};self.cpu_offload=set()
        for p in self.parameters:
            split=self.muon_mantissa and hidden_matrix(p.name,p.shape)
            offload=self.embed_cpu_offload and kind in ('adamw','muon') and len(p.shape)==2 and not hidden_matrix(p.name,p.shape)
            if self.muon_mantissa:
                if split and p.dtype!='bf16':
                    raise ValueError('mantissa requires BF16 hidden matrices and FP32 companion parameters')
                if not split and not offload and p.dtype!='fp32':
                    raise ValueError('mantissa requires BF16 hidden matrices and FP32 companion parameters')
                if offload and p.dtype not in ('bf16','fp32'):
                    raise ValueError('offloaded embedding requires BF16 or FP32 parameter')
            grad_dtype='bf16' if split else (p.dtype if offload else 'fp32')
            self.gradients[p]=engine.full(p.shape,0.,grad_dtype)
            state={'step':0}
            if kind=='adafactor':
                if len(p.shape)>1:
                    state['row']=engine.full((*p.shape[:-1],1),0.)
                    state['col']=engine.full((*p.shape[:-2],1,p.shape[-1]),0.)
                else: state['variance']=engine.full(p.shape,0.)
            elif split:
                state['momentum']=engine.full(p.shape,0.,muon_momentum_dtype)
                state['mantissa']=engine.full(p.shape,0.,'u16')
            elif offload:
                self.cpu_offload.add(p)
                if p.dtype=='bf16':
                    state['master']=engine.numpy(p).astype(np.float32,copy=True)
                state['m']=np.zeros(p.shape,dtype=np.float32)
                state['v']=np.zeros(p.shape,dtype=np.float32)
            elif kind=='muon' and len(p.shape)==2 and not self.muon_mantissa:
                # Legacy non-mantissa Muon keeps all 2D params on Muon to match legacy .pth resume checkpoints;
                # modern production runs use muon_mantissa=True which restricts Muon to hidden_matrix(...) above.
                state['momentum']=engine.full(p.shape,0.)
            else: state.update(m=engine.full(p.shape,0.),v=engine.full(p.shape,0.))
            self.state[p]=state
        from .multi_tensor import MultiTensorPlan
        self.multi_tensor=MultiTensorPlan.create(self)
        from .muon import MuonPlan
        self.muon_plan=MuonPlan(self) if self.muon_mantissa else None

    def _param_weight_decay(self,parameter,options=None):
        if options is None:options=self.param_options.get(parameter.name,{})
        if 'weight_decay' in options:return options['weight_decay']
        return 0. if _no_weight_decay(parameter) else self.weight_decay

    def _param_adam_lr_scale(self,parameter):
        if _is_embed_param(parameter):
            return self.adam_embed_lr_scale
        if self.moe_routed_lr_scale!=1. and _is_moe_routed_param(parameter):
            return self.moe_routed_lr_scale
        return 1.

    def backward(self,loss):
        def consume(parameter,gradient):
            if parameter in self.gradients:
                self.e.copy(self.gradients[parameter],self.e.wrap(gradient),add=True)
                self.present.add(parameter)
            return True
        previous=getattr(self.e,'consume_checkpoint_cache',False)
        self.e.consume_checkpoint_cache=(getattr(self.e.backend,'release_checkpoint_cache',False)
            and hasattr(self.e.backend,'release_owned'))
        try:self.e.vjp(loss,self.e.full(loss.shape,self.scale).data,leaf_callback=consume)
        finally:self.e.consume_checkpoint_cache=previous
        self.accumulated+=1

    def accumulate(self,gradients):
        for p,g in gradients.items():
            if p not in self.gradients: continue
            self.e.copy(self.gradients[p],self.e.wrap(g),add=True);self.present.add(p)
        self.accumulated+=1

    def zero_grad(self,already_cleared=()):
        for p in self.present:
            if p in already_cleared:continue
            g=self.gradients[p]
            self.e.backend.launch(tk.fill,(triton.cdiv(g.size,256),),(g.data,Scalar(0.)),N=g.size)
        self.present.clear();self.accumulated=0

    def damp_momentum(self,gamma_muon,gamma_adam_m=None):
        """Scale first-order momentum buffers only; preserve AdamW v, Muon mantissa, and step."""
        g_muon=float(gamma_muon)
        g_adam=g_muon if gamma_adam_m is None else float(gamma_adam_m)
        if not (math.isfinite(g_muon) and 0.<=g_muon<=1.) or not (math.isfinite(g_adam) and 0.<=g_adam<=1.):
            raise ValueError('momentum damping factors must be finite and in [0, 1]')
        self._pending_alignment_damp=None
        e=self.e;b=e.backend
        muon_count=adam_count=0
        for p,state in self.state.items():
            if 'momentum' in state:
                buf=state['momentum']
                if g_muon==0.:
                    b.launch(tk.fill,(triton.cdiv(buf.size,256),),(buf.data,Scalar(0.)),N=buf.size)
                elif g_muon<1.:
                    b.launch(tk.binary_scalar,(triton.cdiv(buf.size,256),),(buf.data,buf.data,Scalar(g_muon)),N=buf.size,OP='mul')
                muon_count+=1
            elif 'm' in state:
                if p in self.cpu_offload:
                    if g_adam==0.:state['m'].fill(0.)
                    elif g_adam<1.:state['m']*=np.float32(g_adam)
                else:
                    buf=state['m']
                    if g_adam==0.:
                        b.launch(tk.fill,(triton.cdiv(buf.size,256),),(buf.data,Scalar(0.)),N=buf.size)
                    elif g_adam<1.:
                        b.launch(tk.binary_scalar,(triton.cdiv(buf.size,256),),(buf.data,buf.data,Scalar(g_adam)),N=buf.size,OP='mul')
                adam_count+=1
        return {'gamma_muon':g_muon,'gamma_adam_m':g_adam,'muon_damped':muon_count,'adam_damped':adam_count}

    def arm_alignment_damp(self,*,min_gamma=0.,ref_cos=.25,nesterov_compensate=True,damp_adam_m=False):
        """Arm one-shot cosine-alignment damping before the next optimizer update.

        By default (Muon active), damps only Muon first-order momentum with Nesterov
        beta^2 compensation down to ``min_gamma=0.0`` while preserving AdamW ``m``/``v``
        and Muon ``mantissa`` untouched.
        """
        mg,rc=float(min_gamma),float(ref_cos)
        if not (math.isfinite(mg) and 0.<=mg<=1.) or not (math.isfinite(rc) and rc>0.):
            raise ValueError('invalid alignment damping parameters')
        self._pending_alignment_damp={
            'min_gamma':mg,'ref_cos':rc,
            'nesterov_compensate':bool(nesterov_compensate),
            'damp_adam_m':bool(damp_adam_m),
        }

    def _apply_pending_alignment_damp(self,scale):
        cfg=self._pending_alignment_damp
        if cfg is None:return None
        self._pending_alignment_damp=None
        e=self.e;b=e.backend
        has_muon=any('momentum' in self.state[p] for p in self.present)
        dot_sum=g2_sum=m2_sum=0.
        for p in self.parameters:
            if p not in self.present:continue
            state=self.state[p]
            if has_muon:
                if 'momentum' not in state:continue
                buf=state['momentum']
            else:
                if 'm' not in state:continue
                buf=state['m']
            if p in self.cpu_offload and isinstance(buf,np.ndarray):
                g_np=e.numpy(self.gradients[p]).astype(np.float64,copy=False)*float(scale)
                m_np=buf.astype(np.float64,copy=False)
                dot_sum+=float(np.sum(g_np*m_np))
                g2_sum+=float(np.sum(g_np*g_np))
                m2_sum+=float(np.sum(m_np*m_np))
                continue
            local=b.mark()
            n=buf.size;blocks=triton.cdiv(n,1024)
            od=b.empty((blocks,),'fp32');og=b.empty((blocks,),'fp32');om=b.empty((blocks,),'fp32')
            b.launch(tk.dot_norm_partials,(blocks,),(self.gradients[p].data,buf.data,od,og,om,Scalar(scale)),N=n,BLOCK=1024)
            dot_sum+=float(e.item(e.sum_partials(od)))
            g2_sum+=float(e.item(e.sum_partials(og)))
            m2_sum+=float(e.item(e.sum_partials(om)))
            b.release_since(local)
        denom=math.sqrt(max(g2_sum,0.))*math.sqrt(max(m2_sum,0.))
        if denom<=1e-24:
            rho,gamma=1.,1.
        else:
            rho=max(-1.,min(1.,dot_sum/(denom+1e-12)))
            mg,rc=cfg['min_gamma'],cfg['ref_cos']
            u=min(max(rho/rc,0.),1.)
            b2=float(self.momentum)*float(self.momentum)
            if has_muon and cfg.get('nesterov_compensate',True) and 0.<b2<1.:
                w_min=(b2*mg)/(1.-b2+b2*mg)
                w_target=w_min+(b2-w_min)*u
                gamma=((1.-b2)/b2)*(w_target/max(1.-w_target,1e-12))
                gamma=min(1.,max(mg,gamma))
            else:
                gamma=mg+(1.-mg)*u
        gamma_muon=gamma if has_muon else 1.
        gamma_adam=gamma if (not has_muon or cfg.get('damp_adam_m',False)) else 1.
        self.damp_momentum(gamma_muon,gamma_adam)
        self.last_hotswap_alignment={
            'rho':float(rho),'gamma':float(gamma),
            'gamma_muon':float(gamma_muon),'gamma_adam_m':float(gamma_adam),
        }
        print(
            f'[HotSwap Alignment] cos(G_new, M_old)={rho:+.4f} -> damped '
            f'gamma_muon={gamma_muon:.4f}, gamma_adam_m={gamma_adam:.4f} (v & mantissa preserved)',
            flush=True,
        )
        return self.last_hotswap_alignment

    def step(self,lr=None):
        if not self.accumulated:return {'updated':False,'grad_norm':0.}
        if self.distributed:self.distributed.gradients(self)
        e=self.e;requested_lr=lr;lr=self.lr if lr is None else lr
        mark=e.backend.mark()
        cleared=set()
        bulk=(self.multi_tensor is not None and len(self.present)==len(self.parameters)
              and not self.param_options and not self.scheduler
              and self.adam_embed_lr_scale==1.
              and self.moe_routed_lr_scale==1.
              and len({self.state[p]['step'] for p in self.parameters})==1)
        with e.no_grad():
            divisor=1./(self.scale*self.accumulated)
            # Scalar transfer for overflow/clip decisions; gradients stay on device.
            squares=(self.multi_tensor.squared_norm(divisor) if bulk else
                     e.squared_norm((self.gradients[p] for p in self.parameters if p in self.present),divisor))
            norm=math.sqrt(max(e.item(squares),0.)) if self.present else 0.
            if not math.isfinite(norm):
                if self.loss_scaling:self.scale=self.scale*self.backoff_factor;self.good_steps=0
                self.zero_grad();e.backend.release_since(mark)
                return {'updated':False,'grad_norm':norm,'loss_scale':self.scale}
            scale=divisor*min(1.,self.grad_clip/(norm+1.e-6)) if self.grad_clip>0 else divisor
            if self._pending_alignment_damp is not None:
                self._apply_pending_alignment_damp(scale)
            for parameter in self.present:
                if hasattr(parameter.data,'quant_scale_valid'):parameter.data.quant_scale_valid=False
            if self.muon_plan:
                if self.param_options or self.scheduler:
                    raise ValueError('split-weight Muon does not accept legacy per-parameter optimizer recipes')
                self.muon_plan.step([p for p in self.parameters if p in self.present and 'mantissa' in self.state[p]],lr,scale)
            if bulk:
                t=self.state[self.parameters[0]]['step']+1
                self.multi_tensor.update(self,lr,scale,step=t)
                for p in self.multi_tensor.gpu_params:self.state[p]['step']=t
                cleared.update(self.multi_tensor.gpu_params)
            for p in self.parameters:
                if bulk:break
                if p not in self.present:continue
                if 'mantissa' in self.state[p] or p in self.cpu_offload:continue
                local=e.backend.mark();state=self.state[p];state['step']+=1;t=state['step']
                grad=self.gradients[p]
                options=self.param_options.get(p.name,{})
                decay=self._param_weight_decay(p,options) if 'm' in state else options.get('weight_decay',self.weight_decay)
                rate_lr=options.get('lr',lr) if requested_lr is None else lr
                if self.scheduler:
                    rate_lr=self.scheduler['_last_lr'][options.get('group',0)]
                local_scale=-scale if options.get('maximize',False) else scale
                if 'm' in state:
                    eff_lr=rate_lr*self._param_adam_lr_scale(p)
                    b1,b2=options.get('betas',self.betas)
                    args=(p.data,grad.data,state['m'].data,state['v'].data)+tuple(Scalar(v) for v in (eff_lr,decay,b1,b2,1.-b1**t,1.-b2**t,options.get('eps',self.eps),local_scale))
                    e.backend.launch(adamw_update,(triton.cdiv(p.size,256),),args,N=p.size)
                    cleared.add(p)
                elif self.kind=='adafactor':
                    w=p.cast('fp32')
                    g=grad*local_scale;square=g*g;rate=t**options.get('beta2_decay',-.8)
                    eps1,eps2=options.get('eps',(None,1.e-3))
                    if eps1 is None:eps1={'fp32':2**-23,'fp16':2**-10,'bf16':2**-7}[p.dtype]
                    if 'row' in state:
                        row,col=state['row'],state['col']
                        e.copy(row,row*(1.-rate)+square.mean(-1,True)*rate)
                        e.copy(col,col*(1.-rate)+square.mean(-2,True)*rate)
                        variance=row*col/e.binary(row.mean(-2,True),eps1,'max')
                    else:
                        variance=state['variance'];e.copy(variance,variance*(1.-rate)+square*rate)
                    update=g*e.binary(variance,eps1*eps1,'max').rsqrt()
                    denom=e.binary((update*update).mean().sqrt()/options.get('d',1.),1.,'max')
                    alpha=e.binary((w*w).mean().sqrt(),eps2,'max')*min(rate_lr,t**-.5)
                    e.copy(p,w*(1.-rate_lr*decay)-update*alpha/denom)
                else:
                    w=p.cast('fp32')
                    g=grad*local_scale;buf=state['momentum']
                    momentum=options.get('momentum',self.momentum)
                    nesterov=options.get('nesterov',True)
                    native_muon=options.get('variant')=='torch_muon'
                    if native_muon:
                        e.copy(buf,buf*momentum+g*(1.-momentum))
                        g=g*(1.-momentum)+buf*momentum if nesterov else buf
                        g=g.cast('bf16')
                    elif momentum:
                        e.copy(buf,buf*momentum+g)
                        g=g+buf*momentum if nesterov else buf
                    transpose=g.shape[0]>g.shape[1]
                    z=g.T if transpose else g
                    norm=(z.cast('fp32')*z.cast('fp32')).sum().sqrt()
                    if native_muon:
                        # torch.optim.Muon normalizes and iterates in BF16.
                        norm=e.binary(norm.cast('bf16'),options.get('eps',1.e-7),'max')
                        z=(z/norm).cast('bf16')
                    else:z=z/(norm+1.e-7)
                    ca,cb,cc=options.get('ns_coefficients',(3.4445,-4.775,2.0315))
                    for _ in range(options.get('ns_steps',self.ns_steps)):
                        a=z@z.T
                        if native_muon:
                            # addmm scales/sums in FP32 before the output BF16 cast.
                            b=(a.cast('fp32')*cb+(a.cast('fp32')@a.cast('fp32'))*cc).cast('bf16')
                            z=(z.cast('fp32')*ca+(b.cast('fp32')@z.cast('fp32'))).cast('bf16')
                        else:
                            b=a*cb+a@a*cc;z=z*ca+b@z
                    if transpose:z=z.T
                    if native_muon:
                        adjust=options.get('adjust_lr_fn')
                        factor=.2*math.sqrt(max(p.shape)) if adjust=='match_rms_adamw' else math.sqrt(max(1.,p.shape[0]/p.shape[1]))
                        e.copy(p,w*(1.-rate_lr*decay)-z.cast('fp32')*(rate_lr*factor))
                    else:
                        factor=1. if options.get('orthogonalize_scale','weight_decay')=='lr' else decay
                        e.copy(p,(w-z*(rate_lr*factor))*(1.-rate_lr*decay))
                e.backend.release_since(local)
            for p in self.parameters:
                if p not in self.cpu_offload or p not in self.present:continue
                state=self.state[p];state['step']+=1;t=state['step']
                options=self.param_options.get(p.name,{})
                decay=self._param_weight_decay(p,options)
                rate_lr=options.get('lr',lr) if requested_lr is None else lr
                if self.scheduler:
                    rate_lr=self.scheduler['_last_lr'][options.get('group',0)]
                local_scale=-scale if options.get('maximize',False) else scale
                b1,b2=options.get('betas',self.betas)
                eps=options.get('eps',self.eps)
                bc1,bc2=np.float32(1.-b1**t),np.float32(1.-b2**t)
                g=e.numpy(self.gradients[p]).astype(np.float32,copy=False)*np.float32(local_scale)
                m,v=state['m'],state['v']
                m*=np.float32(b1);m+=np.float32(1.-b1)*g
                v*=np.float32(b2);v+=np.float32(1.-b2)*(g*g)
                master=state.get('master')
                if master is None:master=e.numpy(p).astype(np.float32,copy=True)
                eff_lr=rate_lr*self._param_adam_lr_scale(p)
                master*=np.float32(1.-eff_lr*decay)
                master-=np.float32(eff_lr)*(m/bc1)/(np.sqrt(v/bc2)+np.float32(eps))
                upload_parameter(e,p,master)
                if hasattr(p.data,'quant_scale_valid'):p.data.quant_scale_valid=False
                grad=self.gradients[p]
                e.backend.launch(tk.fill,(triton.cdiv(grad.size,256),),(grad.data,Scalar(0.)),N=grad.size)
                cleared.add(p)
            self.updates+=1;self.good_steps+=1
            if self.loss_scaling and self.good_steps%self.growth_interval==0:self.scale*=self.growth_factor
            if self.scheduler:
                sched=self.scheduler;sched['last_epoch']+=1
                sched['_step_count']=sched.get('_step_count',0)+1
                sched['_last_lr']=[sched['eta_min']+(base-sched['eta_min'])*(1.+math.cos(math.pi*sched['last_epoch']/sched['T_max']))/2. for base in sched['base_lrs']]
                for options in self.param_options.values():options['lr']=sched['_last_lr'][options.get('group',0)]
            self.zero_grad(already_cleared=cleared)
        e.backend.release_since(mark)
        return {'updated':True,'grad_norm':norm,'loss_scale':self.scale}

    def metadata(self):
        return {k:getattr(self,k) for k in ('kind','lr','weight_decay','grad_clip','betas','eps','momentum','ns_steps','scale','loss_scaling','good_steps','updates','accumulated','growth_factor','backoff_factor','growth_interval','param_options','scheduler','muon_mantissa','muon_momentum_dtype','adam_embed_lr_scale','moe_routed_lr_scale')}


def cosine_lr(step,total,maximum):
    return maximum*(.1+.45*(1.+math.cos(math.pi*min(step/max(total,1),1.))))


def scheduled_lr(step,total,maximum,schedule='cosine',min_ratio=.1,decay_k=.4,warmup_ratio=0.,init_ratio=.1):
    if not 0.<=min_ratio<=1.:raise ValueError('lr_min_ratio must be in [0, 1]')
    if not 0.<=warmup_ratio<1.:raise ValueError('lr_warmup_ratio must be in [0, 1)')
    if not 0.<=init_ratio<=1.:raise ValueError('lr_init_ratio must be in [0, 1]')
    u=min(max(step/max(total,1),0.),1.)
    if warmup_ratio>0. and u<warmup_ratio:
        return float(maximum)*(init_ratio+(1.-init_ratio)*(u/warmup_ratio))
    if schedule=='constant':return float(maximum)
    u_decay=(u-warmup_ratio)/(1.-warmup_ratio) if warmup_ratio>0. else u
    if schedule=='cosine':
        if min_ratio==.1 and warmup_ratio==0.:return cosine_lr(step,total,maximum)
        factor=.5*(1.+math.cos(math.pi*u_decay))
    elif schedule=='linear':
        factor=1.-u_decay
    elif schedule=='sqrt':
        factor=1.-math.sqrt(u_decay)
    elif schedule=='reciprocal':
        if decay_k<=0.:raise ValueError('lr_decay_k must be positive')
        factor=decay_k*(1.-u_decay)/(u_decay+decay_k)
    else:
        raise ValueError('unknown lr_schedule: '+str(schedule))
    return float(maximum)*(min_ratio+(1.-min_ratio)*factor)
