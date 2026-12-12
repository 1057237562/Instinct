"""Optional native packed SDPA with bounded plans and compact saved LSE."""
from collections import OrderedDict
from functools import lru_cache
import ctypes as ct
import time
import numpy as np
import triton
import triton.language as tl
from .vendor_bridge import Sdpa


@lru_cache(maxsize=512)
def document_groups(lengths,size,quantum,maximum,penalty):
    """Contiguous partition minimizing padded tokens plus per-plan launch cost.

    The penalty is expressed in padded-token equivalents, not a measured time.
    Original document order and absolute ragged offsets are never changed.
    """
    if size<1 or penalty<0:raise ValueError('invalid attention grouping policy')
    n=len(lengths)
    if not penalty:
        return tuple((start,min(size,n-start)) for start in range(0,n,size))
    cost=[0]+[float('inf')]*n;previous=[0]*(n+1);groups=[0]*(n+1)
    for end in range(1,n+1):
        longest=0
        for start in range(end-1,max(-1,end-size-1),-1):
            longest=max(longest,lengths[start]);padded=min(maximum,((longest+quantum-1)//quantum)*quantum)
            candidate=cost[start]+(end-start)*padded+penalty
            if (candidate,groups[start]+1)<(cost[end],groups[end]):
                cost[end]=candidate;previous[end]=start;groups[end]=groups[start]+1
    result=[];end=n
    while end:
        start=previous[end];result.append((start,end-start));end=start
    return tuple(reversed(result))


@triton.jit
def stats_copy(PADDED,COMPACT,OFFSETS,LENGTHS,SEQ:tl.constexpr,HEADS:tl.constexpr,EXPAND:tl.constexpr,BLOCK:tl.constexpr=256):
    doc,head=tl.program_id(0),tl.program_id(1)
    i=tl.program_id(2)*BLOCK+tl.arange(0,BLOCK)
    start=tl.load(OFFSETS+doc)//HEADS
    length=tl.load(LENGTHS+doc)
    padded=(doc*HEADS+head)*SEQ+i
    compact=(start+i)*HEADS+head
    if EXPAND:
        value=tl.load(COMPACT+compact,i<length,0.)
        tl.store(PADDED+padded,value,i<SEQ)
    else:
        value=tl.load(PADDED+padded,i<length,0.)
        tl.store(COMPACT+compact,value,i<length)


class NativeAttention:
    def __init__(self,backend):
        self.b=backend;self.lib=Sdpa(shared_handles=getattr(backend,'attention_shared_handle',False))
        self.plans=OrderedDict();self.context=None
        self.forward_calls=self.backward_calls=0
        self.upload_slots=[];self.upload_index=0
        self.tuned={}
        self.group_cost=None
        self.group_cost_backward=None
        self.frost=None
        self.metrics=dict(plan_builds=0,plan_evictions=0,plan_build_seconds=0.,prepare_seconds=0.,max_workspace_bytes=0,workspace_fallbacks=0,
                          descriptor_padded_tokens=0,global_descriptor_padded_tokens=0,plan_tuning=[],
                          shared_handles=self.lib.shared_handles)

    def upload_metadata(self,arrays):
        if not getattr(self.b,'async_attention_metadata',False) or self.b._commands is not None:
            return [self.b.from_numpy(x) for x in arrays]
        from model.dense_triton.runtime import Tensor
        offsets=[];size=0
        for array in arrays:offsets.append(size);size+=triton.cdiv(array.nbytes,256)*256
        capacity=1024*1024
        if size>capacity:return [self.b.from_numpy(x) for x in arrays]
        if not self.upload_slots:
            ptr=ct.c_void_p
            alloc=self.b._bind('cuMemHostAlloc',[ct.POINTER(ptr),ct.c_size_t,ct.c_uint])
            self.free_host=self.b._bind('cuMemFreeHost',[ptr])
            self.upload_async=self.b._bind('cuMemcpyHtoDAsync_v2',[ct.c_uint64,ptr,ct.c_size_t,ptr])
            for _ in range(2):
                host=ptr();alloc(ct.byref(host),capacity,0)
                ready=self.b.create_event()
                self.b._pinned_events.add(ready)
                self.upload_slots.append(dict(host=host,ready=ready,used=False))
        slot=self.upload_slots[self.upload_index%2];self.upload_index+=1
        if slot['used']:self.b._event_sync(slot['ready'])
        for array,offset in zip(arrays,offsets):ct.memmove(slot['host'].value+offset,array.ctypes.data,array.nbytes)
        storage=self.b.empty((size//8,),'i64')
        self.upload_async(storage.storage,slot['host'],size,self.b.stream)
        self.b.record_event(slot['ready']);slot['used']=True
        return [Tensor(x.shape,'i64' if x.dtype==np.int64 else 'i32',storage.storage+offset,self.b)
                for x,offset in zip(arrays,offsets)]

    def prepare(self,shape,segments,heads,kv_heads,dim):
        self.b._check()  # Descriptor construction is also a CUDA operation.
        begin=time.perf_counter()
        self.context=None
        if shape[1]<getattr(self,'minimum_seq',0):return
        if segments is None:return
        ids=np.asarray(segments,np.int64)
        if ids.shape!=shape:raise ValueError('native attention host metadata shape mismatch')
        batch,seq=shape;starts=[];lengths=[]
        for row in range(batch):
            boundaries=np.r_[0,np.flatnonzero(ids[row,1:]!=ids[row,:-1])+1,seq]
            for start,end in zip(boundaries[:-1],boundaries[1:]):
                if ids[row,start]>=0:starts.append(row*seq+int(start));lengths.append(int(end-start))
        if not lengths:return
        # Keep descriptor geometry stable across similar document mixes. Padded
        # zero-length documents are deliberately not used by this first probe.
        quantum=getattr(self.b,'attention_plan_quantum',128)
        if quantum<128 or quantum%128:raise ValueError('attention plan quantum must be a positive multiple of 128')
        maximum=min(triton.cdiv(seq,128)*128,triton.cdiv(max(lengths),quantum)*quantum)
        if len(lengths)*maximum*heads*4>64*2**20:return
        local_lengths=(tuple(lengths),) if getattr(self.b,'attention_local_maxima',False) else ()
        geometry=(len(lengths),maximum,heads,kv_heads,dim,batch*seq,[])+local_lengths
        limit=getattr(self.b,'attention_workspace_limit_mib',1792)*2**20
        use_frost=self._frost_enabled(seq,len(lengths))
        min_frost_seq=getattr(self.b,'attention_frost_min_plan_seq',0)
        workspaces=[self.plan(chunk,False)[1] for chunk in self.chunks(geometry,False)]
        if use_frost:
            bwd_chunks=(self.chunks(geometry,True,max_docs=1)
                        if getattr(self.b,'attention_frost_documentwise',False)
                        else self.chunks(geometry,True))
            workspaces.extend(self.plan(chunk,True)[1] for chunk in bwd_chunks if chunk[1]<min_frost_seq)
        else:
            workspaces.extend(self.plan(chunk,True)[1] for chunk in self.chunks(geometry,True))
        if workspaces and max(workspaces)>limit:
            self.metrics['workspace_fallbacks']+=1
            self.metrics['prepare_seconds']+=time.perf_counter()-begin
            return
        offsets=np.asarray(starts+[batch*seq],np.int64)
        host_metadata=[offsets*width for width in (heads*dim,kv_heads*dim,heads)]+[np.asarray(lengths,np.int32)]
        metadata=self.upload_metadata(host_metadata)
        for tensor,array in zip(metadata,host_metadata):tensor.host_array=array
        self.context=(len(lengths),maximum,heads,kv_heads,dim,batch*seq,metadata)+local_lengths
        self.metrics['descriptor_padded_tokens']+=sum(chunk[0]*chunk[1] for chunk in self.chunks(geometry))
        self.metrics['global_descriptor_padded_tokens']+=len(lengths)*maximum
        self.metrics['prepare_seconds']+=time.perf_counter()-begin

    def chunks(self,context,backward=False,max_docs=None):
        from model.dense_triton.runtime import Tensor,ITEMSIZE
        docs,maximum,h,hk,d,total,metadata=context[:7]
        lengths=context[7] if len(context)>7 else ()
        size=max_docs or getattr(self.b,'attention_docs_per_plan',0) or docs
        if size<1:raise ValueError('attention documents per plan must be nonnegative')
        penalty=getattr(self.b,'attention_group_penalty',0)
        partition=document_groups(lengths,size,getattr(self.b,'attention_plan_quantum',128),maximum,penalty) if lengths else tuple((s,min(size,docs-s)) for s in range(0,docs,size))
        use_cost=not (backward and getattr(self.b,'attention_cost_model',False)=='forward')
        costs=(getattr(self,'group_cost_backward',None) if backward and getattr(self.b,'attention_cost_model',False)=='separate'
               else getattr(self,'group_cost',None))
        if use_cost and lengths and costs is not None and costs[0]==(h,hk,d,total):
            from .attention_cost import partition as timed_partition
            partition=timed_partition(lengths,size,getattr(self.b,'attention_plan_quantum',128),
                maximum,total,costs[1],partition)
        for start,count in partition:
            chunk_maximum=maximum
            if lengths and getattr(self.b,'attention_local_maxima',False):
                quantum=getattr(self.b,'attention_plan_quantum',128)
                chunk_maximum=min(maximum,triton.cdiv(max(lengths[start:start+count]),quantum)*quantum)
            views=[Tensor((count+(index<3),),x.dtype,x.storage+start*ITEMSIZE[x.dtype],self.b)
                   for index,x in enumerate(metadata)]
            for index,(view,source) in enumerate(zip(views,metadata)):
                if hasattr(source,'host_array'):view.host_array=source.host_array[start:start+count+(index<3)]
            # Preserve physical document order, offsets and total-token address
            # range. Only each contiguous group's padded length is reduced.
            yield count,chunk_maximum,h,hk,d,total,views

    def plan(self,context,backward):
        docs,maximum,h,hk,d,total,_=context[:7]
        key=(docs,maximum,h,hk,d,total,backward)
        if key not in self.plans:
            # Descriptors own runtime resources, but never retain GPU workspaces.
            if len(self.plans)>=getattr(self.b,'attention_plan_limit',32):
                self.b.synchronize()
                _,(old,_) = self.plans.popitem(last=False)
                self.lib.lib.sdpa_destroy(old);self.lib.plans.remove(old)
                self.tuned.pop(old.value,None)
                self.metrics['plan_evictions']+=1
            begin=time.perf_counter()
            tune=getattr(self.b,'attention_tune',False)
            try:
                self.plans[key]=self.lib.plan(docs,maximum,h,hk,d,backward,self.b.main_stream,total,
                    tune=tune,workspace_limit=getattr(self.b,'attention_tune_workspace_mib',512)*2**20)
            except RuntimeError as error:
                if not tune:raise
                # A tuning cap must never remove an otherwise supported model.
                # The existing total-workspace guard still decides fallback.
                self.plans[key]=self.lib.plan(docs,maximum,h,hk,d,backward,self.b.main_stream,total)
                self.tuned[self.plans[key][0].value]=-1
                self.metrics['plan_tuning'].append(dict(geometry=list(context[:6]),backward=backward,
                    selected=None,candidates=[],fallback_reason=str(error),seconds=time.perf_counter()-begin))
            self.metrics['plan_builds']+=1
            self.metrics['plan_build_seconds']+=time.perf_counter()-begin
            self.metrics['max_workspace_bytes']=max(self.metrics['max_workspace_bytes'],self.plans[key][1])
        self.plans.move_to_end(key)
        return self.plans[key]

    def _frost_enabled(self,seq,docs):
        return (getattr(self.b,'attention_frost_backward',False)
                and seq>=getattr(self.b,'attention_frost_min_seq',0)
                and docs<=getattr(self.b,'attention_frost_max_docs',2**30))

    def run(self,plan,buffers,workspace,context,backward):
        if getattr(self.b,'attention_tune',False) and plan.value not in self.tuned:
            begin=time.perf_counter();candidates=self.lib.candidates(plan)
            if not candidates:
                self.tuned[plan.value]=-1
                self.metrics['plan_tuning'].append(dict(geometry=list(context[:6]),backward=backward,
                    selected=None,candidates=[],fallback_reason='no cuDNN candidates within tune workspace limit',
                    seconds=time.perf_counter()-begin))
            else:
                # Only outputs/workspace are overwritten. Inputs and compact saved
                # LSE remain immutable; repeat executions are safe before capture.
                from .tuning import race
                def measure(candidate,repeats):
                    self.lib.select(plan,candidate['index'])
                    self.lib.run(plan,buffers,workspace)
                    return self.b.time_call(lambda:self.lib.run(plan,buffers,workspace),self.b.main_stream,repeats=repeats)
                best=race(candidates,measure,warmup_ms=100,drift_limit=.05,retries=1)
                self.lib.select(plan,best['index']);self.tuned[plan.value]=best['index']
                self.metrics['plan_tuning'].append(dict(geometry=list(context[:6]),backward=backward,
                    selected=best['index'],candidates=candidates,seconds=time.perf_counter()-begin))
        self.lib.run(plan,buffers,workspace)

    def warm_catalog(self,total,maximum,h,hk,d):
        """Prepare a bounded descriptor catalog before consuming training data.

        Zero synthetic operands are used only for timing/library initialization;
        no parameters, optimizer state or dataset cursor are touched.
        """
        quantum=getattr(self.b,'attention_plan_quantum',128)
        size=getattr(self.b,'attention_docs_per_plan',0)
        if not size or self.b._commands is not None:return
        geometries=[(docs,seq,h,hk,d,total) for docs in range(1,size+1)
                    for seq in range(quantum,maximum+1,quantum) if docs*seq<=total]
        warm_backward=not (
            getattr(self.b,'attention_frost_backward',False)
            and maximum>=getattr(self.b,'attention_frost_min_seq',0)
            and quantum>=getattr(self.b,'attention_frost_min_plan_seq',3072)
            and getattr(self.b,'attention_cost_model',False) not in (True,'separate')
        )
        if (2 if warm_backward else 1)*len(geometries)>getattr(self.b,'attention_plan_limit',32):return
        from .attention_cost import anchors,fit
        selected=anchors(geometries) if getattr(self.b,'attention_cost_model',False) else set()
        samples=[]
        begin=time.perf_counter();mark=self.b.mark()
        try:
            q,k,v,out,dy,dq,dk,dv=[self.b.empty((total,heads,d),'bf16',zero=True) for heads in (h,hk,hk,h,h,h,hk,hk)]
            for docs,seq,*_ in geometries:
                local=self.b.mark()
                starts=np.arange(docs+1,dtype=np.int64)*seq
                metadata=self.upload_metadata([starts*width for width in (h*d,hk*d,h)]
                    +[np.full(docs,seq,np.int32)])
                context=(docs,seq,h,hk,d,total,metadata)
                stats=self.b.empty((docs,h,seq),'fp32')
                elapsed=[]
                for backward in ((False,True) if warm_backward else (False,)):
                    plan,n=self.plan(context,backward)
                    work=self.b.empty((max(1,(n+3)//4),),'fp32')
                    self.run(plan,[q,k,v,out,stats,dy,dq,dk,dv,*metadata],work,context,backward)
                    if (docs,seq) in selected:
                        buffers=[q,k,v,out,stats,dy,dq,dk,dv,*metadata]
                        times=[self.b.time_call(lambda:self.lib.run(plan,buffers,work),self.b.main_stream,repeats=2) for _ in range(3)]
                        elapsed.append(float(np.median(times)))
                if elapsed:samples.append(dict(docs=docs,sequence=seq,
                    milliseconds=elapsed[0] if (not warm_backward or self.b.attention_cost_model in ('forward','separate')) else sum(elapsed),
                    forward_ms=elapsed[0],backward_ms=elapsed[1] if len(elapsed)>1 else None))
                if (getattr(self.b,'attention_frost_backward',False)
                    and maximum>=getattr(self.b,'attention_frost_min_seq',0)
                    and seq>=getattr(self.b,'attention_frost_min_plan_seq',3072)
                    and (not getattr(self.b,'attention_frost_documentwise',False) or docs==1)):
                    if self.frost is None:
                        from .frost_attention import FrostBackward
                        self.frost=FrostBackward(self.b)
                    # Compile only the bounded long-descriptor neighborhood;
                    # a new production batch must not pay kernel compilation.
                    self.frost.plan(docs,seq,h,hk,d)
                self.b.release_since(local)
            self.b.synchronize()
        finally:self.b.release_since(mark)
        self.metrics['catalog_warmup']=dict(geometries=len(geometries),seconds=time.perf_counter()-begin)
        if selected:
            coefficients=fit(samples)
            if coefficients is not None:self.group_cost=((h,hk,d,total),coefficients)
            backward_coefficients=None
            if self.b.attention_cost_model=='separate':
                backward_coefficients=fit([row|dict(milliseconds=row['backward_ms']) for row in samples])
                if backward_coefficients is not None:self.group_cost_backward=((h,hk,d,total),backward_coefficients)
            self.metrics['group_cost_model']=dict(samples=samples,coefficients=coefficients,
                backward_coefficients=backward_coefficients,
                enabled=coefficients is not None,target=self.b.attention_cost_model,
                scope='dense descriptor anchors; ragged performance validated separately')

    def attention(self,q,k,v,mask,dropout,seed,counter,cached,packed,fallback):
        # Bind metadata to the mask carried by this particular forward/replay,
        # rather than whichever model invocation most recently prepared a batch.
        context=getattr(mask,'native_attention_context',self.context)
        if not packed or context is None or q.dtype!='bf16' or dropout:
            return fallback(q,k,v,mask,dropout,seed,counter,cached,packed)
        docs,maximum,h,hk,d,total,metadata=context[:7]
        out,lse=cached if cached is not None else (self.b.empty(q.shape,q.dtype,zero=True),self.b.empty((total,h),'fp32',zero=True))
        if cached is None:
            self.forward_calls+=1
            for chunk in self.chunks(context):
                docs,maximum,h,hk,d,total,metadata=chunk
                plan,n=self.plan(chunk,False)
                mark=self.b.mark()
                stats=self.b.empty((docs,h,maximum),'fp32')
                work=self.b.empty((max(1,(n+3)//4),),'fp32')
                buffers=[q,k,v,out,stats,None,None,None,None,*metadata]
                self.b._submit('cudnn:attention_forward',lambda plan=plan,buffers=buffers,work=work,chunk=chunk:self.run(plan,buffers,work,chunk,False))
                self.b.launch(stats_copy,(docs,h,triton.cdiv(maximum,256)),(stats,lse,metadata[2],metadata[3]),SEQ=maximum,HEADS=h,EXPAND=False)
                self.b.release_since(mark)
        return out,(q,k,v,mask,out,lse,('native_sdpa',context),seed,counter)

    def backward(self,saved,dy,fallback):
        if not isinstance(saved[6],tuple) or saved[6][0]!='native_sdpa':return fallback(saved,dy)
        q,k,v,_,out,lse,(_,context),_,_=saved
        self.backward_calls+=1
        docs,maximum,h,hk,d,total,metadata=context[:7]
        dq,dk,dv=[self.b.empty(x.shape,x.dtype,zero=True) for x in (q,k,v)]
        use_frost=self._frost_enabled(q.shape[1],docs)
        documentwise=use_frost and getattr(self.b,'attention_frost_documentwise',False)
        groups=self.chunks(context,True,max_docs=1) if documentwise else self.chunks(context,True)
        for chunk in groups:
            docs,maximum,h,hk,d,total,metadata=chunk
            mark=self.b.mark()
            stats=self.b.empty((docs,h,maximum),'fp32')
            self.b.launch(stats_copy,(docs,h,triton.cdiv(maximum,256)),(stats,lse,metadata[2],metadata[3]),SEQ=maximum,HEADS=h,EXPAND=True)
            if use_frost and maximum>=getattr(self.b,'attention_frost_min_plan_seq',0):
                if self.frost is None:
                    from .frost_attention import FrostBackward
                    self.frost=FrostBackward(self.b)
                self.frost.run(q,k,v,out,dy,stats,metadata,dq,dk,dv,docs,maximum,h,hk,d)
                self.b.release_since(mark)
                continue
            plan,n=self.plan(chunk,True)
            work=self.b.empty((max(1,(n+3)//4),),'fp32')
            buffers=[q,k,v,out,stats,dy,dq,dk,dv,*metadata]
            self.b._submit('cudnn:attention_backward',lambda plan=plan,buffers=buffers,work=work,chunk=chunk:self.run(plan,buffers,work,chunk,True))
            self.b.release_since(mark)
        return dq,dk,dv

    def close(self):
        if self.upload_slots:
            self.b.synchronize()
            for slot in self.upload_slots:self.free_host(slot['host'])
            self.upload_slots=[]
        self.lib.close();self.plans.clear()
