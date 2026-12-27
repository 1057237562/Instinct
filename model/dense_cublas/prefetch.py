"""Two pinned host/device slots on a dedicated CUDA HtoD stream."""
import ctypes as ct
import numpy as np


class DevicePrefetch:
    def __init__(self,engine,batch_size,sequence_length,enabled=False,fields=2,dtypes=None):
        self.e,self.b,self.enabled=engine,engine.backend,enabled
        self.dtypes=tuple(dtypes) if dtypes is not None else ('i64',)*fields
        if len(self.dtypes)!=fields:raise ValueError('prefetch dtypes length differs from fields')
        self.slots=[]
        self._following=None
        if not enabled:return
        b=self.b;p=ct.c_void_p;u64=ct.c_uint64;size=ct.c_size_t
        self.alloc=b._bind('cuMemHostAlloc',[ct.POINTER(p),size,ct.c_uint])
        self.free=b._bind('cuMemFreeHost',[p])
        self.upload=b._bind('cuMemcpyHtoDAsync_v2',[u64,p,size,p])
        self.stream=b._make_stream(0)
        capacity=batch_size*sequence_length
        try:
            for _ in range(2):
                slot={'device':[],'host':[],'ready':b.create_event(),'consumed':b.create_event()}
                self.slots.append(slot)
                for dt in self.dtypes:
                    item_bytes=4 if dt=='fp32' else 8
                    ptr=p();self.alloc(ct.byref(ptr),capacity*item_bytes,0);slot['host'].append(ptr)
                    slot['device'].append(b.empty((capacity,),dt))
        except BaseException:self.close();raise
    def __enter__(self):return self
    def _stage(self,slot,batch):
        if not self.enabled:return batch
        # The training loop finishes a batch before reusing its slot. This event
        # also protects pinned bytes if a consumer stops before compute begins.
        if slot.get('used'):self.b._event_sync(slot['ready'])
        values=[]
        with self.b.on_stream(self.stream):
            if slot.get('computed'):self.b.wait_event(slot['consumed'])
            for array,host,device,dt in zip(batch,slot['host'],slot['device'],self.dtypes):
                np_dt=np.float32 if dt=='fp32' else np.int64
                array=np.ascontiguousarray(array,dtype=np_dt)
                if array.size>device.numel:raise ValueError('prefetch batch exceeds slot capacity')
                ct.memmove(host,array.ctypes.data,array.nbytes)
                self.upload(device.storage,host,array.nbytes,self.stream)
                from model.dense_triton.runtime import Tensor
                values.append(self.e.wrap(Tensor(array.shape,dt,device.storage,self.b)))
                if dt=='i64' and getattr(self.b,'native_attention',None) is not None:
                    values[-1].host_array=array
            self.b.record_event(slot['ready'])
        slot['used']=True
        return tuple(values)
    def drop_following(self):
        """Sync and discard the 1 lookahead batch so a hot-swap takes effect cleanly."""
        if not self.enabled or self._following is None:
            return None
        begin,batch,_device,index=self._following
        self._following=None
        slot=self.slots[index]
        if slot.get('used'):
            self.b._event_sync(slot['ready'])
        slot['used']=False
        slot['computed']=False
        return begin,batch
    def batches(self,source):
        if not self.enabled:
            for begin,batch in source:yield begin,batch,batch
            return
        source=iter(source)
        def stage(index):
            item=next(source,None)
            if item is None:return None
            begin,batch=item
            return begin,batch,self._stage(self.slots[index],batch),index
        current=stage(0)
        if current is None:return
        self._following=stage(1)
        try:
            while current is not None:
                begin,batch,device,index=current
                self.b.wait_event(self.slots[index]['ready'])
                yield begin,batch,device
                # Fence only reuse of this slot. The copy stream waits for its
                # readers while the CPU can queue the following microstep.
                self.b.record_event(self.slots[index]['consumed'])
                self.slots[index]['computed']=True
                if self._following is None:
                    other=1-index
                    current=stage(other)
                    self._following=stage(index) if current is not None else None
                else:
                    current=self._following
                    self._following=stage(index) if current is not None else None
        finally:
            self._following=None
    def close(self):
        self._following=None
        if self.enabled:
            self.b.synchronize()
            for slot in self.slots:
                for ptr in slot['host']:self.free(ptr)
            self.slots=[]
    def __exit__(self,*exc):self.close()
