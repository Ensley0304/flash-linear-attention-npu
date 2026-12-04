"""One simulator-safe launch of the real slot component probe, no output reads.

This is a three-iteration matrix/slot probe, not the full recurrent operator.
It is used only for M/MTE1/FIX instruction order, never a full-kernel speedup.
"""
import ctypes as c
import sys
import torch
import torch_npu
torch.npu.set_device(0)
steps=int(sys.argv[3]) if len(sys.argv)>3 else 3;n=128
shapes=[(steps,32,128),(steps,32,128),(steps,128,n),(steps,32,128),
        (steps,32,32),(steps,32,n),(steps,32,32)]
inputs=[torch.ones(shape,dtype=torch.bfloat16).npu() for shape in shapes]
d=torch.empty((steps,32,n),device='npu');delta=torch.empty((steps,128,n),device='npu')
out=torch.empty((steps,32,n),dtype=torch.bfloat16,device='npu')
receipt=torch.empty(32,dtype=torch.int32,device='npu')
tiling=torch.tensor([steps],dtype=torch.uint64).view(torch.uint8).npu()
lib=c.CDLL(sys.argv[1]);binary,fn=c.c_void_p(),c.c_void_p()
lib.replay_load.argtypes=[c.c_char_p,c.c_char_p,c.POINTER(c.c_void_p),c.POINTER(c.c_void_p)]
lib.replay_launch_sync.argtypes=[c.c_void_p,c.c_uint32,c.c_void_p,c.POINTER(c.c_void_p)]
assert lib.replay_load(sys.argv[2].encode(),b'slots_probe_128_false_true',c.byref(binary),c.byref(fn))==0
acl=c.CDLL('libascendcl.so');sync=c.c_void_p();acl.aclrtGetHardwareSyncAddr.argtypes=[c.POINTER(c.c_void_p)]
assert acl.aclrtGetHardwareSyncAddr(c.byref(sync))==0
argv=(c.c_void_p*14)(*[x.data_ptr() for x in inputs],d.data_ptr(),delta.data_ptr(),out.data_ptr(),
    receipt.data_ptr(),tiling.data_ptr(),0,sync.value)
torch.npu.synchronize()
assert lib.replay_launch_sync(fn,1,torch.npu.current_stream().npu_stream,argv)==0
torch.npu.synchronize()
print('DONE single slot-probe launch; no host output inspection',flush=True)
