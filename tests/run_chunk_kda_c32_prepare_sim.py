"""One real S0 service launch, simulator safe: no D2H/precision/reductions."""
import ctypes as c,sys
import torch
import torch_npu
torch.npu.set_device(0);heads=4;steps=1
shape=(32*steps,heads,128)
inputs=[torch.ones(shape,dtype=torch.bfloat16).npu(),torch.ones(shape,dtype=torch.bfloat16).npu(),
        torch.zeros(shape).npu(),torch.ones((32*steps,heads)).npu(),torch.zeros(heads).npu(),torch.full((heads,128),-3.).npu()]
records=torch.empty(steps*heads*180*1024,dtype=torch.uint8,device='npu')
norms=torch.empty(steps*heads*8192,device='npu');metadata=torch.empty(steps*heads*512,device='npu')
tiling=torch.tensor([steps,heads],dtype=torch.uint64).view(torch.uint8).npu()
lib=c.CDLL(sys.argv[1]);lib.replay_load.argtypes=[c.c_char_p,c.c_char_p,c.POINTER(c.c_void_p),c.POINTER(c.c_void_p)]
lib.replay_launch_sync.argtypes=[c.c_void_p,c.c_uint32,c.c_void_p,c.POINTER(c.c_void_p)]
binary,fn=c.c_void_p(),c.c_void_p();assert lib.replay_load(sys.argv[2].encode(),sys.argv[3].encode(),c.byref(binary),c.byref(fn))==0
acl=c.CDLL('libascendcl.so');sync=c.c_void_p();acl.aclrtGetHardwareSyncAddr.argtypes=[c.POINTER(c.c_void_p)]
assert acl.aclrtGetHardwareSyncAddr(c.byref(sync))==0
argv=(c.c_void_p*14)(*[x.data_ptr() for x in inputs],records.data_ptr(),norms.data_ptr(),metadata.data_ptr(),0,0,tiling.data_ptr(),0,sync.value)
torch.npu.synchronize();assert lib.replay_launch_sync(fn,1,torch.npu.current_stream().npu_stream,argv)==0
torch.npu.synchronize();print('DONE one S0 service component,4 jobs/2perlane,no host reads',flush=True)
