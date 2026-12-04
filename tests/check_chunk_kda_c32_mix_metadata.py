"""Diagnostic only: direct-ACL MIX block mapping and bypass writes, no math."""
import ctypes as c
import json
import sys
import torch
import torch_npu
torch.npu.set_device(0)
lib=c.CDLL(sys.argv[1]);binary,fn=c.c_void_p(),c.c_void_p()
lib.replay_load.argtypes=[c.c_char_p,c.c_char_p,c.POINTER(c.c_void_p),c.POINTER(c.c_void_p)]
lib.replay_launch.argtypes=[c.c_void_p,c.c_uint32,c.c_void_p,c.POINTER(c.c_void_p)]
assert lib.replay_load(sys.argv[2].encode(),b'bulk_mix_metadata',c.byref(binary),c.byref(fn))==0
out=torch.zeros(16384,dtype=torch.int32,device='npu')
args=(c.c_void_p*13)(*[out.data_ptr()]*13)
if '--sync-base' in sys.argv:
    acl=c.CDLL('libascendcl.so');sync=c.c_void_p()
    acl.aclrtGetHardwareSyncAddr.argtypes=[c.POINTER(c.c_void_p)]
    assert acl.aclrtGetHardwareSyncAddr(c.byref(sync))==0
    args[0]=sync.value
torch.npu.synchronize()
assert lib.replay_launch(fn,2,torch.npu.current_stream().npu_stream,args)==0
torch.npu.synchronize();data=out.cpu().tolist()
print(json.dumps({core:[data[base+i:base+i+3] for i in range(0,40*32,32) if data[base+i]]
    for core,base in [('aic',0),('aiv',8192)]}),flush=True)
