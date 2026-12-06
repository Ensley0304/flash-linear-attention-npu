"""Exact historical private FULL as a control beside an ordinary public DUT.

No input generation or mathematical preprocessing. The public DUT never calls
this shim. Allocations and the one poisoned correctness call are untimed.
"""
import ctypes as ct
import hashlib,json
from pathlib import Path
from selected_contract import tiling_words

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

class G5Control:
    def __init__(self,torch,build,case,device_inputs,raw_initial):
        self.torch=torch;self.build=Path(build).resolve();receipt_path=self.build/'selected-build.json'
        receipt=json.loads(receipt_path.read_text());assert not receipt.get('math_changed') and not receipt.get('family')
        assert receipt['baseline']=='f04af582e3dbf3c8b7f70ff913a67990cf4817f2'
        shim=self.build/receipt['shim']['file'];assert sha(shim)==receipt['shim']['sha256']
        self.lib=ct.CDLL(str(shim));self.lib.replay_load.argtypes=[ct.c_char_p,ct.c_char_p,ct.POINTER(ct.c_void_p),ct.POINTER(ct.c_void_p)]
        self.lib.replay_launch_sync.argtypes=[ct.c_void_p,ct.c_uint32,ct.c_void_p,ct.POINTER(ct.c_void_p)]
        item=next(x for x in receipt['objects'] if x['key']==case['key'] and x['mode']=='full')
        expected=case['entry'][:-5]+('_'+receipt['variant_tag'] if receipt.get('variant_tag') else '')+'_full'
        path=self.build/item['file'];assert item['entry']==expected and sha(path)==item['sha256']
        self.binary,self.function=ct.c_void_p(),ct.c_void_p()
        assert self.lib.replay_load(str(path).encode(),item['entry'].encode(),ct.byref(self.binary),ct.byref(self.function))==0
        acl=ct.CDLL('libascendcl.so');acl.aclrtGetHardwareSyncAddr.argtypes=[ct.POINTER(ct.c_void_p)]
        self.sync=ct.c_void_p();assert acl.aclrtGetHardwareSyncAddr(ct.byref(self.sync))==0
        words,cu,self.blocks,size=tiling_words(case,initial=False,export_state=False)
        shape=(1,case['tokens'],case['heads'],128)
        initial=raw_initial.npu();workspace=torch.empty(size,dtype=torch.uint8,device='npu')
        self.output=torch.empty(shape,dtype=torch.bfloat16,device='npu')
        final=torch.empty((len(cu)-1,case['heads'],128,128),dtype=torch.float32,device='npu')
        config=torch.tensor(words,dtype=torch.uint64).view(torch.uint8).npu()
        # Preserve the original unused-factor allocation; never fill it with factors.
        unused=torch.empty(case['tokens']//32*case['heads']*29*1024,dtype=torch.uint8,device='npu')
        self.tensors=[*device_inputs,initial,workspace,self.output,final,config,unused]
        self.args=(ct.c_void_p*14)(*[x.data_ptr() for x in self.tensors],self.sync.value)
        self.output.copy_(torch.full(shape,float('nan'),dtype=torch.bfloat16,device='cpu'))
        workspace.copy_(torch.full((size,),0x5a,dtype=torch.uint8,device='cpu'))
        torch.npu.synchronize()
        self.identity=dict(build=str(self.build),entry=item['entry'],object=str(path),object_sha256=item['sha256'],
            receipt_sha256=sha(receipt_path),shim=str(shim),shim_sha256=receipt['shim']['sha256'],
            blocks=self.blocks,mix_blocks=2*self.blocks,workspace_bytes=size,
            initial=False,export_state=False,hardware_sync_base=True,parameters=14,
            input_pointers_shared_with_public_DUT=True,unused_factors_precomputed=False)

    def launch(self):
        error=self.lib.replay_launch_sync(self.function,self.blocks,self.torch.npu.current_stream().npu_stream,self.args)
        assert error==0,('historical G5 FULL launch failed',error)
        self.torch.npu.synchronize()

    def actual(self):
        return self.output.cpu()
