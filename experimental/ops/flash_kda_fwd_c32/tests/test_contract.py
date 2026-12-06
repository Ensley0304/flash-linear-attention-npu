"""CPU boundary/parity and packaging tests; they never initialize NPU."""
import ast
import importlib.util
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[4]
OP=Path(__file__).resolve().parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
contract=load('flash_c32_contract_cpu',ROOT/'experimental/_python/fla_npu_experimental/_flash_kda_c32_contract.py')

class ContractTest(unittest.TestCase):
    def test_public_signature_and_no_core_chunk_knob(self):
        tree=ast.parse((ROOT/'experimental/_python/fla_npu_experimental/_stable_experimental.py').read_text(encoding="utf-8"))
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='flash_kda_fwd_c32')
        self.assertEqual([a.arg for a in fn.args.args],['q','k','v','g','beta','scale'])
        names={a.arg for a in fn.args.args+fn.args.kwonlyargs}
        self.assertFalse(names.intersection({'chunk_size','chunkSize','requested_aic','active_aic'}))
        self.assertIsNone(fn.args.vararg);self.assertIsNone(fn.args.kwarg)

    def test_scalars_metadata_boundary_and_canonical(self):
        for value in (True,False,float('nan'),float('inf'),0.1):
            with self.assertRaises((TypeError,ValueError)):contract.scalar(value,'scale',128**-.5,fp32=True)
        for t in (1,31,32,33,8191,8192,8193,16384,16385,131071,131072):
            for h in (4,8):
                contract.metadata(t,h,None,None);contract.metadata(t,h,[0,t],None)
        contract.metadata(160,4,[0,32,64,160],[0,0,1,0,2,0,2,1,2,2])
        for cu in ([],[0,0,160],[0,80,160],[0,64,128,160],[0,32,64,96,160]):
            with self.assertRaises(ValueError):contract.metadata(160,4,cu,None)
        with self.assertRaises(ValueError):contract.metadata(160,4,None,[])
        with self.assertRaises(ValueError):contract.metadata(160,4,[0,32,64,160],[0,0])
        for values in ([True],[1.0],[2**63],[-2**63-1]):
            with self.assertRaises((TypeError,ValueError)):contract.sequence(values,'cu')

    def test_manifest_one_public_op_and_c_abi(self):
        mod=load('flash_manifest_test',ROOT/'experimental/scripts/experimental_manifest.py')
        with tempfile.TemporaryDirectory() as tmp:
            names=Path(tmp)/'names';names.write_text('flash_kda_fwd_c32\n')
            data=mod.create_manifest(ROOT,names,names,'ascend910_93','arch22')
        self.assertEqual(len(data['operators']),1)
        op=data['operators'][0]
        self.assertEqual(op['op_type'],'FlashKdaFwdC32')
        self.assertEqual(set(op['aclnn_symbols']),{'aclnnFlashKdaFwdC32GetWorkspaceSize','aclnnFlashKdaFwdC32'})
        checker=load('flash_abi_test',ROOT/'torch_custom/fla_npu/tools/op_abi_validate.py')
        calls=checker.adapter_calls(OP/'adapter');headers=checker.parse_headers(OP/'op_host/op_api',set(calls))
        self.assertEqual(set(calls),{'aclnnFlashKdaFwdC32'})
        for symbol,(_,kinds) in calls.items():self.assertFalse(checker.compare(headers[symbol],kinds))

    @unittest.skipUnless(shutil.which('g++'),'requires C++ compiler')
    def test_shared_cpp_python_contract_parity(self):
        source=r"""
#include "experimental/ops/flash_kda_fwd_c32/op_host/flash_kda_fwd_c32_contract.h"
#include <iostream>
#include <vector>
#include <cassert>
int main() {
 for(long t=1;t<=131072;++t)for(long h:{4,8}) {
  auto v=FlashKdaC32Plan::Select(t,h,nullptr,0);assert(v!=FlashKdaC32Plan::Variant::None);
  FlashKdaC32Plan::Config c{};assert(FlashKdaC32Plan::MakeConfig(v,t,h,nullptr,0,c));
  assert(c.chunks==uint64_t((t+31)/32));assert(c.cu[0]==0 && c.cu[1]==t);
 }
 long t,h;int n,m,present;
 while(std::cin>>t>>h>>n) {
  std::vector<int64_t> cu(n);for(auto& x:cu)std::cin>>x;
  std::cin>>present>>m;std::vector<int64_t> ci(m);for(auto& x:ci)std::cin>>x;
  FlashKdaC32Contract::Variant v;
  auto e=FlashKdaC32Contract::Metadata(t,h,n?cu.data():nullptr,n,present?ci.data():nullptr,m,present,v);
  std::cout<<int(e)<<" "<<int(v)<<"\n";
 }
}
"""
        cases=[]
        for h in (4,8):
            for t in (0,1,31,32,33,8192,16384,16385,131072,131073):
                cases.extend([(t,h,None,None),(t,h,[0,t],None)])
        rng=random.Random(508)
        for _ in range(500):
            t=rng.randint(3,131072);a,b=sorted(rng.sample(range(1,t),2));cu=[0,a,b,t]
            cases.append((t,4,cu,None))
            ci=[x for s,(lo,hi) in enumerate(zip(cu,cu[1:])) for j in range((hi-lo+31)//32) for x in (s,j)]
            cases.extend([(t,8,cu,ci),(t,8,cu,ci[:-1])])
        # A missing cu and empty indices remains an explicit unsupported request.
        cases.append((32,4,None,[]))
        # Empty explicit cu is rejected by all entry validators before this shared helper.
        lines=[];expected=[]
        for t,h,cu,ci in cases:
            lines.append(' '.join(map(str,[t,h,len(cu or []),*(cu or []),int(ci is not None),len(ci or []),*(ci or [])])))
            try:contract.metadata(t,h,cu,ci);expected.append(True)
            except ValueError:expected.append(False)
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/'contract.cpp';binary=Path(tmp)/'contract';src.write_text(source)
            subprocess.run(['g++','-std=c++17','-O2','-I'+str(ROOT),str(src),'-o',str(binary)],check=True)
            result=subprocess.run([str(binary)],input='\n'.join(lines)+'\n',text=True,capture_output=True,check=True)
        actual=[int(line.split()[0])==0 for line in result.stdout.splitlines()]
        self.assertEqual(len(actual),len(expected));self.assertEqual(actual,expected)

if __name__=='__main__':unittest.main()
