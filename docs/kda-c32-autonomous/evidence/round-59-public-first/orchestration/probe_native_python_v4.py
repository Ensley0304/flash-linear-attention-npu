import sys,importlib.util,json,os
print(json.dumps(dict(executable=sys.executable,prefix=sys.prefix,base_prefix=sys.base_prefix,path=sys.path,fla_spec=importlib.util.find_spec('fla_npu').origin,opp_env_module=str(getattr(sys.modules.get('fla_npu_opp_env'),'__file__',None)),pyhome=os.getenv('PYTHONHOME'),pypath=os.getenv('PYTHONPATH')),indent=2))
