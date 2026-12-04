"""Revalidate every file in the previously strace-confirmed C64 manifest."""
import hashlib,json,sys
from pathlib import Path
source=Path(sys.argv[1]);manifest=json.loads(source.read_text());files={}
def visit(value):
    if isinstance(value,dict):
        for key,item in value.items():
            if key.startswith('/') and isinstance(item,str) and len(item)==64:files[key]=item
            else:visit(item)
    elif isinstance(value,list):
        for item in value:visit(item)
visit(manifest)
assert files
failures=[]
for name,expected in files.items():
    path=Path(name);actual=hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
    if actual!=expected:failures.append(dict(path=name,expected=expected,actual=actual))
report=dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    files_checked=len(files),failures=failures,unchanged=not failures)
Path(sys.argv[2]).write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report));assert not failures
