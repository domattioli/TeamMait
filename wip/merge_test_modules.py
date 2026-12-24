"""Union of two versions of a test module: header of the richer docstring, all imports, every top-level block once."""
import ast, sys
def parts(src):
    lines=src.splitlines(keepends=True); body=ast.parse(src).body
    doc=None; imps=[]; blocks=[]
    for n in body:
        start=min([n.lineno]+[d.lineno for d in getattr(n,'decorator_list',[])])
        text=''.join(lines[start-1:n.end_lineno]).rstrip('\n')
        if doc is None and isinstance(n,ast.Expr): doc=text; continue
        if isinstance(n,(ast.Import,ast.ImportFrom)): imps.append(text); continue
        name=n.name if hasattr(n,'name') else n.targets[0].id
        blocks.append((name,isinstance(n,ast.FunctionDef),text))
    return doc,imps,blocks
a=parts(open(sys.argv[1]).read()); b=parts(open(sys.argv[2]).read())
doc=max(a[0],b[0],key=len); imps=sorted(set(a[1]+b[1]),key=lambda s:(s.startswith('from'),s))
third=[i for i in imps if 'pytest' in i or 'numpy' in i]; std=[i for i in imps if i not in third]
blocks=list(a[2]); have={n:t for n,_,t in blocks}
for n,f,t in b[2]:
    if n in have: assert have[n]==t,('differs',n)
    else: blocks.append((n,f,t))
out=doc+'\n\n'+'\n'.join(std)+'\n'+('\n'+'\n'.join(third)+'\n' if third else '')
prev=None
consts=[x for x in blocks if not x[1]]; funcs=[x for x in blocks if x[1] and not x[0].startswith('test_')]; tests=[x for x in blocks if x[1] and x[0].startswith('test_')]
if consts: out+='\n'+'\n'.join(t for _,_,t in consts)+'\n'
for _,_,t in funcs+tests: out+='\n\n'+t+'\n'
open(sys.argv[3],'w').write(out)
