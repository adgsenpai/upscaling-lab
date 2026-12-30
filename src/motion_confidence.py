"""Reference dense backward sampling and confidence ablation (standard library)."""
import math
import random
from src.temporal import fuse

def sample(a,x,y):
    if not (0 <= x <= len(a[0])-1 and 0 <= y <= len(a)-1):
        return None
    i,j=int(x),int(y)
    k,l=min(i+1,len(a[0])-1),min(j+1,len(a)-1)
    s,t=x-i,y-j
    return (1-t)*((1-s)*a[j][i]+s*a[j][k])+t*((1-s)*a[l][i]+s*a[l][k])

def confidence(u,v,photo,mode,eta=.08):
    q=sum((a+b)**2 for a,b in zip(u,v))/(.5+.01*sum(a*a+b*b for a,b in zip(u,v)))
    if mode=='hard': return float(q<1)
    if mode=='compact': return max(0,1-q)**2
    if mode=='gaussian': return math.exp(-q/2)
    if mode=='joint': return math.exp(-.5*(q+(photo/eta)**2))
    if mode=='btf': return 1.
    raise ValueError(mode)

def step(current,previous,history,ux,uy,vx,vy,mode):
    out=[]
    for y,row in enumerate(current):
        result=[]
        for x,s in enumerate(row):
            u=(ux[y][x],uy[y][x])
            a,b=x+u[0],y+u[1]
            h=sample(history,a,b)
            if h is None:
                result.append(s); continue
            v=(sample(vx,a,b),sample(vy,a,b))
            p=sample(previous,a,b)
            result.append(fuse(s,h,confidence(u,v,s-p,mode)))
        out.append(result)
    return out

def benchmark():
    modes=('current','btf','hard','gaussian','compact','joint')
    results={}
    for case in ('correct','inconsistent','consistent_wrong','illumination'):
        errors=dict.fromkeys(modes,0.)
        for seed in (42,43,44):
            rng=random.Random(seed)
            histories={}
            for t in range(12):
                truth=[[.4+.2*math.sin((x-t)*.55)+.08*math.cos(y*.4)+(.12 if case=='illumination' and t>=6 else 0) for x in range(24)] for y in range(16)]
                cur=[[min(1,max(0,s+rng.gauss(0,.04))) for s in row] for row in truth]
                def field(z): return [[z]*24 for _ in range(16)]
                u=field(0 if case in ('inconsistent','consistent_wrong') else -1)
                v=field(0 if case=='consistent_wrong' else 1)
                zero=field(0)
                for mode in modes:
                    out=cur if not t or mode=='current' else step(cur,prev,histories[mode],u,zero,v,zero,mode)
                    histories[mode]=out
                    errors[mode]+=sum((s-truth[y][x])**2 for y,row in enumerate(out) for x,s in enumerate(row))
                prev=cur
        results[case]={k:v/(3*12*24*16) for k,v in errors.items()}
    return results

if __name__=='__main__':
    import json
    print(json.dumps(benchmark(),indent=2))
