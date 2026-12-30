"""Bounded regularized visibility fusion; synthetic oracle-motion benchmark."""
import math
from src.temporal import warp

def blend(a,b,f,t,v0,v1,eps=.05):
    if not all(0<=x<=1 for x in (a,b,f,t,v0,v1)) or not math.isfinite(eps) or eps<=0:
        raise ValueError("invalid normalized input")
    w,z=(1-t)*v0,t*v1
    return (w*a+z*b+eps*f)/(w+z+eps)

def adaptive_blend(a,b,f,t,v0,v1,eps=.05):
    """Confidence-dependent fallback; normalized scalar inputs."""
    if not all(0<=x<=1 for x in (a,b,f,t,v0,v1)) or not 0<eps<=.5:
        raise ValueError("invalid normalized input or epsilon")
    w,z=(1-t)*v0,t*v1
    s=w+z
    r=eps*(1-s)**2
    return (w*a+z*b+r*f)/(s+r)

def benchmark():
    out={}
    for scenario in ('correct','wrong','one_hidden','both_hidden'):
        errors=dict(crossfade=0.,motion=0.,regularized=0.,adaptive=0.)
        n=0
        for t in (.25,.5,.75):
            def signal(x,y,s): return .5+.3*math.sin(.4*(x-s))+.1*math.cos(.3*y)
            x0=[[signal(x,y,0) for x in range(40)] for y in range(24)]
            x1=[[signal(x,y,4) for x in range(40)] for y in range(24)]
            d=0 if scenario=='wrong' else 4
            a,va=warp(x0,-t*d,0); b,vb=warp(x1,(1-t)*d,0)
            for y in range(24):
                for x in range(4,36):
                    f=(1-t)*x0[y][x]+t*x1[y][x]
                    p,q=float(va[y][x]),float(vb[y][x])
                    if scenario in ('one_hidden','both_hidden'): p=0
                    if scenario=='both_hidden': q=0
                    w,z=(1-t)*p,t*q
                    m=(w*a[y][x]+z*b[y][x])/(w+z) if w+z else f
                    truth=signal(x,y,4*t)
                    for k,r in zip(errors,(f,m,blend(a[y][x],b[y][x],f,t,p,q),adaptive_blend(a[y][x],b[y][x],f,t,p,q))):
                        errors[k]+=(r-truth)**2
                    n+=1
        out[scenario]={k:v/n for k,v in errors.items()}
    return out

if __name__=='__main__':
    import json
    print(json.dumps(benchmark(),indent=2))
