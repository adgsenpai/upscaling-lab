"""Scalar bounded temporal fusion and deterministic synthetic sequence benchmark."""
import math
import random

def fuse(s, h, confidence=1., alpha=.8, sigma=.1):
    if not (0 <= alpha < 1 and 0 <= confidence <= 1 and sigma > 0):
        raise ValueError("invalid fusion parameters")
    d = h-s
    return s + alpha*confidence*d*math.exp(-.5*(d/sigma)**2)

def warp(frame, dx, dy):
    """Backward translation, bilinear sampling; return samples and validity."""
    n,m=len(frame),len(frame[0])
    out=[]; valid=[]
    for y in range(n):
        row=[]; mask=[]
        for x in range(m):
            u,v=x+dx,y+dy
            ok=0<=u<=m-1 and 0<=v<=n-1
            u=max(0,min(m-1,u)); v=max(0,min(n-1,v))
            i,j=math.floor(u),math.floor(v)
            a,b=u-i,v-j
            k,l=min(i+1,m-1),min(j+1,n-1)
            row.append((1-b)*((1-a)*frame[j][i]+a*frame[j][k])+b*((1-a)*frame[l][i]+a*frame[l][k]))
            mask.append(ok)
        out.append(row); valid.append(mask)
    return out,valid

def benchmark():
    results={}
    for scenario in ('static','translation','wrong_motion','scene_cut','subtle_cut'):
        rng=random.Random(42)
        errors={k:0. for k in ('current','ema','btf','btf_reset')}
        histories={}; count=0
        for t in range(20):
            shift=t if scenario in ('translation','wrong_motion') else 0
            truth=[[.3+.18*math.sin((x-shift)*.4)+.1*math.cos(y*.3) for x in range(32)] for y in range(24)]
            if t>=10 and scenario in ('scene_cut','subtle_cut'):
                truth=[[1-v if scenario=='scene_cut' else v+.06 for v in row] for row in truth]
            current=[[max(0,min(1,v+rng.gauss(0,.04))) for v in row] for row in truth]
            for name in errors:
                output=current
                if t and name!='current':
                    dx=-1 if scenario=='translation' else 0
                    h,valid=warp(histories[name],dx,0)
                    output=[[ (s if not valid[y][x] or (name=='btf_reset' and t==10 and scenario in ('scene_cut','subtle_cut')) else
                        (.2*s+.8*h[y][x] if name=='ema' else fuse(s,h[y][x])))
                        for x,s in enumerate(row)] for y,row in enumerate(current)]
                histories[name]=output
                errors[name]+=sum((v-truth[y][x])**2 for y,row in enumerate(output) for x,v in enumerate(row))
            count+=24*32
        results[scenario]={k:v/count for k,v in errors.items()}
    return results

if __name__=='__main__':
    import json
    print(json.dumps(benchmark(),indent=2))
