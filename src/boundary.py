"""Boundary-corrected bounded midpoint reconstruction and separable 2D tests."""
import math
from src.math_engine import adaptive_midpoint, upscale

def corrected(x,k=4):
    if k<0: raise ValueError("negative curvature penalty")
    if len(x)<2: return list(x)
    z=[2*x[0]-x[1],*x,2*x[-1]-x[-2]]
    out=[]
    for i in range(len(x)-1):
        out.extend((x[i],adaptive_midpoint(*z[i:i+4],k)))
    return out+[x[-1]]

def linear(x):
    return [v for a,b in zip(x,x[1:]) for v in (a,(a+b)/2)]+list(x[-1:])

def separable(image,operator):
    if not image or not image[0] or any(len(r)!=len(image[0]) for r in image):
        raise ValueError("expected rectangular nonempty image")
    rows=[operator(r) for r in image]
    return list(map(list,zip(*(operator(c) for c in zip(*rows)))))

def benchmark():
    cases={
        "plane":lambda x,y:.2+.3*x+.4*y,
        "smooth":lambda x,y:.5+.2*math.sin(8*x)+.2*math.cos(7*y),
        "diagonal":lambda x,y:float(x+y>1),
        "checker":lambda x,y:float((int(8*x)+int(8*y))%2),
        "near_nyquist":lambda x,y:.5+.4*math.sin(15*math.pi*x)*math.cos(15*math.pi*y)}
    results={}
    for name,f in cases.items():
        truth=[[f(i/32,j/32) for i in range(33)] for j in range(33)]
        low=[r[::2] for r in truth[::2]]
        results[name]={}
        for label,op in [('bilinear',linear),('original',upscale),('corrected',corrected)]:
            pred=separable(low,op)
            results[name][label]=sum((a-b)**2 for r,s in zip(truth,pred) for a,b in zip(r,s))/1089
    return results

if __name__=='__main__':
    import json
    print(json.dumps(benchmark(),indent=2))

