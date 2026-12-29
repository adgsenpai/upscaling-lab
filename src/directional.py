"""Bounded diagonal blend at cell centers; scalar CPU reference."""
import math
from src.boundary import separable, corrected, linear

def center(a,b,c,d,eps=.01):
    if eps<=0: raise ValueError("eps must be positive")
    p,q=(a+d)/2,(b+c)/2
    u,v=abs(a-d),abs(b-c)
    # Confidence vanishes on equal directional differences.
    return ((v+eps)*p+(u+eps)*q)/(u+v+2*eps)

def reconstruct(image,eps=.01):
    out=separable(image,corrected)
    for j in range(len(image)-1):
        for i in range(len(image[0])-1):
            a,b=image[j][i:i+2]
            c,d=image[j+1][i:i+2]
            out[2*j+1][2*i+1]=center(a,b,c,d,eps)
    return out

def benchmark():
    cases={'plane':lambda x,y:.2+.3*x+.4*y,
           'bilinear_surface':lambda x,y:x*y,
           'smooth':lambda x,y:.5+.2*math.sin(8*x)+.2*math.cos(7*y)}
    for angle in (0,15,30,45,60,75,90,135):
        for offset in (-.03,.013,.04):
            cases[f'edge_{angle}_{offset}']=lambda x,y,a=math.radians(angle),o=offset:float((x-.5)*math.cos(a)+(y-.5)*math.sin(a)>o)
    results={}
    for name,f in cases.items():
        truth=[[f(i/32,j/32) for i in range(33)] for j in range(33)]
        low=[r[::2] for r in truth[::2]]
        results[name]={}
        for label,pred in [('bilinear',separable(low,linear)),('bar',separable(low,corrected)),('diagonal',reconstruct(low))]:
            results[name][label]=sum((a-b)**2 for r,s in zip(truth,pred) for a,b in zip(r,s))/1089
    return results
if __name__=='__main__':
    import json
    print(json.dumps(benchmark(),indent=2))

