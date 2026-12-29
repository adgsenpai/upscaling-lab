"""Bounded cell-center blend with a mixed-difference confidence gate."""
import math
from src.boundary import separable, corrected, linear
from src.directional import center, reconstruct

def weight(a,b,c,d,tau=.1):
    if tau<=0: raise ValueError("tau must be positive")
    r=abs(a-b-c+d)
    return r/(r+tau)

def hybrid(image,tau=.1):
    out=separable(image,corrected)
    for j in range(len(image)-1):
        for i in range(len(image[0])-1):
            a,b=image[j][i:i+2]; c,d=image[j+1][i:i+2]
            w=weight(a,b,c,d,tau)
            y,x=2*j+1,2*i+1
            out[y][x]=(1-w)*out[y][x]+w*center(a,b,c,d)
    return out

def benchmark():
    cases={'smooth':lambda x,y:.5+.2*math.sin(8*x)+.2*math.cos(7*y),
           'bilinear_surface':lambda x,y:x*y,
           'texture':lambda x,y:.5+.4*math.sin(15*math.pi*x)*math.cos(15*math.pi*y)}
    for angle in (0,15,30,45,60,75,90,135):
        for offset in (-.03,.013,.04):
            cases[f'edge_{angle}_{offset}']=lambda x,y,a=math.radians(angle),o=offset:float((x-.5)*math.cos(a)+(y-.5)*math.sin(a)>o)
    results={}
    for name,f in cases.items():
        truth=[[f(i/32,j/32) for i in range(33)] for j in range(33)]
        low=[r[::2] for r in truth[::2]]
        results[name]={}
        for label,pred in [('bilinear',separable(low,linear)),('bar',separable(low,corrected)),('ear',reconstruct(low)),('hybrid',hybrid(low))]:
            results[name][label]=sum((a-b)**2 for r,s in zip(truth,pred) for a,b in zip(r,s))/1089
    return results

if __name__=='__main__':
    import json
    print(json.dumps(benchmark(),indent=2))
