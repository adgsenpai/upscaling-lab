"""Periodic patch Laplacian gate, experimental CPU reference."""
import math
from src.hybrid import weight, benchmark as baseline
from src.boundary import separable, corrected
from src.directional import center

def energy(p):
    n,m=len(p),len(p[0])
    mean=sum(map(sum,p))/(n*m)
    var=sum((v-mean)**2 for row in p for v in row)
    lap=sum((p[(j-1)%n][i]+p[(j+1)%n][i]+p[j][(i-1)%m]+p[j][(i+1)%m]-4*p[j][i])**2 for j in range(n) for i in range(m))
    return lap/(64*var+1e-12)

def frequency(image,beta=3,tau=.1,energy_fn=energy):
    if beta<0: raise ValueError("negative beta")
    out=separable(image,corrected)
    n,m=len(image),len(image[0])
    for j in range(n-1):
        for i in range(m-1):
            a,b=image[j][i:i+2]; c,d=image[j+1][i:i+2]
            p=[[image[min(n-1,max(0,y))][min(m-1,max(0,x))] for x in range(i-1,i+3)] for y in range(j-1,j+3)]
            w=weight(a,b,c,d,tau)*math.exp(-beta*energy_fn(p))
            y,x=2*j+1,2*i+1
            out[y][x]=(1-w)*out[y][x]+w*center(a,b,c,d)
    return out

def benchmark(energy_fn=energy,prefix="fgr"):
    results=baseline()
    cases={'smooth':lambda x,y:.5+.2*math.sin(8*x)+.2*math.cos(7*y),
           'bilinear_surface':lambda x,y:x*y,
           'texture':lambda x,y:.5+.4*math.sin(15*math.pi*x)*math.cos(15*math.pi*y)}
    for angle in (0,15,30,45,60,75,90,135):
        for offset in (-.03,.013,.04):
            cases[f'edge_{angle}_{offset}']=lambda x,y,a=math.radians(angle),o=offset:float((x-.5)*math.cos(a)+(y-.5)*math.sin(a)>o)
    for name,f in cases.items():
        truth=[[f(i/32,j/32) for i in range(33)] for j in range(33)]
        low=[r[::2] for r in truth[::2]]
        for beta in (1,3,6):
            pred=frequency(low,beta,energy_fn=energy_fn)
            results[name][f'{prefix}_{beta}']=sum((a-b)**2 for r,s in zip(truth,pred) for a,b in zip(r,s))/1089
    return results
if __name__=='__main__':
    import json
    print(json.dumps(benchmark(),indent=2))
