"""Experimental 1D reference operators; no claim of research novelty."""
import math

def adaptive_midpoint(a,b,c,d,k=4):
    linear=(b+c)/2
    cubic=(-a+9*b+9*c-d)/16
    rough=abs(a-2*b+c)+abs(b-2*c+d)
    w=1/(1+k*rough)
    return min(max(linear+w*(cubic-linear),min(b,c)),max(b,c))

def upscale(x,k=4):
    if len(x)<2: return list(x)
    out=[]
    for i in range(len(x)-1):
        out.extend([x[i],adaptive_midpoint(x[max(0,i-1)],x[i],x[i+1],x[min(len(x)-1,i+2)],k)])
    return out+[x[-1]]

def temporal_fusion(current,history,scale=.1):
    if scale<=0: raise ValueError("scale must be positive")
    if len(current)!=len(history): raise ValueError("shape mismatch")
    return [(a+math.exp(-abs(a-b)/scale)*b)/(1+math.exp(-abs(a-b)/scale)) for a,b in zip(current,history)]

def hdr_curve(x,H=4,gamma=2):
    if not 0<=x<=1 or H<1 or gamma<=1: raise ValueError("invalid parameters")
    return x+(H-1)*x**gamma

def mse(a,b):
    return sum((x-y)**2 for x,y in zip(a,b))/len(a)

def benchmark():
    import json
    results={}
    for name,f in [('sine',lambda x:.5+.4*math.sin(x)),('step',lambda x:float(x>=3)),('ramp',lambda x:x/6)]:
        truth=[f(i/16) for i in range(97)]
        low=truth[::2]
        baseline=[v for a,b in zip(low,low[1:]) for v in (a,(a+b)/2)]+[low[-1]]
        results[name]={'linear_mse':mse(truth,baseline),'adaptive_mse':mse(truth,upscale(low))}
    return results
if __name__=='__main__':
    import json
    print(json.dumps(benchmark(),indent=2))

