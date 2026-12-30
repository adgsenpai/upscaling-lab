"""Score held-out outputs and study the network's arithmetic. analyse.py VISION_NET INPUTS SHIPPED_OUTPUTS CORRECTED_OUTPUTS"""
import json,sys
from pathlib import Path
import numpy as np
from PIL import Image
net,inp,out=sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3])
s=open(net).read();L=json.loads(s[s.index('= [')+2:s.rindex(';')])
W=[np.array(l['weight']) for l in L];B=[np.array(l['bias']) for l in L]
Y=np.array([.2126,.7152,.0722])
rgb=lambda p:np.asarray(Image.open(p).convert('RGB'),float)
q8=lambda x:np.round(np.clip(x,0,1)*255)/255
clip=lambda x:np.clip(x,0,1)
def forward(y,act):
    x=y[None]
    for w,b in zip(W,B):
        p=np.pad(x,((0,0),(1,1),(1,1)),mode='edge');n,m=y.shape
        taps=np.stack([p[:,j:j+n,i:i+m] for j in range(3) for i in range(3)],1)
        x=act(np.einsum('oit,ithw->ohw',w,taps)+b[:,None,None])
    n,m=y.shape;d=np.empty((2*n,2*m))
    for k in range(4): d[k//2::2,k%2::2]=x[k]-128/255
    return d
def bil(x,H,Wd):
    def ax(x,N):
        n=x.shape[0];a=(np.arange(N)+.5)*n/N-.5;i=np.floor(a).astype(int);f=(a-i).reshape(-1,1)
        g=lambda k:x[np.clip(k,0,n-1)]
        return (1-f)*g(i)+f*g(i+1)
    return ax(ax(x,H).T,Wd).T
def blur(x):
    r=5;h=np.exp(-.5*(np.arange(-r,r+1)/1.5)**2);h/=h.sum()
    for _ in range(2):
        z=np.pad(x,((0,0),(r,r)),mode='reflect');x=sum(h[k]*z[:,k:k+x.shape[1]] for k in range(2*r+1)).T
    return x
def ssim(a,b):
    ma,mb=blur(a),blur(b);va,vb,c=blur(a*a)-ma*ma,blur(b*b)-mb*mb,blur(a*b)-ma*mb
    return float((((2*ma*mb+1e-4)*(2*c+9e-4))/((ma*ma+mb*mb+1e-4)*(va+vb+9e-4))).mean())
def ext(x,f,r):
    for ax in (0,1): x=f(np.stack([np.roll(np.pad(x,r,mode='edge'),k,ax)[r:-r,r:-r] for k in range(-r,r+1)]),0)
    return x
def score(t,p):
    m=np.s_[8:-8,8:-8];lo,hi=ext(t,np.min,2),ext(t,np.max,2);near=(hi-lo>24/255)[m]
    over=(np.maximum(0,np.maximum(p-hi,lo-p))*255)[m]
    return [float(-10*np.log10(((t-p)[m]**2).mean())),ssim(t[m],p[m]),float(over[near].mean()) if near.any() else 0.]
FLOAT=float((forward(np.full((7,7),.5),clip)[6:8,6:8]*255).mean())
names=json.loads((inp/'names.json').read_text());res={};study=[]
for n in names:
    ref=rgb(inp/f'{n}_ref.png')@Y/255
    for src in (360,480,720):
        im=Image.open(inp/f'{n}_{src}.png').convert('RGB');r={}
        for k in ('native','finish','network','balanced'): r[k]=score(ref,rgb(out/f'{n}_{src}_{k}.png')@Y/255)
        for k in ('network','balanced'): r[k+'_dc']=score(ref,rgb(Path(sys.argv[4])/f'{n}_{src}_{k}.png')@Y/255)
        for k,f in (('bicubic',Image.BICUBIC),('lanczos3',Image.LANCZOS)): r[k]=score(ref,np.asarray(im.resize((1920,1080),f),float)@Y/255)
        y=np.asarray(im,float)@Y/255;a=forward(y,q8);b=forward(y,clip);base=bil(y,2*y.shape[0],2*y.shape[1])
        lo=np.repeat(np.repeat(ext(y,np.min,1),2,0),2,1);hi=np.repeat(np.repeat(ext(y,np.max,1),2,0),2,1)
        a=a-1/255;b=b-FLOAT/255;free=clip(base+a);bounded=np.clip(free,lo,hi)
        r['network_dc_float']=score(ref,bil(clip(base+b),1080,1920))
        r['network_dc_numpy']=score(ref,bil(free,1080,1920));r['network_dc_bounded']=score(ref,bil(bounded,1080,1920))
        study.append([abs(a-b).max(),np.sqrt(((a-b)**2).mean()),((free>hi+1e-9)|(free<lo-1e-9)).mean()])
        res[f'{n}|{src}']=r
rng=np.random.default_rng(0);summary={}
for src in (360,480,720,'all'):
    rows=[v for k,v in res.items() if src=='all' or k.endswith(f'|{src}')];summary[str(src)]={}
    for m in rows[0]:
        v=np.array([r[m] for r in rows]);d=v[:,0]-np.array([r['lanczos3'][0] for r in rows])
        if src=='all': d=d.reshape(-1,3).mean(1)
        bs=d[rng.integers(0,len(d),(10000,len(d)))].mean(1)
        summary[str(src)][m]={'psnr':v[:,0].mean(),'ssim':v[:,1].mean(),'halo':v[:,2].mean(),'delta_vs_lanczos3':d.mean(),'ci95':list(np.quantile(bs,[.025,.975])),'wins':int((d>0).sum()),'n':len(d)}
def spec(w):
    g=np.linspace(-np.pi,np.pi,129);t=[(k%3-1,k//3-1) for k in range(9)]
    return max(np.linalg.norm(w@np.array([np.exp(1j*(a*x+b*y)) for x,y in t]),2) for a in g for b in g)
flat=[ (forward(np.full((7,7),c/255),q8)[6:8,6:8]*255).ravel().tolist() for c in range(256)]
fl=[ (forward(np.full((7,7),c/255),clip)[6:8,6:8]*255).mean() for c in range(256)]
fo={k+t:sorted({tuple(v) for v in rgb(d/f'flat_{k}.png')[100:-100:50,100:-100:50].reshape(-1,3).tolist()}) for k in ('native','network','balanced') for t,d in (('',out),('_dc',Path(sys.argv[4])))}
json.dump({'summary':summary,'images':res,'arithmetic':{
 'inf_norm':[float(abs(w).sum((1,2)).max()) for w in W],'spectral_norm':[float(spec(w)) for w in W],
 'quantisation_max':float(max(s[0] for s in study)),'quantisation_rms':float(np.sqrt(np.mean([s[1]**2 for s in study]))),
 'outside_3x3_range':float(np.mean([s[2] for s in study])),
 'flat_8bit_levels':sorted({round(x,3) for r in flat for x in r}),'flat_float_mean_range':[float(min(fl)),float(max(fl))],'flat_100_shader':fo}},open(out/'summary.json','w'),indent=1)
d=json.load(open(out/'summary.json'))
for k,t in d['summary'].items():
    for m,v in t.items(): print(k,'%-16s %.2f %.4f halo %.3f  %+.2f [%+.2f,%+.2f] %d/%d'%(m,v['psnr'],v['ssim'],v['halo'],v['delta_vs_lanczos3'],*v['ci95'],v['wins'],v['n']))
print(json.dumps(d['arithmetic'],indent=1))
