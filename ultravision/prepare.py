"""Held-out inputs: Ubuntu wallpapers, 1080p references, streamed 360/480/720p stills."""
import json,re,subprocess,sys
from pathlib import Path
from PIL import Image
src,out=Path(sys.argv[1]),Path(sys.argv[2]);out.mkdir(exist_ok=True)
files={}
for p in sorted(src.iterdir()):
    files[re.sub(r"[-_](Very_Dark|Dark|Light|Dimmed|light|dark)(?=[_.])","",p.stem+".")]=p
names=[]
for k,p in files.items():
    n=re.sub(r'\W+','_',p.stem);im=Image.open(p).convert('RGB')
    w,h=im.size;c=min(w/16,h/9);cw,ch=int(16*c),int(9*c);x,y=(w-cw)//2,(h-ch)//2
    ref=im.crop((x,y,x+cw,y+ch)).resize((1920,1080),Image.LANCZOS);ref.save(out/f'{n}_ref.png')
    for s in (360,480,720):
        w2=s*16//9; w2+=w2%2
        ref.resize((w2,s),Image.BICUBIC).save(out/'s.png')
        ff=['ffmpeg','-y','-loglevel','error'];A=[] if len(sys.argv)>3 else ['-vf','scale=sws_flags=accurate_rnd+full_chroma_int+full_chroma_inp+bicubic']
        subprocess.run(ff+['-i',out/'s.png',*A,'-pix_fmt','yuv420p','-c:v','libx264','-threads','1','-preset','medium','-tune','animation','-crf','20',out/'c.mkv'],check=True)
        subprocess.run(ff+['-i',out/'c.mkv',*A,'-frames:v','1','-pix_fmt','rgb24',out/f'{n}_{s}.png'],check=True)
    names.append(n)
(out/'names.json').write_text(json.dumps(names));print(len(names))
Image.new('RGB',(640,360),(100,100,100)).save(out/'flat.png')
