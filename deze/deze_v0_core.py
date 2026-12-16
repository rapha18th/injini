import numpy as np
from scipy import signal
SR=16000; N=160000
KINDS=("tone","knock","band","level","speed")
CLASSES=("none","tone low","tone mid","tone high","knock slow","knock fast","band up","band down","level up","level down","speed up","speed down")
CENTRES=[round(1000*2**(i/3)) for i in range(-7,8)]          # 198 Hz to 5,040 Hz, third octaves

def draw(cls,rng,strength=None):
    """One change of class cls. strength in [0,1], 0 = faint, 1 = obvious."""
    u=float(rng.uniform()) if strength is None else strength
    k,_,d=cls.partition(" ")
    if k=="tone":
        lo,hi={"low":(200,800),"mid":(800,2500),"high":(2500,5600)}[d]
        return dict(k=k,d=d,v=float(np.exp(rng.uniform(np.log(lo),np.log(hi)))),g=-35+25*u)
    if k=="knock":
        return dict(k=k,d=d,v=float(rng.uniform(*{"slow":(4,10),"fast":(10,25)}[d])),g=0.5*12**u)
    if k=="band":  return dict(k=k,d=d,v=int(rng.choice(CENTRES)),g=2+8*u)
    if k=="level": return dict(k=k,d=d,v=None,g=4+8*u)
    return dict(k=k,d=d,v=None,g=2+8*u)                       # speed, percent

def say(ch):                                                  # canonical claim line
    if not ch: return "none"
    out=[]
    for c in sorted(ch,key=lambda c:KINDS.index(c["k"])):
        h=f"{c['k']} {c['d']}"
        out.append(h+{"tone":lambda:f" {c['v']:.0f}","knock":lambda:f" {c['v']:.1f}","band":lambda:f" {c['v']} {c['g']:.0f}",
                      "level":lambda:f" {c['g']:.0f}","speed":lambda:f" {c['g']:.1f}"}[c["k"]]())
    return "; ".join(out)

def parse(s):
    """Claims from text, or None if any part is malformed."""
    s=s.strip()
    if s=="none": return []
    out=[]
    for p in s.split(";"):
        w=p.split()
        if len(w)<3 or " ".join(w[:2]) not in CLASSES: return None
        try: n=[float(x) for x in w[2:]]
        except ValueError: return None
        k,d=w[:2]
        if len(n)!=(2 if k=="band" else 1) or not all(np.isfinite(n)): return None
        out.append(dict(k=k,d=d,v=n[0] if k in("tone","knock","band") else None,g=n[-1] if k in("band","level","speed") else None))
    return out

def hit(c,t):
    """Does claim c name true change t? Tolerances follow the verifier where it has one."""
    if c["k"]!=t["k"]: return False
    if c["k"]=="tone":  return abs(c["v"]/t["v"]-1)<=0.02
    if c["k"]=="knock": return abs(c["v"]/t["v"]-1)<=0.08
    if c["d"]!=t["d"]: return False
    if c["k"]=="band":  return abs(np.log2(c["v"]/t["v"]))<0.17 and abs(c["g"]-t["g"])<=max(1.5,.25*t["g"])
    if c["k"]=="level": return abs(c["g"]-t["g"])<=max(1.5,.25*t["g"])
    return abs(c["g"]-t["g"])<=1.5

def score(claims,truth):
    """(true positives, false positives, misses). A true change can be claimed once."""
    left=list(truth);tp=fp=0
    for c in claims or []:
        j=next((i for i,t in enumerate(left) if hit(c,t)),None)
        if j is None: fp+=1
        else: left.pop(j);tp+=1
    return tp,fp,len(left)

# ---- injector A trains, injector B tests. Same truth, different waveforms.
def inject(x,ch,rng,kit="A"):
    x=x.astype(np.float64);n=len(x);t=np.arange(n)/SR;rms=x.std()+1e-12
    for c in sorted(ch,key=lambda c:("speed","band","tone","knock","level").index(c["k"])):
        s=1 if c["d"]=="up" else -1
        if c["k"]=="speed":
            r=1+s*c["g"]/100
            if kit=="A":
                y=np.interp(np.arange(n)*r%(n-1),np.arange(n),x)
            else:
                q=signal.resample_poly(x,1000,int(round(1000*r)));y=np.resize(q,n)
            x=y
        elif c["k"]=="band":
            if kit=="A":
                X=np.fft.rfft(x);f=np.fft.rfftfreq(n,1/SR);X[(f>=c["v"]*2**(-1/6))&(f<c["v"]*2**(1/6))]*=10**(s*c["g"]/20);x=np.fft.irfft(X,n)
            else:                                             # RBJ peaking filter
                A=10**(s*c["g"]/40);w=2*np.pi*c["v"]/SR;al=np.sin(w)*np.sinh(np.log(2)/2*(1/2.2)*w/np.sin(w))
                b=[1+al*A,-2*np.cos(w),1-al*A];a=[1+al/A,-2*np.cos(w),1-al/A];x=signal.lfilter(np.array(b)/a[0],np.array(a)/a[0],x)
        elif c["k"]=="tone":
            a=10**(c["g"]/20)*rms*2**.5
            if kit=="A":
                ph=2*np.pi*c["v"]*t+rng.uniform(0,6.28);y=np.sin(ph)
                for h in (2,3):
                    if h*c["v"]<6800: y+=rng.uniform(0,.5)*np.sin(h*ph)
            else:                                             # wandering pitch, breathing level
                ph=2*np.pi*np.cumsum(c["v"]*(1+.003*np.sin(2*np.pi*.3*t+rng.uniform(0,6.28))))/SR
                y=np.sin(ph)*(1+.3*np.sin(2*np.pi*.7*t+rng.uniform(0,6.28)))
            x=x+a*y
        elif c["k"]=="knock":
            m=int(.02*SR);e=np.arange(m)/SR
            if kit=="A": b=np.exp(-e/.003)*np.sin(2*np.pi*rng.uniform(1500,6000)*e)
            else: b=signal.sosfilt(signal.butter(2,[1200,6500],btype="bandpass",fs=SR,output="sos"),rng.standard_normal(m)*np.exp(-e/.0015))
            b*=c["g"]*rms/np.abs(b).max();p=rng.uniform(0,1/c["v"])
            while p<n/SR-.03:
                i=int((p+rng.normal(0,.01/c["v"]))*SR)
                if 0<=i<n-m: x[i:i+m]+=b*rng.uniform(.7,1.3)
                p+=1/c["v"]
        else: x=x*10**(s*c["g"]/20)
    return x

def sham(x,kit="A"):
    """Same processing, no change: speed up 3 percent and back, band cut and restored."""
    n=len(x);i=np.arange(n);y=np.interp(i/1.03,i,np.interp(np.minimum(i*1.03,n-1),i,x))
    return np.where(i<n/1.03-4,y,x)

_LP=signal.butter(8,7000,btype="low",fs=SR,output="sos")
def finish(x):
    """Last step for EVERY clip, changed or not: 7 kHz low-pass and the first 9 s.
    It hides the resampler's moved cut-off and the wrap at the end of a sped-up clip."""
    return signal.sosfiltfilt(_LP,x)[:9*SR]
