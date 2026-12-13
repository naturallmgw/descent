from style import *
import numpy as np
# ravine
def f(p): return 0.5*(p[0]**2 + 50*p[1]**2)
def g(p): return np.array([p[0], 50*p[1]])
class SGD:
    def __init__(s, lr, momentum=0): s.lr, s.m, s.v = lr, momentum, None
    def step(s, p, g):
        if s.v is None: s.v=[np.zeros_like(x) for x in p]
        for x, gi, v in zip(p, g, s.v):
            v *= s.m; v += gi; x -= s.lr*v
class RMSProp:
    def __init__(s, lr, beta=0.9, eps=1e-8): s.lr,s.b,s.eps,s.s=lr,beta,eps,None
    def step(s,p,g):
        if s.s is None: s.s=[np.zeros_like(x) for x in p]
        for x,gi,sq in zip(p,g,s.s):
            sq*=s.b; sq+=(1-s.b)*gi**2; x-=s.lr*gi/(np.sqrt(sq)+s.eps)
class Adam:
    def __init__(s, lr, b1=0.9, b2=0.999, eps=1e-8): s.lr,s.b1,s.b2,s.eps,s.m,s.v,s.t=lr,b1,b2,eps,None,None,0
    def step(s,p,g):
        if s.m is None: s.m=[np.zeros_like(x) for x in p]; s.v=[np.zeros_like(x) for x in p]
        s.t+=1
        for x,gi,m,v in zip(p,g,s.m,s.v):
            m*=s.b1; m+=(1-s.b1)*gi; v*=s.b2; v+=(1-s.b2)*gi**2
            mh=m/(1-s.b1**s.t); vh=v/(1-s.b2**s.t); x-=s.lr*mh/(np.sqrt(vh)+s.eps)
def run(opt, steps=60, start=(-9.0, 1.0)):
    p=[np.array(start)]; path=[p[0].copy()]
    for k in range(steps):
        opt.step(p,[g(p[0])]); path.append(p[0].copy())
    return np.array(path)
xs=np.linspace(-10,3,300); ys=np.linspace(-1.6,1.6,200); XX,YY=np.meshgrid(xs,ys); ZZ=0.5*(XX**2+50*YY**2)
fig, axes = plt.subplots(1, 4, figsize=(12, 3.0), sharey=True)
for ax,(name,o,col) in zip(axes,[("SGD, lr 0.035",SGD(0.035),GREY),("Momentum, lr 0.03, β 0.9",SGD(0.03,0.9),BLUE),("RMSProp, lr 0.1",RMSProp(0.1),PURPLE),("Adam, lr 0.3",Adam(0.3),ORANGE)]):
    ax.contour(XX,YY,ZZ,levels=[0.5,2,5,10,20,40,60],colors=GRID,linewidths=0.9)
    P=run(o); ax.plot(P[:,0],P[:,1],"-",color=col,lw=1.6); ax.plot(P[:,0],P[:,1],"o",color=col,ms=2.5)
    ax.plot([0],[0],"*",color=INK,ms=10); ax.plot([-9],[1],"o",color=INK,ms=5)
    L=0.5*(P[-1,0]**2+50*P[-1,1]**2)
    ax.set_title(name,fontsize=10.5); ax.text(0.03,0.04,f"loss after 60 steps: {L:.2g}",transform=ax.transAxes,fontsize=8.5)
    ax.set_xlim(-10,3); ax.set_ylim(-1.6,1.6); ax.set_xlabel("w₁ (gentle direction)")
axes[0].set_ylabel("w₂ (steep direction)")
fig.tight_layout(); save(fig, "d4-paths")

fig, ax = plt.subplots(figsize=(8, 3.2))
T=100; t=np.arange(T); base=0.1
const=np.full(T,base); step=base*0.1**(t//40)
cos=base*0.5*(1+np.cos(np.pi*t/T)); w=10
warm=np.where(t<w, base*(t+1)/w, base*0.5*(1+np.cos(np.pi*(t-w)/(T-w))))
for y,lab,col in [(const,"constant",GREY),(step,"step decay (÷10 every 40 epochs)",BLUE),(cos,"cosine",PURPLE),(warm,"warm-up 10, then cosine",ORANGE)]:
    ax.plot(t,y,color=col,lw=2,label=lab)
ax.set_xlabel("epoch"); ax.set_ylabel("learning rate"); ax.legend(frameon=False,fontsize=9,loc="lower left"); ax.set_ylim(0,0.11)
fig.tight_layout(); save(fig, "d4-schedules")
