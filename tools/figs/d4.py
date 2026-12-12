from style import *
import numpy as np
exec(open('/tmp/codetest/d4/proto.py').read().split('def run')[0])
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
