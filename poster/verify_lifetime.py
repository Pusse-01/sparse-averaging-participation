import numpy as np
def kap(m,pg,ps): return (1-ps) + ps*(1-ps)/(m-1)*((1-pg)/pg - 1)
def Bb(pg,ps):    return ps**2*(1-pg)/pg + ps*(1-ps)
def closed(m,pg,ps,S0): return S0*Bb(pg,ps)/(1-kap(m,pg,ps))/(m*(m-1))
def simple(m,pg,ps,S0):
    return S0*(ps*(1-pg)/pg + (1-ps))/(1-((1-ps)/(m-1))*((1-pg)/pg-1))/(m*(m-1))

def sim(m,pg,ps,T,reps,seed):
    rng=np.random.default_rng(seed); g=int(round(pg*m)); r=int(round(ps*m))
    W=rng.standard_normal((reps,m)); W-=W.mean(1,keepdims=True)
    W*= np.sqrt(m/ (W**2).sum(1,keepdims=True))          # S0 = m
    start=W.mean(1)
    for _ in range(T):
        # independent uniform subsets per replication, vectorised via argpartition on random keys
        Gi=np.argpartition(rng.random((reps,m)),g-1,axis=1)[:,:g]
        Ri=np.argpartition(rng.random((reps,m)),r-1,axis=1)[:,:r]
        a=np.take_along_axis(W,Gi,1).mean(1,keepdims=True)
        np.put_along_axis(W,Ri,a,1)
    return ((W.mean(1)-start)**2).mean()

print(f"{'m':>3}{'phi_g':>7}{'phi_s':>7}{'simulated':>12}{'closed form':>13}{'rel err':>9}")
errs=[]
for m in (8,16):
    for pg in (0.25,0.5,1.0):
        for ps in (0.25,0.5,1.0):
            T = 3000 if ps<0.5 else 600
            s=sim(m,pg,ps,T,20000,seed=abs(hash((m,pg,ps)))%2**31)
            c=closed(m,pg,ps,m); errs.append(abs(s-c)/c)
            print(f"{m:>3}{pg:>7.2f}{ps:>7.2f}{s:>12.6f}{c:>13.6f}{errs[-1]:>8.2%}")
print(f"\nmax rel err over {len(errs)} configs: {max(errs):.2%}  (Monte-Carlo noise ~1%)")
d=max(abs(closed(m,pg,ps,m)-simple(m,pg,ps,m)) for m in(8,16,64) for pg in(.25,.5,.75,1.) for ps in(.25,.5,.75,1.))
print(f"closed form == simplified (phi_s cancels): max abs diff {d:.2e}")
print("\nphi_s -> 0 limit, m=16, phi_g=0.5:")
for ps in (1.,.5,.25,.1,.05,.01,.001):
    print(f"  phi_s={ps:<6} per-round={Bb(.5,ps)*16/(16*15):.3e}  eff.rounds={1/(1-kap(16,.5,ps)):10.1f}  TOTAL={closed(16,.5,ps,16):.6f}")
