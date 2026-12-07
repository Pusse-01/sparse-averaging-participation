"""
A := B/(1-kappa) is claimed to be the SAME amplification constant in both regimes:
  decaying  (no injection):  total lifetime Var(wbar) = S0   * A /(m(m-1))
  driven    (injection s2):  steady per-round Var step = s2 * A /(m(m-1))
because E[S_{t+1}] = kappa E[S_t] + s2  =>  S* = s2/(1-kappa).
"""
import numpy as np
def kap(m,pg,ps): return (1-ps)+ps*(1-ps)/(m-1)*((1-pg)/pg-1)
def Bb(pg,ps):    return ps**2*(1-pg)/pg+ps*(1-ps)
def A(m,pg,ps):   return Bb(pg,ps)/(1-kap(m,pg,ps))

def driven(m,pg,ps,s2,T,reps,burn,seed):
    rng=np.random.default_rng(seed); g=int(round(pg*m)); r=int(round(ps*m))
    W=np.zeros((reps,m)); steps=[]
    for t in range(T):
        # inject fresh zero-sum disagreement of total energy s2 per round
        N=rng.standard_normal((reps,m)); N-=N.mean(1,keepdims=True)
        N*=np.sqrt(s2/np.maximum((N**2).sum(1,keepdims=True),1e-300))
        W=W+N
        before=W.mean(1)
        Gi=np.argpartition(rng.random((reps,m)),g-1,axis=1)[:,:g]
        Ri=np.argpartition(rng.random((reps,m)),r-1,axis=1)[:,:r]
        a=np.take_along_axis(W,Gi,1).mean(1,keepdims=True)
        np.put_along_axis(W,Ri,a,1)
        if t>=burn: steps.append(((W.mean(1)-before)**2).mean())
    return float(np.mean(steps))

m,s2=16,1.0
print(f"driven regime, m={m}, injection s2={s2}: steady-state per-round displacement")
print(f"{'phi_g':>7}{'phi_s':>7}{'simulated':>12}{'s2*A/(m(m-1))':>16}{'rel err':>9}")
errs=[]
for pg in (0.25,0.5,1.0):
    for ps in (0.25,0.5,0.75):
        pred=s2*A(m,pg,ps)/(m*(m-1))
        got=driven(m,pg,ps,s2,T=400,reps=6000,burn=150,seed=abs(hash((pg,ps)))%2**31)
        e=abs(got-pred)/pred; errs.append(e)
        print(f"{pg:>7.2f}{ps:>7.2f}{got:>12.6f}{pred:>16.6f}{e:>8.2%}")
print(f"\nmax rel err: {max(errs):.2%}  -> the SAME constant A governs both regimes")

print(f"\nA(m=16) as a function of the two rates  [A is phi_s-FREE at phi_g=1/2]")
print(f"{'phi_s \\ phi_g':>14}" + "".join(f"{x:>10.2f}" for x in (0.25,0.5,0.75,1.0)))
for ps in (1.0,0.75,0.5,0.25,0.05):
    print(f"{ps:>14.2f}" + "".join(f"{A(16,pg,ps):>10.4f}" for pg in (0.25,0.5,0.75,1.0)))
