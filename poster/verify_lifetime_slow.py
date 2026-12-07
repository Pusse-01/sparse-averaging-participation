"""
Lifetime displacement of the agreed value under repeated incomplete averaging.

Claim:  Var(wbar_inf - wbar_0) = (S0/(m(m-1))) * B / (1-kappa)
  kappa = (1-ps) + ps(1-ps)/(m-1) * [ (1-pg)/pg - 1 ]        (Thm 1)
  B     = ps^2 (1-pg)/pg + ps(1-ps)                           (Thm 3 bracket)
and B/(1-kappa) simplifies: the ps prefactor cancels exactly.
"""
import numpy as np

def kappa(m, pg, ps):
    return (1-ps) + ps*(1-ps)/(m-1) * ((1-pg)/pg - 1)

def B(pg, ps):
    return ps**2*(1-pg)/pg + ps*(1-ps)

def closed_form(m, pg, ps):
    return B(pg, ps) / (1 - kappa(m, pg, ps)) / (m*(m-1))

def simplified(m, pg, ps):
    "ps cancels out of B/(1-kappa)"
    num = ps*(1-pg)/pg + (1-ps)
    den = 1 - ((1-ps)/(m-1))*((1-pg)/pg - 1)
    return num/den/(m*(m-1))

def simulate(m, pg, ps, T, reps, seed):
    rng = np.random.default_rng(seed)
    g, r = int(round(pg*m)), int(round(ps*m))
    tot = 0.0
    for _ in range(reps):
        w = rng.standard_normal(m); w -= w.mean()
        w /= np.sqrt((w**2).sum()); w *= np.sqrt(m)      # S0 = m
        start = w.mean()                                  # == 0
        for _ in range(T):
            G = rng.choice(m, g, replace=False)
            R = rng.choice(m, r, replace=False)
            a = w[G].mean()
            w = w.copy(); w[R] = a
        tot += (w.mean()-start)**2
    return tot/reps

print(f"{'m':>3} {'phi_g':>6} {'phi_s':>6} {'simulated':>11} {'closed':>11} {'simplif':>11} {'rel err':>9}")
rows=[]
for m in (8, 16):
    for pg in (0.25, 0.5, 0.75, 1.0):
        for ps in (0.25, 0.5, 0.75, 1.0):
            S0 = m
            cf  = closed_form(m,pg,ps)*S0
            sp  = simplified(m,pg,ps)*S0
            T   = 4000 if ps < 0.5 else 800
            sim = simulate(m,pg,ps,T,4000,seed=hash((m,pg,ps))%2**31)
            err = abs(sim-cf)/max(cf,1e-12)
            rows.append(err)
            print(f"{m:>3} {pg:>6.2f} {ps:>6.2f} {sim:>11.6f} {cf:>11.6f} {sp:>11.6f} {err:>8.2%}")
print(f"\nmax relative error over {len(rows)} configs: {max(rows):.2%}")
print(f"closed form vs simplified max abs diff: "
      f"{max(abs(closed_form(m,pg,ps)-simplified(m,pg,ps)) for m in (8,16) for pg in (0.25,0.5,0.75,1.0) for ps in (0.25,0.5,0.75,1.0)):.3e}")

print("\n--- the striking limit: phi_s -> 0 does NOT send total displacement to 0 ---")
for ps in (1.0, 0.5, 0.25, 0.1, 0.05, 0.01):
    m, pg = 16, 0.5
    print(f"  phi_s={ps:<5} per-round={B(pg,ps)/(m*(m-1))*m:.6f}  rounds~{1/(1-kappa(m,pg,ps)):8.1f}  total={closed_form(m,pg,ps)*m:.6f}")
