import numpy as np
rng = np.random.default_rng(0)

def draw_pair(m, kg, kr, k, rng):
    """R uniform of size kr; G uniform of size kg with |G cap R| = k."""
    perm = rng.permutation(m)
    R = perm[:kr]
    inR, outR = perm[:kr], perm[kr:]
    G = np.concatenate([rng.choice(inR, k, replace=False),
                        rng.choice(outR, kg-k, replace=False)])
    return G, R

def simulate(m, phig, phis, k, trials=400000):
    kg, kr = round(phig*m), round(phis*m)
    d = rng.normal(size=m); d -= d.mean()          # zero-sum deviations
    S = (d**2).sum(); v = S/m
    acc = 0.0; accS = 0.0
    for _ in range(trials):
        G, R = draw_pair(m, kg, kr, k, rng)
        b = d[G].mean()
        w = d.copy(); w[R] = b                     # adopters take the aggregate
        shift = w.mean()                           # wbar' - wbar
        acc += shift**2
        accS += ((w - w.mean())**2).sum()
    return acc/trials/v*(m-1), accS/trials/S

def predict(m, phig, phis, k):
    c = k/m - phig*phis
    return phis**2*(1-phig)/phig + phis*(1-phis) - 2*(phis/phig)*c

print(f"{'m':>3} {'phig':>5} {'phis':>5} {'k':>3} {'rho':>6} | {'disp meas':>10} {'disp pred':>10} | {'S ret':>8}")
print("-"*72)
for m, phig, phis in [(16,0.5,0.5), (16,0.75,0.75), (16,0.5,0.75), (16,0.75,0.5), (4,0.5,0.5)]:
    kg, kr = round(phig*m), round(phis*m)
    lo, hi = max(0, kg+kr-m), min(kg, kr)
    kmax = hi
    for k in range(lo, hi+1):
        c = k/m - phig*phis
        cmax = min(phig,phis) - phig*phis
        rho = c/cmax if cmax else float('nan')
        meas, sret = simulate(m, phig, phis, k, 120000)
        print(f"{m:>3} {phig:>5} {phis:>5} {k:>3} {rho:>6.2f} | {meas:>10.5f} {predict(m,phig,phis,k):>10.5f} | {sret:>8.5f}")
    print()
