"""
The drift identity is ALGEBRAIC, not statistical.  For any positive weight basis s,
with u_i = s_i / sum_j s_j,
        sum_i u_i s_i / mean(s)  =  1 + CV^2(s)  =  1/phi_g_effective
exactly, where CV^2 = (1/m) sum (s_i - mean)^2 / mean^2.
The earlier 12% gap was my comparing against the lognormal's POPULATION CV
instead of the CV the finite draw actually realised.  Checked against the
realised CV it is exact.
"""
import numpy as np
rng = np.random.default_rng(3)
print(f"{'m':>5}{'draw':>20}{'realised CV':>13}{'1+CV^2':>10}{'sum u_i s_i / mean':>20}{'abs diff':>12}")
worst = 0.0
for m in (8, 16, 64):
    for name, s in (("lognormal 0.3", rng.lognormal(0,0.3,m)),
                    ("lognormal 1.0", rng.lognormal(0,1.0,m)),
                    ("pareto-ish",    rng.pareto(1.8,m)+0.2),
                    ("half idle",     np.r_[np.ones(m//2), np.full(m//2,1e-12)]),
                    ("one whale",     np.r_[10.0, np.ones(m-1)])):
        u = s/s.sum(); mean = s.mean()
        cv2 = ((s-mean)**2).mean()/mean**2
        lhs = (u*s).sum()/mean
        worst = max(worst, abs(lhs-(1+cv2)))
        print(f"{m:>5}{name:>20}{np.sqrt(cv2):>13.4f}{1+cv2:>10.4f}{lhs:>20.4f}{abs(lhs-(1+cv2)):>12.2e}")
print(f"\nmax absolute discrepancy over all cases: {worst:.3e}  (machine precision)")

print("""
So the two statements lock together:

   phi_g_effective = 1/(1+CV^2)         the dispersion equals a send-failure rate
   consensus step  = (1+CV^2) x uniform = (1/phi_g) x uniform

The same CV that makes the send channel look like a failure also inflates the
step the consensus actually takes, by exactly the reciprocal.""")

print("\nAgora's own numbers, m = 16 same-stage replicas:")
print(f"  accidental send failure, their 15/16 reduce-success band: phi_g = {15/16:.4f}, CV = {np.sqrt((1/16)/(15/16)):.3f}")
print(f"  {'sample-count CV':>17}{'phi_g eff':>12}{'consensus step':>16}{'exceeds failures?':>20}")
for cv in (0.20,0.258,0.30,0.40,0.50,0.75,1.00):
    print(f"  {cv:>17.3f}{1/(1+cv*cv):>12.4f}{1+cv*cv:>15.3f}x{('yes' if cv>0.258 else 'no'):>20}")
