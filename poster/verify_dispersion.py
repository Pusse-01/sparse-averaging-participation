"""
CLAIM 1 (exact).  The send channel's cost depends on the aggregation weights ONLY
through their dispersion.  Agora weights each sender by its sample count, so its
weights u (sum 1) are not uniform.  Write CV = std(u)/mean(u).  Then the one-round
mean displacement equals Theorem 3's send term with

        phi_g_effective = 1 / (1 + CV^2)        i.e.   CV^2 = (1-phi_g)/phi_g

Dropping a (1-phi_g) fraction of contributors and weighting the survivors by
sample count are the SAME perturbation at matched dispersion.

Derivation: with every replica receiving, wbar' - wbar = sum_i (u_i - 1/m) delta_i.
For zero-sum exchangeable delta with sum delta_i^2 = S,
    E[(wbar'-wbar)^2] = S * ||u - 1/m||^2 / (m-1).
Theorem 3 at phi_s=1 gives (S/m)/(m-1) * (1-phi_g)/phi_g.  Equate.
"""
import numpy as np

def cv2_of(u):
    u = np.asarray(u, float); m = len(u); u = u/u.sum()
    return m*m*u.var()                      # Var(u)/mean(u)^2 with mean = 1/m

def thm3_send(m, phig, S=1.0):
    return (S/m)/(m-1) * (1-phig)/phig

def measure(m, u, reps, rng):
    "simulate E[(wbar'-wbar)^2] for weighted aggregation, S normalised to 1"
    u = np.asarray(u,float); u = u/u.sum()
    D = rng.standard_normal((reps,m)); D -= D.mean(1,keepdims=True)
    D /= np.sqrt((D**2).sum(1,keepdims=True))         # S = 1
    disp = D @ (u - 1.0/m)
    return float((disp**2).mean())

rng = np.random.default_rng(7)
print("A. uniform-G sampling is the special case: CV^2 of the indicator weights == (1-phi_g)/phi_g")
for m in (8,16,64):
    for phig in (0.25,0.5,0.75,1.0):
        g = int(round(phig*m)); u = np.zeros(m); u[:g] = 1.0/g
        print(f"   m={m:>3} phi_g={phig:.2f}:  CV^2(u)={cv2_of(u):.6f}   (1-phi_g)/phi_g={(1-phig)/phig:.6f}")

print("\nB. an ARBITRARY weight vector matches Theorem 3 at phi_g = 1/(1+CV^2)")
print(f"   {'m':>4}{'weight profile':>22}{'CV':>8}{'phi_g eff':>11}{'measured':>12}{'Thm 3':>12}{'rel err':>9}")
m = 16
profiles = {
  "uniform":            np.ones(m),
  "lognormal s=0.3":    rng.lognormal(0,0.3,m),
  "lognormal s=0.6":    rng.lognormal(0,0.6,m),
  "lognormal s=1.0":    rng.lognormal(0,1.0,m),
  "half idle":          np.r_[np.ones(m//2), np.zeros(m//2)],
  "one whale":          np.r_[10.0, np.ones(m-1)],
}
for name,u in profiles.items():
    c2 = cv2_of(u); phig = 1/(1+c2)
    meas = measure(m,u,400000,rng); pred = thm3_send(m,phig)
    err = abs(meas-pred)/pred if pred>0 else 0.0
    print(f"   {m:>4}{name:>22}{np.sqrt(c2):>8.3f}{phig:>11.4f}{meas:>12.3e}{pred:>12.3e}{err:>8.2%}")

print("""
C. what this says for Agora (m = 16 same-stage replicas)
   Their reduce-success band sits at 15/16 = 93.75%, so ACCIDENTAL send failure
   alone carries a weight dispersion of""")
phig_fail = 15/16
print(f"     CV = sqrt((1-phi_g)/phi_g) = {np.sqrt((1-phig_fail)/phig_fail):.3f}   at phi_g = {phig_fail:.4f}")
print("   Sample-count weighting across heterogeneous consumer GPUs adds its own CV:")
for cv in (0.25,0.40,0.50,0.75,1.00):
    print(f"     CV={cv:.2f}  ->  phi_g_effective = {1/(1+cv*cv):.4f}"
          f"   (vs {phig_fail:.4f} from failures alone)")
