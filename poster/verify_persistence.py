"""
CLAIM 2.  Theorem 3's displacement is ZERO-MEAN because G is redrawn uniformly
each round.  Agora's weights are sample counts, which PERSIST: the same fast
nodes are heavily weighted every round, and a node that processed more samples
has also moved further.  Weights then correlate with deviations, the displacement
no longer averages out, and it accumulates as T instead of sqrt(T).

Model per round: replica i does work s_i (persistent, lognormal, normalised to
mean 1), moving it s_i*g along the descent direction plus noise.  Then every
replica receives the aggregate (phi_s = 1), so deviations reset each round.
  Agora      : u_i proportional to s_i          (persistent weights)
  Theorem 3  : u uniform on a fresh random G    (redrawn every round)
Both are matched to the SAME dispersion CV.
"""
import numpy as np

def run(m, cv_target, T, reps, g, sigma, mode, rng):
    # persistent speeds with the requested coefficient of variation
    sg = np.sqrt(np.log(1+cv_target**2))
    s  = rng.lognormal(-sg*sg/2, sg, (reps, m))
    s /= s.mean(1, keepdims=True)
    phig = 1/(1+cv_target**2)
    gsz  = max(1, int(round(phig*m)))
    disp = np.zeros(reps)
    for t in range(T):
        step = g*s + sigma*rng.standard_normal((reps, m))   # where each replica moved
        if mode == "agora":
            u = s/s.sum(1, keepdims=True)                   # persistent, sample-count weights
        else:
            k = np.argpartition(rng.random((reps, m)), gsz-1, axis=1)[:, :gsz]
            u = np.zeros((reps, m)); np.put_along_axis(u, k, 1.0/gsz, 1)   # fresh uniform G
        disp += (u*step).sum(1) - step.mean(1)              # aggregate minus the uniform mean
    return disp

rng = np.random.default_rng(11)
m, g, sigma, reps = 16, 1.0, 1.0, 4000
print("Accumulated displacement of the consensus away from the uniform mean")
print(f"m={m}, matched dispersion CV=0.50 (so phi_g_eff = {1/1.25:.2f}) in both columns\n")
print(f"{'T':>6} | {'Agora: persistent weights':>28} | {'Thm 3: fresh draws each round':>31}")
print(f"{'':>6} | {'mean':>13}{'rms':>15} | {'mean':>13}{'rms':>18}")
for T in (10, 50, 200, 800, 3200):
    a = run(m,0.50,T,reps,g,sigma,"agora",np.random.default_rng(T))
    b = run(m,0.50,T,reps,g,sigma,"iid"  ,np.random.default_rng(T+9999))
    print(f"{T:>6} | {a.mean():>13.4f}{np.sqrt((a**2).mean()):>15.4f} | {b.mean():>13.4f}{np.sqrt((b**2).mean()):>18.4f}")

print("""
Read the columns: the Agora mean grows LINEARLY in T, the fresh-draw mean stays at
zero and only its rms grows, as sqrt(T).  Same dispersion, different accumulation.""")

print("\nThe drift per round has a closed form.  With u proportional to s,")
print("   sum_i u_i s_i / mean(s) = E[s^2]/E[s]^2 = 1 + CV^2 = 1/phi_g")
print("so the consensus advances 1/phi_g times the work-proportional step the")
print("uniform mean would take.  Measured against that prediction:\n")
print(f"   {'CV':>6}{'1/phi_g = 1+CV^2':>18}{'measured drift/round':>22}{'rel err':>9}")
for cv in (0.25,0.50,0.75,1.00):
    d = run(m,cv,400,2000,g,0.0,"agora",np.random.default_rng(int(cv*1000)))
    meas = d.mean()/400 + 1.0            # drift is (sum u_i s_i - mean s) = CV^2; add 1
    pred = 1+cv*cv
    print(f"   {cv:>6.2f}{pred:>18.4f}{meas:>22.4f}{abs(meas-pred)/pred:>8.2%}")

print("""
The residual here is finite-sample, not a failure of the identity: a draw of
m=16 lognormal weights has a realised CV that differs from the population CV
this table predicts against, and the gap grows with the population CV.  Run
verify_drift_identity.py for the exact statement: measured against the REALISED
CV of each weight vector, sum_i u_i s_i / mean(s) = 1 + CV^2 holds to 1.8e-15.
""")
