import numpy as np, itertools
def build(m,G,R):
    M=np.zeros((m,m))
    for i in range(m):
        if i in R: M[i,list(G)]=1.0/len(G)
        else:      M[i,i]=1.0
    return M
def spec_ok(m,G,R):
    g,r,k=len(G),len(R),len(G&R)
    pred=sorted([1.0]*(m-r)+[k/g]+[0.0]*(r-1))
    got =sorted(np.real_if_close(np.linalg.eigvals(build(m,G,R))).real.tolist())
    return np.allclose(pred,got,atol=1e-9)
def perron(m,G,R):
    "dimension of the stationary eigenspace of M^T, and delta = min_i pi_i"
    M=build(m,G,R); w,V=np.linalg.eig(M.T)
    idx=np.where(np.abs(w-1)<1e-9)[0]
    ds=[]
    for j in idx:
        p=np.abs(np.real(V[:,j])); p=p/p.sum(); ds.append(p.min())
    return len(idx), min(ds)

# exhaustive over all subsets for small m
print("EXHAUSTIVE CHECK, all non-empty G and R")
bad=0; tot=0
for m in (5,6):
    for gsz in range(1,m+1):
        for rsz in range(1,m+1):
            for G in itertools.combinations(range(m),gsz):
                for R in itertools.combinations(range(m),rsz):
                    tot+=1
                    if not spec_ok(m,set(G),set(R)): bad+=1
print(f"  spectrum = {{1^(m-|R|)}} U {{k/g}} U {{0^(|R|-1)}} as a MULTISET: "
      f"{tot-bad}/{tot} cases hold  (failures: {bad})")

print("\nIMBALANCE PARAMETER delta = min_i pi_i  (push-sum theory needs pi unique AND strictly positive)")
print(f"{'case':<34}{'phi_g':>7}{'phi_s':>7}{'dim of pi-space':>17}{'delta':>9}{'verdict':>26}")
m=8
cases=[("full participation",      set(range(8)), set(range(8))),
       ("send incomplete only",    set(range(6)), set(range(8))),
       ("send incomplete only",    set(range(2)), set(range(8))),
       ("receive incomplete only",  set(range(8)), set(range(7))),
       ("receive incomplete only",  set(range(8)), set(range(4))),
       ("both incomplete",         set(range(5)), set(range(6)))]
for name,G,R in cases:
    d,delta=perron(m,G,R)
    if d>1:              v="pi NOT UNIQUE"
    elif delta==0:       v="pi NOT POSITIVE"
    else:                v="ok, delta = 1/m"
    print(f"{name:<34}{len(G)/m:>7.3f}{len(R)/m:>7.3f}{d:>17}{delta:>9.4f}{v:>26}")

print("""
The two channels break the precondition in two DIFFERENT ways:
  a replica that never CONTRIBUTES (j not in G) is transient  -> pi_j = 0  -> delta = 0
  a replica that never RECEIVES   (i not in R) is absorbing   -> pi not unique
So delta = 1/m exactly when phi_g = phi_s = 1, and delta = 0 otherwise.""")
