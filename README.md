# Which Half of Participation Does the Sparse-Averaging Contraction Need?

Code, data and paper for the CODEC-FM 2026 (NeurIPS workshop) tiny paper.

**[Paper (PDF)](paper/main.pdf)** · **[Poster (A1 PDF)](poster/poster-A1-594x841mm.pdf)** · **[Study guide (14 pp)](poster/study-guide.pdf)** · **[Project page](https://pusse-01.github.io/sparse-averaging-participation/)** · [OpenReview](https://openreview.net/forum?id=MTzRGBVAfc)

---

## The result in one paragraph

Decentralized training synchronizes replicas by periodically averaging a random
subset of their weights. Existing guarantees assume every replica both
**contributes** to the average and **receives** the result. In deployment these
are two network events that fail independently, and they are already logged as
separate counters. We compute one averaging round exactly, for an arbitrary
weight configuration, with the two fractions separated: `φ_g` (send/contribute)
and `φ_s` (receive/adopt).

The two halves are not interchangeable.

| | contraction of disagreement | shift in the agreed value |
|---|---|---|
| receive failure (`φ_s < 1`) | reduces it **linearly** | — |
| send failure (`φ_g < 1`) | absent at leading order | **displaces the mean**, diverging as `φ_g → 0` |

So the contraction needs only the receive half: replicas still agree exactly
when every replica receives, however few contribute. Send failures instead act
on a second channel that doubly stochastic mixing *cannot represent*, because
double stochasticity is exactly the statement that a round preserves the mean.

Two consequences: the effective averaging rate is `p·φ_s`, not `p`, which
narrows the admissible step size; and a staleness corrector is revealed as a
finite-time **transfer** of error between the two channels rather than a removal
of it.

## Three further results

The same three finite-population identities settle three questions the
two-channel split raises. Each is exact, and each has a script here that
reproduces it from scratch.

**Theorem 4: one knob between the two failure regimes.** Independent failure
and correlated failure are different theories and deployments lie between them.
With `ρ` the normalised correlation between the two phases failing on the same
replica, at equal rates `φ_g = φ_s = φ` the whole displacement collapses to
`2φ(1−φ)(1−ρ)·v/(m−1)`. Correlation switches the send channel off completely
while moving the contraction by only `O(1/m)`. So `ρ` is an **architectural
choice**: a collective all-reduce is all-or-nothing, hence `ρ = 1`, and the
classical theory is exactly right there; pool- and aggregator-based designs with
per-phase failure sit at `ρ ≈ 0`, where it is exactly wrong. The free fix is one
client-side line: a replica that fails to contribute also declines to adopt.

**Theorem 5: `φ_g` is a weight dispersion, not a failure rate.** For *any*
aggregation weights `u` summing to one, with every replica receiving, the
displacement is `S·Σ(u_i − 1/m)² / (m−1)`, which is Theorem 3 evaluated at
`φ_g = 1/(1 + CV²)`. Uniform sampling of the gather set is the special case: its
indicator weights satisfy `CV² = (1−φ_g)/φ_g` exactly, for every `m`. So the
send channel never cared about failure; it cares about dispersion, and failure
is only one way to get it. Weighting senders by sample count, as a permissionless
8.6B-parameter run does, therefore *is* a send-failure rate, it is **permanent**
rather than redrawn each round, and the same `CV` returns a third time as the
algebraic identity `Σu_i s_i / s̄ = 1 + CV² = 1/φ_g`: the weighted consensus takes
a step `1/φ_g` times the one the uniform mean takes, which no learning-rate
schedule sees.

**Proposition 6: the named remedy's own parameter is zero here.** Push-sum is
the standard remedy for mixing that is not doubly stochastic, and its theory is
priced by `δ = min_i π_i`, which requires the stationary vector to be unique and
strictly positive. Writing the operator as `M = D + |G|⁻¹ 1_R 1_Gᵀ`, its spectrum
is exactly `{1}^(m−|R|) ∪ {k/|G|} ∪ {0}^(|R|−1)` with `k = |G ∩ R|`. The two
phases break the precondition by two *different* mechanisms: a replica that never
contributes is transient, so it carries no stationary mass; one that never
receives is absorbing, so the mass has nowhere unique to sit. Either way `δ = 0`.
The asymmetry reappears in the Perron structure by a route independent of the
proofs above. Push-sum the algorithm may still help; the analysis that licenses
it does not transfer.

## Quick start — the whole argument, on a laptop, in seconds

The central claim is a closed-form identity, so it needs no GPU and no data:

```bash
pip install numpy
python -m theory.participation
```

This prints the closed form, checks it against Monte Carlo, and reproduces
**Table 1 of the paper** — a fixed 25% failure budget shifted from the receive
path to the send path:

```
 gather fail scatter fail       psi  mean-noise
      0.2500       0.0000   1.00000     0.02222
      0.1875       0.0625   0.94050     0.01743
      0.1250       0.1250   0.88125     0.01458
      0.0625       0.1875   0.82198     0.01309
      0.0000       0.2500   0.76250     0.01250
```

`psi` is the effective receive fraction (`ψ = φ_s + O(1/m)`); it falls as the
budget moves to the receive path, while the predicted mean displacement moves
the opposite way. That opposition is the paper's whole point, and the loss
column in Table 1 follows `ψ` monotonically.

## What reproduces what

| Paper | Experiment | Data shipped here | Command |
|---|---|---|---|
| Table 1, Appendix F | E-F, E-G | `results/ef`, `results/eg_a100` | `python -m analysis.participation --from-json results/ef results/eg_a100` |
| Appendix C, Table 2 — operator exactness, 11 configs, agreement to `3.2e-3` | E-A | `results/ea` | `python -m analysis.participation --from-json results/ea --which f1` |
| Appendix C, Table 3 — the corrector's two channels | E-B | `results/eb` | `python -m analysis.participation --from-json results/eb --which f2` |
| Appendix C, Table 4 — delay sweep, `Π = τp` | E-I | `results/ei` | `python -m analysis.participation --from-json results/ei` |
| Appendix E + `figures/f3_crossover.png` — the pre-registered crossover, **falsified** | E-C | `results/ec` | `python -m analysis.participation --from-json results/ec --which f3` |
| Appendix H — stall and recovery | E-D | `results/ed` | `python -m analysis.participation --from-json results/ed --which f4` |
| LM scale | E-E | `results/ee` | — |
| Agora's averaging cadence | E-H | `results/eh` | — |

`--from-json` reads the run summaries in `results/` directly, so none of the
table reproduction needs Weights & Biases. Figure rendering needs `matplotlib`.

The three further results need only numpy:

| Result | Command | What it checks |
|---|---|---|
| Theorem 4 (`ρ`) | `python poster/verify_rho.py` | direct enumeration over controlled overlap, `m=16`, 1.2e5 draws per cell |
| Theorem 5 (dispersion) | `python poster/verify_dispersion.py` | arbitrary weight profiles against Theorem 3 at `φ_g = 1/(1+CV²)`, to 0.32% |
| Theorem 5 (step identity) | `python poster/verify_drift_identity.py` | `Σu_i s_i / s̄ = 1 + CV²` to machine precision (1.8e-15) |
| Theorem 5 (persistence) | `python poster/verify_persistence.py` | persistent weights drift linearly in `T`, fresh draws as `√T` |
| Proposition 6 (`δ`) | `python poster/verify_spectrum.py` | the operator spectrum, exhaustive over all 4930 subset pairs at `m=5,6` |

## Reproducing the training runs from scratch

```bash
pip install -r requirements.txt
python scripts/prepare_data.py          # WikiText-103, needs internet
python -m experiments.grids --all --out slurm/manifests
sbatch --array=1-11 slurm/run_array.sbatch slurm/manifests/e1.txt
```

One run is one `python -m asyncmesh_sim.train ...` line in a manifest; the SLURM
array index selects the line, so manifests are the unit of reproduction. The
flags that matter here are `--phi-g` and `--phi-s` (the two participation
fractions: each round draws a uniform random subset of exactly that many
replicas, independently for the two phases), `--tau` (delay),
`--sampler` (`partitioned` or `bernoulli`), and `--part-window` (failures active
only in a step range, used for the stall-and-recovery experiment).

## Layout

```
paper/              camera-ready LaTeX source and PDF
theory/             closed-form operator; numpy only, no GPU
  participation.py    the two-channel identity + Monte Carlo check  <- start here
  linear_model.py     quadratic surrogate for the stability boundary
  pp_coupling.py      pipeline-delay cross-axis check (negative result)
  paper_datapoints.py numbers quoted in the text
asyncmesh_sim/      the training implementation the theory is tested against
  averaging.py        sparse averaging with both failure channels
  participation.py    per-replica send/receive failure injection
  sampler.py          partitioned (cycling) and Bernoulli coordinate selectors
experiments/grids.py  generates the run manifests
analysis/           tables and figures from results/ or W&B
tests/              the load-bearing claims, as assertions
slurm/              cluster runners and the generated manifests
results/            per-run JSON summaries backing every table (E-A … E-I)
figures/            the paper's figure and its source CSV
poster/             the A1 poster, a from-zero study guide, and the
                    verification scripts for the three further results
  poster-A1-594x841mm.pdf   print-ready, inside the NeurIPS workshop board limit
  study-guide.pdf           14 pages: background, every proof, results, extensions
  build/                    regenerates the poster from source
docs/               project page
```

## Experimental configuration

All runs use the 45M `small` preset (6 layers, d=512, block 512, GPT-2
tokenizer, tied embeddings) on WikiText-103, batch 8, AdamW at 3e-4 with 600
warmup steps and cosine decay, weight decay 0.01, gradient clipping 1.0, bf16
autocast. The `m` replicas are stepped **sequentially in a single process**,
which makes a run bit-reproducible given its seed — a requirement for the
operator-exactness test, where predicted and measured quantities are compared on
the same weights. Sparse averaging uses the partitioned index selector, which
splits each parameter into `ceil(1/p)` disjoint parts and cycles them, so the
realised fraction is `1/ceil(1/p)`; every `p` quoted is a realised fraction.

Divergence is decided by a rule fixed before any run (non-finite loss;
validation loss at or above `ln V` after step 500; or validation loss regressing
more than 0.5 above its best), never by inspection.

## Scope

The identity is exact for arbitrary replica weights and arbitrary `m`, with no
distributional assumption and no replica homogeneity. It is a **one-round**
statement, not a convergence guarantee under heterogeneous objectives. The
empirical work is at 45M parameters, `m ≤ 16`, with replicas simulated
sequentially; the deployment recommendation should be read at that scale.

## Tests

```bash
python -m tests.test_participation   # needs torch: drives the real averaging code
python -m tests.test_claims          # needs torch
python -m theory.participation       # numpy only
```

## Citation

```bibtex
@inproceedings{pussadeniya2026participation,
  title     = {Which Half of Participation Does the Sparse-Averaging
               Contraction Need?},
  author    = {Pussadeniya, Nirodya},
  booktitle = {NeurIPS 2026 Workshop on Collaborative, Open and Decentralized
               Training of Foundation Models (CODEC-FM)},
  year      = {2026},
  url       = {https://openreview.net/forum?id=MTzRGBVAfc}
}
```

## License

MIT, see [LICENSE](LICENSE).
