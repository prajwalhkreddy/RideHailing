# Differential privacy design: structurally specified, execution NO-GO

Existing `src/routing/privacy.py` provides Gaussian RDP accounting, client-update L2 clipping and noisy equal-client means. It is applicable to a **trusted central aggregator**, not local DP and not private raw-trajectory publication. Its defaults are not approved budgets for this study.

Proposed protected unit: replace one driver's complete local dataset/preferences, fixed public fleet and deterministic full participation after local warm-up. Clip each driver's flattened model delta relative to the round's starting global model to L2 bound C **before aggregation**. Release only the aggregated global model. With K fixed participants, replacement sensitivity is 2C/K; Gaussian standard deviation is z × 2C/K. No participation amplification is claimed.

For Rényi order alpha>1, per-round RDP is alpha/(2 z^2). Sum RDP across all releases and convert using epsilon = min_alpha[RDP_total + log(1/delta)/(alpha-1)]. One/two/three-hop comparisons over the same protected drivers compose together; do not account each model as if the others were never released. Any privacy-budget sweep also composes. The existing finite order grid gives a valid conservative bound for these fixed-participation assumptions.

## Numerical and release decisions deliberately unset

| Item | Status |
|---|---|
| Clipping C | UNRESOLVED; no arbitrary bound selected |
| Noise multiplier z | UNRESOLVED; derive from approved budget/accountant |
| Delta | UNRESOLVED; population and release assumptions must be approved |
| Epsilon budget | UNRESOLVED; roadmap provides no numeric value |
| Total releases | Proposed 129 per hop; compose all three and any further release |
| Secure noise RNG | NOT IMPLEMENTED in standalone worker |
| Raw diagnostics / local checkpoints | Restricted trusted research artifacts; not DP releases |
| Public CE/utility statistics | Require separate privacy treatment or explicitly public evaluation population |

Existing NumPy seeded noise is reproducible research noise, not an approved secure randomness policy. A real DP worker must use an approved secure entropy/noise implementation, restrict private checkpoint/RNG exposure, and preserve accounting across resume. Publishing noise seeds or raw private memories invalidates the intended release boundary. Failure/participation metadata can also leak private support and needs review.

Only the accountant's algebra and clipping sensitivity are exercised in bounded fixtures. No private training or empirical privacy guarantee is claimed. `runner.preflight` rejects DP mode. The prepared experiment matrix reserves matched hop variants but cannot execute them until all parameters, release boundaries and budget stops are frozen.
