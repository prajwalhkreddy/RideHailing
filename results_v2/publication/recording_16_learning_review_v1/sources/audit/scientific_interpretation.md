# Scientific interpretation

## 1. The agreement ceiling is population-specific

The earlier 83.3830%, 85.6413% and 86.5791% values are empirical maxima on **7,384 February development contexts**, each evaluated at three private preferences with weights 0.50/0.25/0.25. They are not ceilings on January training accuracy. Grouping uses the exact normalized float32 public-state bytes **and** nine-action mask. No rounding, approximate grouping or unweighted deduplication is involved.

The original 192,000 January rows per hop use homogeneous Pmin/Pbase=1. Their 802/767/896 distinct public-state/mask inputs have no conflicting teacher labels. All three training ceilings are therefore **100%**. The 500-row diagnostic probe and homogeneous development populations also have 100% empirical ceilings. This does not guarantee that this network or optimizer can attain 100%, or that the population Bayes ceiling is 100%.

On the actual mixed-preference development population, centralized agreement is only 46.6041%, 31.6123% and 27.8237%: below every corresponding ceiling. There is no unexplained contradiction and no evidence of private-preference feature leakage. `core.decision` constructs the network state exclusively from normalized public price mean/deviation pairs; private Pmin enters utility and teacher-label computation. `supported_decision` constructs support from geography and public price availability. Training's homogeneous preference removes a source of label ambiguity; it does not insert that preference into the input.

## 2. Accuracy and cross-entropy measure different errors

Evaluation CE is the example-weighted arithmetic mean of `-log(p_teacher)` in nats. Training evaluation gives every original saved row weight one, preserving all repeated-state multiplicities. Development mixture weights sum to one per context. Balanced accuracy is the mean recall over present teacher classes, not a class-weighted training objective. Loss during optimization is mean masked sparse logit-space CE with no class weights; invalid logits receive -1e9. Prediction masks invalid logits to negative infinity before stable shifted exponentiation. All cached teacher actions are valid.

Higher accuracy can coexist with worse CE: fewer errors may receive much smaller teacher probabilities. For normalized probabilities, on a correct prediction `CE_i <= entropy_i`. Let C be mean CE, H mean predictive entropy, and e the error fraction. Then:

- Mean CE among errors is at least `max(0, (C-H)/e)`.
- Errors account for at least `max(0, 1-H/C)` of total CE.
- Mean maximum softmax score among errors is at least `exp(-H/e)` (Jensen's inequality).

These are aggregate **bounds**, subject to floating-point reduction precision, not recovered per-example measurements. Centralized Hop 1 errors have mean CE at least 12.7212 nats and account for at least 97.6087% of loss; Hop 3 values are 13.8706 nats and 97.6539%. Their mean wrong-prediction confidence is at least 73.22% and 71.66%, respectively. Original FedAvg mean wrong-prediction confidence, measured from saved probabilities, is 61.06% and 45.73%. Thus the accuracy/CE divergence is quantitatively compatible with much more costly, confident centralized mistakes. It is not a denominator inconsistency. Hop 2 improves both training accuracy and CE, while still retaining expensive errors.

Exact new-arm CE medians, tail quantiles, class-population CE and mean incorrect-prediction confidence **were not persisted**. They cannot be reconstructed from aggregate CE, entropy and confusion matrices. They remain blank, with an explicit availability label, in the diagnostic CSV. Original-checkpoint tails and classwise CE are recovered exactly from its saved probability tables. They are not substituted for fresh FedAvg, despite nearly identical aggregate metrics.

## 3. A separate confirmed CE-reporting defect

All six centralized development summary rows (three hops × two preference populations) contain `inf`. `optimization_isolation_v1/study.py:124–127` computes CE from float32 probabilities with `np.maximum(p_teacher, np.finfo(float).tiny)`. That float64 floor becomes **zero in the float32 result** on the installed NumPy 1.26.4. Sufficiently small valid softmax probabilities underflow to zero; `-log(0)` is infinite. An isolated AST extraction of the actual persisted reporting function reproduces this failure without importing a learner or performing inference.

The published completion manifest checks identities, counts and artifacts; it does not reject nonfinite evaluation metrics. Completion therefore is not a numerical-validity certificate. The training loss itself uses stable logit-space sparse CE and is a separate path. The finite reported training means are retained, but cannot be independently recomputed for the new arms without saved logits. Exact incidence and magnitude of development underflow are unavailable.

The justified reporting correction is to compute CE directly from masked logits using log-sum-exp and verify finiteness before certifying results. Casting already-underflowed probabilities to float64, adding an arbitrary probability floor or replacing infinity with a finite number would not recover the original logit-space loss. **No correction or checkpoint reevaluation was executed in this read-only audit.**

## 4. What the optimizer comparison does and does not isolate

Within a hop, CENTRAL and FRESH_FEDAVG share verified initial weight hashes, seed42, architecture, original batch contents, labels, masks, client order and exactly 129,000 updates / 8,256,000 example presentations. Architecture is 18/50/98 → 64 ReLU → 32 ReLU → 9 linear logits; optimizer is Adam at 0.001. Training has 192 slots and 1,000 clients. The first 63 slots collect experience. Each of the next 129 slots supplies the latest 64 chronological examples for each client, in ascending client order. No random minibatch sampling occurs.

CENTRAL makes 129,000 sequential parameter updates with one persistent Adam state. FedAvg broadcasts one common global parameter vector, makes one update per client with that client's persistent Adam iteration/moments, then averages all 1,000 resulting parameter vectors equally. The accumulator is float64 and the resulting global weights are float32. There are only **129 global federated updates**. Local Adam states survive the next global rebase. Equal presentation counts cannot equate these update trajectories, optimizer histories or synchronization frequency.

The latest-64 windows overlap by 63 examples. Original examples receive between 1 and 64 training presentations; full-population evaluation still gives each saved row one vote. This shared chronology can contribute recency effects. Central terminal online batch CE is approximately 0.000052/0.000003/0.000002, whereas its final first-32-per-class diagnostic CEs range as high as 26.81/23.57/33.88. This is consistent with nonuniform fitting of old versus recent examples, but does not independently prove forgetting; the class probes are small, deliberately first-occurrence samples.

FedAvg median round-global delta / mean client-delta norm is 0.765/0.542/0.598. Local updates are not perfectly aligned, but these ratios do not identify harmful class-gradient cancellation or establish averaging as the primary failure. Only scalar norms and initial/final class probes are retained, not per-round update vectors or Adam moment alignment. Central's analogous ratio spans 1,000 sequential steps and is not directly comparable. Nonzero gradients rule out a universal zero-gradient explanation; they do not establish successful global learning.

The fitting control reports a new global version for subsequent-slot availability; it contains no physical rollout or joint pricing feedback. The fixed 500-row probe is resubstitution across all saved training slots, covers only 125 distinct client IDs and is not an independent holdout. Earlier probe evaluations can include later saved training rows, solely for reporting: they do not enter updates or early stopping. The fixed final slot, not probe performance, determines the reported checkpoint. Normalization is the inherited offline fit through February15, not a prospective January6-only fit.

## 5. Bounded conclusion and one next experiment

Centralized fitting establishes that the public input/label mapping is substantially learnable on the saved homogeneous population and that the tested federated protocol leaves avoidable fitting error. It does not establish perfect capacity, calibrated probabilities, convergence, personalized optimality or a single causal FedAvg mechanism. Development shift and private-preference ambiguity remain real, and the nonfinite CE reporting defect must be resolved before a reliable development CE comparison.

**One minimal controlled experiment, if separately authorized:** on the existing 1-hop saved population, compare the persistent-local-Adam baseline with one FedAvg arm that resets local Adam state at every global broadcast. Keep initialization, batches, seed, masks, labels, learning rate, equal-client aggregation and the 129-round budget fixed. This isolates optimizer-state persistence under rebasing; it does not test or prove averaging failure. Stable logit-space CE and retained per-example loss evidence are prerequisites. No hyperparameter sweep, longer campaign or new training is authorized or performed by this audit.
