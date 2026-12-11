# Existing and standalone contracts

Existing corrected MD3 remains untouched: 18D pricing DQN, seven distance-masked prices, passenger calibration V2, 169D routing classifier, private U1/U2/U3, dispatch/EV/charging, equal-client nonprivate FedAvg and historical checkpoints.

New code is isolated in `src/routing_study/`; the sole shared scientific primitive is `src.routing.operational_interface.u1`. It implements the approved Gaussian tail probability with sigma safeguard 1e-6 USD. The new learner uses the existing classifier family (64/32 ReLU, masked multiclass CE, Adam 0.001), with a separate input dimension and checkpoint identity. No routing DQN, Bellman target or artificial reward is introduced.

The standalone study disables U2/U3 rather than presenting zeros as observations. It contains no dispatch, passengers, busy-status filter, energy or charging implementation. Reference vehicles all generate a decision each round. Labels are pure maximum U1, with **no repositioning cost subtracted**, as required by the new roadmap. Physical label generation executes one edge toward the maximum-U1 destination. Frozen learned evaluation separately chooses network argmax; greedy maximum U1 remains the comparator.

The one-hop 18D input is unrelated to MD3's 18D pricing input. Two/three-hop inputs are 50D/98D on the frozen graph, based on actual reachable relative offsets; candidate counts vary by origin. Extra feature slots do not imply those destinations are all reachable. An auxiliary candidate-observation mask records zero padding and missing observations without changing the requested input shape. Missing-value aliasing remains a limitation of this feature-only representation.

## Scientific differences requiring explicit interpretation

- The roadmap explicitly says standard deviation. New standalone observations use **population SD (ddof=0)**, not existing EWMA previous-mean absolute deviation. A proposed 180-minute causal rolling window provides a moving mean; this window is a stated project proposal, not a supervisor-specified value. No old EWMA results are relabeled.
- The 80-day/10-day example would enter protected dates. The proposed development split is Jan1-Feb15 training, Feb16-Feb28 frozen evaluation; it is not 80/20 and not an independent previously unseen final test. Existing research has already exposed these months.
- Each driver has local replay. Batch/warm-up 64 means first update at that driver's 64th experience; 1,000 fleet experiences do not create 64 local observations for every driver in slot 1.
- Proposed 192 slot rounds = 12 × 16-slot episodes and 129 eligible FedAvg rounds after warm-up. Expected 192,000 experiences and 129,000 local optimizer updates for 1,000 always-observed drivers. These are schedule arithmetic, not measured completed training.
- Identical price states can produce conflicting labels for different private preferences. A fixture proves this. The requested shared state cannot identify each driver's preference. Homogeneous base-preference training is prepared; heterogeneous evaluation must be interpreted as a population-response/transfer study, not guaranteed personalized utility maximization. No preference feature is added without a new decision.
