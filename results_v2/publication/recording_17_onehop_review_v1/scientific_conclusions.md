# Recording 17 — One-Hop Interim Results

E1, E4 and E7 each completed 500 actual NONPRIVATE FedAvg rounds, 500,000 local optimizer updates and 32,000,000 presentations of the same 192,000 source examples. All three use seed 42 and the same 1,000 clients (500/250/250 price preferences). This is the one-hop interim subset, not completion of the three-hop matrix.

E7 improves training accuracy from 64.27% to 71.29%; mixed-development accuracy improves from 20.77% to 34.19% (+13.4175 percentage points). Mixed frozen CE falls from 1.879179 to 1.708501 nats, and mean per-state Euclidean distance falls from 0.747657 to 0.698989. Policy-expected modeled U1 increases by +0.01138360; policy-greedy modeled U1 by +0.03560341.

E4 worsens the main loss, action classification and distribution-matching measurements. It is not uniformly worse on every U1 metric: mixed expected U1 changes by +0.0000148258, while mixed greedy U1 declines. Do not interpret this tiny expected-utility difference as a general quantization advantage.

All last 50-round slopes remain negative. These descriptive diagnostics do not establish stationary or useful convergence; no predeclared stationarity criterion, independent seeds, calibration test or closed-loop routing evaluation is present. E7 improves mean CE while extreme tails worsen (mixed p99 3.5891 versus 3.4562; maximum 10.2591 versus 7.8943 nats).

Every development scenario uses the same 7,384 fixed February16–28 contexts and 1,000 simulated utility responses per context. H05/H10/H15 are frozen evaluation preferences, not separately trained homogeneous models. The network sees public mean/SD features, not private Pmin. Utility responses come from saved raw-U1 teacher actions, not policy decisions. Modeled U1 is not observed human satisfaction.

Normalization was fitted on Jan6–17 training memories only. Finite development exceedances are retained in E1/E7; E4 uses training-fitted midpoint bins with documented saturation. Completed-trip availability remains a research assumption. North-first actions and deterministic ties remain unchanged; master left-first priority would alter 5,720 historical tie labels. The 36D/54D offset arrays and ordering remain unresolved. No Z, DP, integrated DQN or MD3 treatment was added.

Next decision: freeze an acceptable NONPRIVATE probability-matching and modeled-utility criterion, then authorize an independent-seed replication of the E1/E7 capacity contrast before treating the gain as robust or proceeding to DP. This package initiates no experiment.
