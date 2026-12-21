# Recording18 E7 learning-rate comparison

Completed500 actual NONPRIVATE FedAvg rounds

Primary: equal-context KL(q||p),7384 fixed February contexts, nats. Historical E7 reconciles exactly. All raw curves retained. One seed; no significance or convergence claim.

H05: ΔKL=+0.420614995 nats; Δmean L2=+0.106442859; ΔMSE/action=+0.0181489505; Δdevelopment CE=+0.420614995; Δexpected U1=-0.0151913161; Δgreedy U1=-0.0389473644. Deltas are treatment minus reference.

H10: ΔKL=+0.418028535 nats; Δmean L2=+0.105264967; ΔMSE/action=+0.0180028774; Δdevelopment CE=+0.418028535; Δexpected U1=-0.0239512871; Δgreedy U1=-0.056134265. Deltas are treatment minus reference.

H15: ΔKL=+0.341308401 nats; Δmean L2=+0.0902802693; ΔMSE/action=+0.0153293222; Δdevelopment CE=+0.341308401; Δexpected U1=-0.0271318913; Δgreedy U1=-0.0601013897. Deltas are treatment minus reference.

MIXED: ΔKL=+0.400141731 nats; Δmean L2=+0.108386278; ΔMSE/action=+0.0174075251; Δdevelopment CE=+0.400141731; Δexpected U1=-0.0203664526; Δgreedy U1=-0.0485325959. Deltas are treatment minus reference.

Training fit Δmasked CE=+0.318752223. Compare development changes separately. Late-round slope, variability and range are in late_round_stability.csv; falling loss alone is not convergence. Modeled U1 is not observed satisfaction. No treatment selection based on supplementary weighting.
