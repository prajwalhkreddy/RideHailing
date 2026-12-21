# Recording18 E7 learning-rate comparison

TECHNICAL PILOT ONLY

Primary: equal-context KL(q||p),7384 fixed February contexts, nats. Historical E7 reconciles exactly. All raw curves retained. One seed; no significance or convergence claim.

H05: ΔKL=+1.59672316 nats; Δmean L2=+0.284226307; ΔMSE/action=+0.0721355467; Δdevelopment CE=+1.59672316; Δexpected U1=-0.0180608356; Δgreedy U1=-0.0366721769. Deltas are treatment minus reference.

H10: ΔKL=+1.6328335 nats; Δmean L2=+0.293287857; ΔMSE/action=+0.0734648366; Δdevelopment CE=+1.6328335; Δexpected U1=-0.0267935016; Δgreedy U1=-0.0517480864. Deltas are treatment minus reference.

H15: ΔKL=+1.55872782 nats; Δmean L2=+0.27796669; ΔMSE/action=+0.0705821362; Δdevelopment CE=+1.55872782; Δexpected U1=-0.029357339; Δgreedy U1=-0.0546430931. Deltas are treatment minus reference.

MIXED: ΔKL=+1.59625191 nats; Δmean L2=+0.332176749; ΔMSE/action=+0.0720795166; Δdevelopment CE=+1.59625191; Δexpected U1=-0.0230681279; Δgreedy U1=-0.0449338833. Deltas are treatment minus reference.

Training fit Δmasked CE=+0.772666866. Compare development changes separately. Late-round slope, variability and range are in late_round_stability.csv; falling loss alone is not convergence. Modeled U1 is not observed satisfaction. No treatment selection based on supplementary weighting.
