# Missing causal prices: non-executing decision analysis

A masks destinations without at least one valid completed observation in the preceding three-hour pickup window. Missing is NaN, never a zero fare. Graph-invalid destinations remain a separate category. The runtime's geometric action mask still permits STAY; unavailable STAY utility is not evidence of zero utility. Candidate availability and physical action feasibility must not be conflated.

B uses the cumulative same-grid completed-trip empirical mean/SD available before that decision only when the window is missing. It preserves origin geography but mixes a longer historical horizon. C uses the causal cumulative citywide distribution when the window is missing. It avoids inventing fares, but removes grid-specific price differentiation and can induce tied/artificially uniform spatial preferences. Neither candidate rule has been activated.

Recommendation: seek approval for **B (causal grid prior)**, subject to an explicit warm-start/never-observed-grid rule and fallback-specific training normalization. Keep A's strict rejection until approval. Do not automatically use C merely to eliminate empty sets. No option supplies observations at January 1 midnight without earlier source data. Do not use later records to fill that boundary.

See support_summary.csv, proposed_schedule_support.csv, time_of_day_support.csv, geographic_support.csv and boundary_support.csv for measured coverage, empty sets and STAY missingness. No performance or utility-improvement claim follows from increased data coverage. A minimum count of one mathematically permits SD=0 but does not establish reliable dispersion; the minimum-support choice remains explicit and pending.

Completion-time availability is an assumed historical replay convention, not proof of operational TLC publication availability. Grid priors incorporate earlier development-day completions causally; they are not fitted using future observations. They are diagnostic candidates, not an approved frozen test protocol.
