# Recording17 routing-only Equation19 — v1

New isolated18D, normalized, NONPRIVATE study. Fresh64–32–9, Adam0.001; fixed192000 historical client/slot/origin contexts with explicitly new50/25/25 preferences. No MD3 modification. Offline fixed-memory training; 500 actual equal-client FedAvg rounds,500000 local steps,32million presentations; not500 chronological slots. Persistent local Adam is retained; the negative reset experiment is not repeated.

Training-only mean/SD maxima replace retrospective February15 scaling. Finite out-of-training-range normalized development values are retained and counted, never refitted. Quantizer is implemented/tested but not run. Unsupported raw observations remain null with explicit masks and zero public encoding, never invented U1. Local outputs/checkpoints contain private research information and are mode600 under a mode700 study directory. No DP claim.

Higher-hop36D/54D are blocked: no source-supported offsets. Guide available; original paper/17 transcripts not separately accessible. No additional matrix arm starts automatically.

Frozen evaluation uses identical7384 public states for homogeneous0.5/1/1.5 and mixed1000-client utility responses. Expected policy U1 and greedy U1 are modeled values, not realized trips or observed satisfaction. Historical homogeneous FedAvg is not directly matched. Falling loss alone will not be called convergence.

- [scientific_contract.json](scientific_contract.json)
- [source_identity.json](source_identity.json)
- [geometry_reconciliation.md](geometry_reconciliation.md)
- [requirements_traceability.md](requirements_traceability.md)
- [local_memory_examples.csv](local_memory_examples.csv)
- [local_memory_validation.json](local_memory_validation.json)
- [normalization_bounds.json](normalization_bounds.json)
- [quantization_contract.json](quantization_contract.json)
- [training_population_manifest.json](training_population_manifest.json)
- [preference_protocol.json](preference_protocol.json)

## Validation and execution gates

81 distinct focused/bounded regression tests passed; final13 focused tests also passed after integration. Full-client pilot is technical validation only, not a scientific result. No other matrix arms are authorized here.

- [test_validation.json](test_validation.json)
- [equation19_validation.json](equation19_validation.json)
- [population_validation.json](population_validation.json)
- [pilot_validation.json](pilot_validation.json)
- [status.json](status.json)

Monitor manually: `cat status.json`; `tail -n 20 execution.log`; `tail -f execution.log`. Completion requires `final_validation.json` with COMPLETE; errors go to `failure.json` and `error.log`. Explicit recovery uses the same script `launch --resume`; validated current.json is authoritative, no silent fresh restart.

Pilot PASS:1000 clients,2 consecutive technical rounds and exact restored second-round comparison; all9 teacher classes, finite nonzero gradients. Pilot weights are never resumed into the scientific run. Peak RSS900186112bytes; first-round-only extrapolation about29minutes excludes full checkpoint I/O/evaluation and is not a guarantee. Worker limits:6GiB RSS,4GiB output,5GiB free disk floor,24hours,500aggregations.

- [manual_example_validation.json](manual_example_validation.json)
- [environment.json](environment.json)
- [resource_estimate.json](resource_estimate.json)
