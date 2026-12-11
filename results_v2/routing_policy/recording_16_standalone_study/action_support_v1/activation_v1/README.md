# Activated standalone action-support contract

**APPROVED_ACTION_SUPPORT_V1: ACTIVATED.** This supersedes the earlier proposal-only status for the new configurations in this directory. No training campaign, integrated simulation or DP experiment was launched. Historical proposal evidence and configurations remain intact.

## Actual integration

`runner.run` invokes `supported_decision` for actual collection and labels when this contract is bound. Restricted partitions retain all three masks, target U1, achieved label first-hop U1, action and destination. The returned `action_mask` is the approved utility-evaluable mask; `Learner.round` consumes it in masked cross-entropy and rejects mixed/obsolete support identities. Local replay warm-up remains64 valid examples per driver.

`frozen_protocol.frozen_rows` invokes the same support decision and mask for prediction, target labels, CE and agreement. Target and immediate U1 remain separate; immediate regret, action-conditioned target-opportunity regret and horizon gap have distinct fields. No evaluation-only mask switch, price substitution, normalization change or dimension change is introduced. Nine outputs remain; inputs are18/50/98.

## Fingerprint and recovery

Semantic fingerprint:

`46ca7d9b6740ea2728d38f924d68e01834b8c53b219d2f87f0e1b0966b385f08`

[Approved specification](approved_contract.json). Exact source hashes are independently bound in each configuration. Preflight requires the same semantic identity in configuration and input manifest. Full configuration identity protects checkpoint loading; restored state additionally verifies the support identifier and fingerprint before learner restoration. Local observations reject mixed contracts. Evaluation manifests and matched-peer comparison verify support identity. Old checkpoints/configurations are not relabeled.

[Saved evidence reconciliation](evidence_reconciliation.json) verifies unchanged baseline counts:0/2,605/2,783 training label changes,163,584 diagnostic cases per hop; zero changed development labels, empty masks and omitted contexts. The support analysis was not repeated.

## Validation and readiness

[Test results](test_results.json) include real collection/checkpoint/recovery fixtures, mixed-contract rejection, actual masked-CE warm-up, frozen evaluation and existing regression tests. [Preflight validation](preflight_validation.json) checks all three actual configurations and consumed normalization bounds. [Provenance](provenance.json) records source identities.

**NONPRIVATE_ROUTING_READINESS: GO for the frozen bounded NONPRIVATE study.** No known action-support blocker remains. This is engineering readiness, not demonstrated convergence, personalized optimality, verified operational TLC availability, or permission to launch from this task. Existing assumptions about historical completion availability, development exposure and public-state personalization remain documented in the parent protocol. The full-fit-period SD rounding exceedance remains flagged outside executed boundaries; no clipping occurs.

## Exact unattended commands

From repository root, using the validated environment. Run only when execution is requested. Use these sibling output directories for the automatic matched comparison:

```sh
/Users/prajwalhk/miniconda3/envs/ridehailing-phd/bin/python -m scripts.recording16_routing_study launch --config results_v2/routing_policy/recording_16_standalone_study/action_support_v1/activation_v1/unattended_launch_configs/hop1.json --output results_v2/routing_policy/recording_16_standalone_study/action_support_v1/activation_v1/runs/hop1
/Users/prajwalhk/miniconda3/envs/ridehailing-phd/bin/python -m scripts.recording16_routing_study launch --config results_v2/routing_policy/recording_16_standalone_study/action_support_v1/activation_v1/unattended_launch_configs/hop2.json --output results_v2/routing_policy/recording_16_standalone_study/action_support_v1/activation_v1/runs/hop2
/Users/prajwalhk/miniconda3/envs/ridehailing-phd/bin/python -m scripts.recording16_routing_study launch --config results_v2/routing_policy/recording_16_standalone_study/action_support_v1/activation_v1/unattended_launch_configs/hop3.json --output results_v2/routing_policy/recording_16_standalone_study/action_support_v1/activation_v1/runs/hop3
```

Launch sequentially to honor resource limits; these are three independent commands, not an instruction for concurrent execution. Each returns after detached spawn, with `launch.json`, `status.json`, `execution.log`, `checkpoints/current.json`, `failure.json` or `complete.json` under its output directory. macOS caffeinate follows the worker. Explicit recovery uses the same command with `--resume`. A completed run rejects rerun; incompatible checkpoints reject resume.

Each worker hard-stops at192 collection slots, at most129 FedAvg rounds, automatically performs frozen evaluation, and exports CSVs. The final matching peer produces `runs/three_hop_local_ce.png`. Disk/RSS/evidence guards, exclusive locks and rolling checkpoint retention remain active. Do not extend training automatically.

## Source-verified numerical correction

Preflight detected one stored negative mean (−2.842170943040401e−14 USD), caused by cumulative arithmetic. A bounded source lookup found exactly one eligible original $0 fare at grid77 for January8 10:30 UTC. Its exact arithmetic mean and population SD are both0. The activation bundle uses those recomputed values; the original input bundle remains unchanged. This is not clipping or a fabricated zero price. [Source reconciliation](numerical_source_reconciliation.json) records identity, timestamps, original values and both hashes. All three preflights pass the corrected version.
