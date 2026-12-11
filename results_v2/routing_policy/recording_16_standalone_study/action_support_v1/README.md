Current status: [APPROVED_ACTION_SUPPORT_V1 ACTIVATED; NONPRIVATE_ROUTING_READINESS GO](activation_v1/README.md). Earlier PROPOSED/NO_GO text below is preserved as prior evidence. No training launched.

# Recording 16 action-support resolution v1

**NONPRIVATE_ROUTING_READINESS: NO_GO — methodological approval required.** Proposed support semantics are implemented and bounded-tested, but not activated. No training, model inference, vehicle rollout or protected-label access occurred.

## Root cause and denominators

Geometric executability does not imply a causal price statistic. The existing label search checks destination prices, while multi-hop paths can execute a first hop without price support. Existing geometric masks also permit unsupported STAY. Missing prices are not zero fares.

[Exact unsupported STAY identities](unsupported_stay_analysis.csv): **1,911/27,264 training grid-time contexts (7.009%)** and **2,249/88,608 development contexts (2.538%)**. Each identity is timestamp plus grid, independent of hop/preference; do not multiply these as unique requests. Identity checksums are in [consistency evidence](training_evaluation_consistency.json).

## Proposed consistent contract

[Action-support contract](action_support_contract.md) separates geographic, causal first-hop support and utility-evaluable masks. Preserve nine logits and18/50/98 states. Use their explicit intersection consistently for labels, masked CE and frozen inference; require the selected destination and its existing deterministic first-hop grid to have supported prices. Unsupported STAY remains geographically valid but cannot receive a utility-ranked label.

## Full-window effects

[Coverage summary](coverage_summary.csv), [all context coverage](support_coverage.csv), [time-of-day coverage](time_support.csv), [preference-group summary](preference_summary.csv) and [per-grid comparisons](first_hop_target_comparison.csv) cover all192 training and624 development slots,142 grids,three hop settings and six diagnostic preference groups. There are **zero empty evaluable action sets and zero omitted contexts (0%)** under the proposal.

Training target-instance coverage reduces from493,874 to484,052 at two hops and864,886 to843,649 at three hops. One-hop target coverage is unchanged. Training labels change in2,605/163,584 two-hop cases and2,783/163,584 three-hop cases; no one-hop or development labels change. These effects require approval, not a claim of improved routing. [Changed examples](changed_target_examples.csv) distinguish target utility from immediate achieved utility.

## Readiness and preservation

[Methodological decision](methodological_decision.md) states the precise pending approval. [Tests](test_results.json) validate the opt-in helper and frozen metrics. The current production/MD3 code and previous bound standalone sources/configurations remain unchanged; [provenance](provenance.json) checks their hashes. Normalization, timestamps, causal priors and prepared input fingerprints are preserved.

Next action: approve the proposed common support mask, target eligibility and explicit regret definitions; then integrate that identity into the matched runner and checkpoint/preflight bindings. Do not launch now.
