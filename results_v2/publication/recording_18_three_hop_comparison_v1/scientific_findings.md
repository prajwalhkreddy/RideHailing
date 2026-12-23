# Scientific findings and limitations

## 1. Verified population and estimands

The source validation and all seven published artifact hashes match. Its nine bound campaign evaluation sources also match. This consolidation reconciles36 comparisons: three policies × three fixed teacher response distributions × four preference populations. Each comparison uses the same 7,384 UTC/origin contexts, identical nine-action masks and equal public-context weights. There is no secondary support conditioning or omitted context. Evaluation spans February16–28 New York:13 days, four decision times per day and 142 origins, 568 contexts/day. The 1,000 response counts per state encode the fixed preference population, not1,000 statistically independent observations.

KL means KL(q_teacher || p_policy) in natural-log units. CE−teacher entropy=KL. Accuracy and the confusion matrix use fractional teacher response mass. Mixed q is not replaced with its argmax. Non-STAY recall divides correct non-STAY teacher mass by all non-STAY teacher mass; balanced accuracy averages recall over represented teacher classes. [All exact metrics](tables/matched_distribution_metrics.csv) and [reconciliation](tables/metric_reconciliation.csv) are retained. No clipping, smoothing, resampling, label changes or model evaluation was needed.

## 2. Fixed-teacher comparisons

Against the one-hop teacher,18D has lowest KL and highest overall accuracy in every preference group. Non-STAY recall has exceptions:36D is highest for H05 and MIXED. Against the two-hop teacher,36D has lowest KL in all groups;54D has highest overall accuracy only for H15 and highest non-STAY recall for H10/H15. Against the three-hop teacher,36D has lowest KL for H05/H10, whereas54D has lowest KL for H15/MIXED.36D has highest overall accuracy against that teacher in all four groups;54D has highest non-STAY recall only for H15.

The matched mixed-preference results illustrate the distinctions:

| Teacher | Policy | KL(nats) | Accuracy | Non-STAY recall |
|---|---|---:|---:|---:|
|18D|18D|1.416335|34.1854%|24.0964%|
|18D|36D|1.602857|31.8527%|24.5556%|
|18D|54D|1.721476|29.1780%|23.0830%|
|36D|18D|1.561637|28.8462%|21.1207%|
|36D|36D|1.416007|39.2910%|33.3912%|
|36D|54D|1.439043|37.8927%|32.7501%|
|54D|18D|1.575167|29.2491%|22.0405%|
|54D|36D|1.411380|40.9873%|35.3756%|
|54D|54D|1.408776|38.9017%|33.8785%|

The 54D-minus36D mixed KL difference against the three-hop teacher is−0.002604 nats. Daily differences range−0.044317 to+0.029319;9 days favor54D and4 favor36D. This small mean change is not uniform temporal superiority, and the accuracy/recall changes favor36D. Comparing only the native diagonal would conflate changing policies with changing teachers.

Greedy STAY fractions are42.4837%,20.8694%,17.7004% for 18D/36D/54D. These are frozen policy action choices on public contexts, not observed vehicle movement counts. Their independence from preference group reflects the public-only network input. Lower STAY is not evidence of improved routing.

## 3. Immediate utility and descriptive temporal variation

The [12-row utility table](tables/matched_immediate_utility.csv) ranks18D>36D>54D for both expected and greedy U1 in all four preference populations. The preserved18D-versus36D findings are unchanged. Expected U1 averages the nine action probabilities against same-context raw first-hop U1. Greedy U1 evaluates the chosen first action. Neither is achieved fare revenue.

For MIXED,36D−18D is−0.011298 expected and−0.027296 greedy;54D−18D is−0.013331 and−0.032783. Both expanded policies have lower daily expected and greedy U1 than 18D on all 13 days in every group.54D−36D is−0.002033 expected and−0.005487 greedy for MIXED. Its daily ranges are[−0.004285,+0.001420] and[−0.018442,+0.005127], with12/13 and11/13 negative days respectively. Thus the smaller54D-versus36D decrement is not uniform across days.

Pairing occurs at the exact UTC/origin/preference context before grouping by New York date. The 60 summaries report equal-context mean difference, equal-day mean, empirical daily quartiles/range/sample SD and sign counts. Equal-context and equal-day means coincide here because every day has 568 contexts. These are descriptive uncertainty summaries conditional on trained checkpoints, not confidence intervals, hypothesis tests or independent-seed replications. Spatial contexts within a time and successive days may be correlated. No resampling was conducted.

## 4. Destination opportunity versus first-hop achievement

Native mixed teacher destination U1 is 0.916595/0.959726/0.977938 for 18D/36D/54D. U1 at the first hop chosen by the same private teacher is 0.916595/0.860011/0.844917. The native target-to-first-hop gaps are0/0.099714/0.133022. All preference-specific values are in the [gap table](tables/teacher_opportunity_gap.csv). Mixed teacher utility preserves each preference's action–utility pairing before averaging; it does not multiply population-average labels by population-average private utility.

Native policy-expected destination opportunity rises0.774772→0.833469→0.863963; greedy opportunity rises0.797035→0.865710→0.901736. These action-conditioned target opportunities use different candidate sets. They are not an apples-to-apples future return and do not say the vehicle reaches those targets. Physical execution remains one immediate graph edge.

**Observed mechanism:** the training target rewards first-hop decisions associated with greater current-snapshot distant U1. Those first hops can have lower current immediate U1. Eq.(19) measures teacher imitation, not an immediate-return objective. Therefore lower teacher KL and lower immediate U1 are mathematically compatible.

**Unproven explanation:** a distant target might compensate for the first-hop loss after further movement. No saved temporal path rollout, arrival price evolution or movement-cost accounting demonstrates that compensation. The larger static opportunity cannot be called a realized long-horizon benefit. Conversely, the immediate ranking alone does not establish which policy wins on a correctly specified longer horizon.

## 5. Learning evidence and convergence limits

All campaigns used 500 actual equal-client NONPRIVATE FedAvg rounds, 1,000 clients,500/250/250 private preferences, batch 64, persistent local Adam at 0.001 and one update/client/round. Original January experience identities and sampling protocol are preserved. All use 128/64 hidden widths, but input dimensions give 11,273/13,577/15,881 parameters and architecture-specific initial weights. Expanded observations and destination labels change together; neither more observations nor parameter count is isolated as the causal treatment.

| Policy | First local CE | Round 500 local CE | Last 50 mean | Last 50 SD | Final across-client SD |
|---|---:|---:|---:|---:|---:|
|18D|1.882798|0.897283|0.911926|0.008189|0.385036|
|36D|1.891525|0.828288|0.845058|0.008168|0.394789|
|54D|1.889072|0.781225|0.797936|0.008501|0.374962|

These are raw pre-update client-local Eq.(19) means, not global frozen validation losses. Last 50 slopes remain negative, approximately −0.000545/−0.000543/−0.000572 nats per round. Saved mean maximum-client gradient norms over those rounds are7.431819/14.899098/14.044574. All inspected saved metrics are finite; residual client variation and gradients do not prove convergence or instability. The 54D reported gradient maximum covers the last 50 rounds, while the prior18D/36D diagnostic maxima cover all 500; the table labels that distinction explicitly.

Different labels and class distributions prevent reading cross-arm loss rank as utility rank. Only final development policy outputs are used here, so a development convergence trajectory is unavailable. Lower local loss is evidence of improved local teacher fitting during these campaigns, not proof of globally optimal fitting, useful routing convergence or future utility improvement.

## 6. Scientific limitations and decision

- One trained seed per arm in this three-way comparison. Earlier one-hop replications do not supply matched 36D/54D seed replication.
- Repeatedly inspected February development contexts; no new untouched test population or prospective deployment evidence.
- Public states omit private preferences, so a single policy models a response mixture and cannot generally identify each driver's optimum.
- Historical north-first action/path convention is preserved despite the documented master left-first discrepancy. Selected offset sets are asymmetric; they are approved designs, not full square neighborhoods.
- January-fitted E7 normalization is reused unchanged for expanded positions, including finite out-of-range values. It is not a new multihop normalization fit.
- Raw historical fare mean/population SD and assumed completed-trip observation availability underlie the modeled U1. No driver satisfaction, actual dispatch, charging, DP guarantee, arrival-time utility or movement cost is measured here.

**Recommended next task:** resolve and freeze the [future multi-step protocol](future_multistep_evaluation_protocol.md). It must compare all three policies at each common horizon and bind time evolution, graph-edge travel, information cutoffs, utility aggregation, costs and termination before any separately authorized rollout. No further training is justified by this consolidation alone.
