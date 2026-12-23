# Future horizon-consistent routing evaluation — decision draft

**Status: NOT APPROVED FOR EXECUTION. No rollout, inference, training or new teacher labels were generated for this review.** The next task is to freeze the unresolved decisions below, then implement a separately authorized bounded frozen-policy evaluation. Falling loss or better distant-teacher imitation does not authorize an integrated campaign.

## Frozen evidence that can be reused

- The three completed seed42 policies, 18/36/54 inputs, hidden layers128/64, and nine immediate actions. Existing normalized features contain mean/population SD, not private preferences. Use the existing frozen normalization, action ordering and causal support contracts without refitting.
- The 142-grid graph, selected ordered offsets and historical fewest-edge/lexicographic path infrastructure. Expanded observations and candidate destinations do not permit a multi-cell physical jump. The historical north-first convention and its documented master left-first discrepancy remain explicit.
- The matched 7,384 February16–28 public contexts, three private preference multipliers0.5/1/1.5 and the0.5/0.25/0.25 mixture. These are development data already examined repeatedly; another result on them is exploratory, not an untouched prospective holdout.
- Saved historical price snapshots:180-minute causal windows, raw USD mean and population SD(ddof0), snapshot timestamps and observation cutoffs. [Availability inventory](causal_source_availability.json) and [timestamp coverage](tables/future_price_availability.csv) describe the bundle without regenerating prices. Snapshots satisfy cutoff≤snapshot time; this is the existing completed-trip availability assumption, not verification of operational TLC publication latency.
- The source bundle spans January and February **New York dates**. Its final timestamp is March1 in UTC but February28 locally. No March protected labels were opened. Historical graph construction has broader January–March lineage; do not characterize the geometry as a newly fitted prospective January-only graph.

## Required temporal and path records

For each arm, common starting context and preference, store origin, decision UTC time, available observation cutoff, raw state, masks, probabilities, chosen immediate action, actual graph edge, departure/arrival UTC times, selected/path targets if any, price snapshot identities at each decision and outcome time, elapsed time, cumulative cost, and termination reason. Preserve local calendar features separately.

At decision time t, the policy can use only snapshots available by t. Later historical snapshots may be used as outcomes when their time arrives; they may not be inserted into the earlier network state or used to select its path retrospectively. Price-window construction must remain the frozen180-minute/population-SD definition. Replacing it with EWMA mean/absolute-deviation inputs would change the scientific treatment and is outside this proposal.

Each movement must traverse an existing graph edge. Shortest/lexicographic candidate paths are already defined, but **edge travel durations and the timing of STAY are not established by the static experiment**. The coverage diagnostic at+30/+60/+90 minutes only asks which timestamps exist; it does not approve one edge per30 minutes. Establish an authoritative time/edge mapping before choosing the required future observations. Missing observations at intermediate locations must be audited; current target-and-first-hop support does not guarantee every future path location has price support.

## Estimands to freeze before implementation

Let x_k be the actual reached grid, t_k its arrival/evaluation time, and g the private preference group. Define u_g(x_k,t_k) using the **unchanged** raw U1 formula and causal mean/population SD at that time. U1 is a modeled tail probability, not dollars, realized passenger service, or observed satisfaction.

Two different scientific quantities must not be conflated:

1. Terminal opportunity: T_H = u_g(x_H,t_H), H∈{1,2,3}.
2. Cumulative net score: J_H = Σ[k=1..H] w_k u_g(x_k,t_k) − λ Σ[k=1..H] C(edge_k,t_k).

If discounting is selected, define w_k = γ^(k−1), or an explicitly approved elapsed-time discount. Neither γ nor λ, the cost function C, nor a conversion between USD/time and dimensionless U1 is supplied by these results. **No numerical value is selected here, including zero cost or γ=1.** A cumulative U1 sum is an exposure/opportunity score; it is not expected revenue and may repeatedly count opportunity without a service model. Terminal U1 avoids that summation but answers a different question.

Compare every policy at the same H, starting context, preference and timing convention. Report the H=1/2/3 matrix; comparing18D at H1 with 54D at H3 alone changes both policy and outcome horizon. Any native-teacher benchmark needs a separately frozen horizon-consistent definition; static destination teachers are not future-optimal oracles.

## Unresolved decision register

| ID | Decision required | Why it cannot be inferred from current evidence |
|---|---|---|
| M1 | Primary outcome: terminal U1 or cumulative score; reporting of the secondary outcome | Eq.(19) trains action imitation, not a multi-step return. |
| M2 | Edge travel durations, STAY duration, horizon in actions versus elapsed time, arrival/snapshot alignment | Static contexts and path edges have no executed time trajectory. Do not silently interpolate or carry prices forward. |
| M3 | Greedy versus probability-weighted policy execution and exact replanning rule | The network returns nine first-hop probabilities, not a unique distant target. A committed path cannot be inferred from one action when several targets share it. If sampling is requested, freeze independent evaluation seeds and pairing; none are chosen here. |
| M4 | Movement cost source, units, charging/energy exclusions and any utility conversion coefficient | Existing standalone U1 omits these costs. Importing a cost from a different model without a unit-compatible contract would change the estimand. No charging Z or MD3 integration is proposed. |
| M5 | Discount convention/parameter and whether/how intermediate U1 is counted | No approved multi-step objective or calibrated discount is present. |
| M6 | Fixed evaluation dates, admissible common starts, future-source completeness and termination | Freeze before reading new outcomes. Specify H completion, no-support, unavailable future prices, dataset end and path failure; report each count. Never silently continue with stale data, drop failures, impute utility or compare different denominators. |
| M7 | Decision criterion and replication scope | Define meaningful utility improvement, uncertainty reporting and independent training/evaluation seed requirements before claims. Thirteen correlated development days do not replace model-seed replication. |

## Gates and preservation

First approve M1–M7 and bind the exact three checkpoint/source hashes. Then, in a separate task, verify all required future timestamps and actual path/arrival support without protected-label access. Reject the run on a provenance mismatch. Freeze common eligibility and explicit treatment of terminated paths before calculating performance. If a common complete-case subset is approved, show retained and excluded context identities and compare all arms on precisely that subset; provide failure counts separately.

Report future results as frozen-policy historical replay unless truly prospective data availability and a held-out evaluation protocol are established. No model refit, teacher relabeling, DP, charging Z, pricing-DQN or integrated MD3 change follows automatically from this draft.
