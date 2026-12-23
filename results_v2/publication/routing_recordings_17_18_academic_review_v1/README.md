# Recording 17–18 academic research review

**Review date: 23 December 2026. Documentation-only closeout.** This is the authoritative entry point for the current academic review; historical reviews retain their dated scope.

## Executive summary

The completed 18D/36D/54D 128–64 campaigns each reached 500 genuine NONPRIVATE FedAvg rounds. 54D has a small MIXED KL advantage against the fixed three-hop teacher; 36D has stronger action accuracy and non-STAY recall against that teacher. **18D has the highest immediate modeled expected and greedy U1 in every tested preference group.** Falling local loss does not establish useful convergence, physical improvement or observed satisfaction.

The Recording17 baseline matrix is incomplete: **E2, E3, E5 and E6 remain PENDING**. Their 36D/54D 64–32 normalized/quantized conditions cannot be replaced by 128–64 results. Privacy aggregation and robustness remain unvalidated. The full Master architecture is not complete merely because these standalone experiments finished.

## Review documents

- [Academic PDF](routing_research_review.pdf)
- [Editable Word report](routing_research_review.docx)
- [Editable meeting PowerPoint](routing_research_slides.pptx)
- [Requirement-completion matrix](requirement_completion_matrix.csv)
- [Source-required outstanding work](open_items_and_decisions.md)
- [Figure and table inventory](figure_table_inventory.csv)

## Completed and pending experimental configurations

| Experiment | Hops / input | Hidden layers | Preprocessing | Rounds | Status |
|---|---|---|---|---:|---|
| E1 | 1 / 18D | 64-32 | Normalized | 500 | COMPLETE_VALIDATED |
| E4 | 1 / 18D | 64-32 | Normalized + ten-bin midpoints | 500 | COMPLETE_VALIDATED |
| E7 | 1 / 18D | 128-64 | Normalized | 500 | COMPLETE_VALIDATED |
| 36D | 2 / 36D | 128-64 | Normalized | 500 | COMPLETE_VALIDATED |
| 54D | 3 / 54D | 128-64 | Normalized | 500 | COMPLETE_VALIDATED |
| E2 | 2 / 36D | 64-32 | Normalized | 0 | PENDING |
| E3 | 3 / 54D | 64-32 | Normalized | 0 | PENDING |
| E5 | 2 / 36D | 64-32 | Normalized + quantized | 0 | PENDING |
| E6 | 3 / 54D | 64-32 | Normalized + quantized | 0 | PENDING |

Each completed main arm has 500,000 local updates and 32,000,000 presentations, 1,000 clients and 500/250/250 preferences. Additional completed controls: the E7 inverse-round learning-rate arm and paired seed43 E1/E7 replication. Homogeneous preference scenarios are frozen evaluations of mixed-trained models, not separate training campaigns.

## Findings and interpretation

| MIXED result | 18D | 36D | 54D |
|---|---:|---:|---:|
| Expected immediate U1 | 0.774772 | 0.763474 | 0.761441 |
| Greedy immediate U1 | 0.797035 | 0.769738 | 0.764252 |
| Native teacher target U1 | 0.916595 | 0.959726 | 0.977938 |
| Native teacher first-hop U1 | 0.916595 | 0.860011 | 0.844917 |
| KL versus fixed 54D teacher (nats) | 1.575167 | 1.411380 | 1.408776 |

All means use 7,384 identical February contexts. U1 is dimensionless modeled price opportunity. Different teacher destinations, observations and labels change together; these results are not an observation-only ablation. Static target opportunity is not realized multi-step utility.

Recording16 showed near-universal STAY, poor centralized development CE despite better fit, and a negative Adam-reset action result. Stable logit-space CE repaired reporting underflow, not models. Recording17 uses a separate January-only normalizer. E4 quantization did not improve E1's development discrimination. E7 capacity improved one-hop distribution fit and U1 at seeds42 and43; this does not establish general seed robustness. The controlled 0.1/r schedule worsened outcomes and is not recommended for repetition.

## Scope and sources

The master defines CNN, passenger acceptance, OD-DQN, dispatch, private utility, EV charging and federated/privacy integration. Standalone routing uses U1-only Y, nine immediate actions and all 1,000 clients. Full integrated operation has richer state and idle/unassigned participation. No Z or DP completeness is claimed.

- **S1:** [Combined Master](../../../notebooks/plan/masterdocument/FINAL_COMBINED_MASTER_DOCUMENT_NO_CONTENT_OMITTED.docx)
- **S2:** [Recording 17 guidelines](../../../notebooks/plan/masterdocument/Final_Routing_Policy_Implementation_Guidelines_Recordings_17_Equation19.docx)
- **S3:** [Recordings 18 / 18(2) / 18(3)](../../../notebooks/plan/masterdocument/Three_Recordings_Detailed_Explanation_Updated.docx)
- **S4:** [Six-decision document](../../../notebooks/plan/masterdocument/Final_Implementation_Decisions_Six_Pending_Questions.docx)
- **S5:** [Recording 16 review](../recording_16_learning_review_v1/README.md)
- **S6:** [E1/E4/E7 verified review](../recording_17_onehop_review_v1/README.md)
- **S7:** [Distribution validation](../../routing_policy/recording_18_distribution_validation_v1/README.md)
- **S8:** [Controlled learning rate](../../routing_policy/recording_18_learning_rate_v1/final_validation.json)
- **S9:** [Seed-43 replication](../../routing_policy/recording_18_seed_replication_v1/final_validation.json)
- **S10:** [EWMA validation](../../routing_policy/recording_18_ewma_validation_v1/README.md)
- **S11:** [36D approved campaign](../../routing_policy/recording_18_multihop_36d_campaign_v1/approved_contract.json)
- **S12:** [54D approved campaign](../../routing_policy/recording_18_multihop_54d_campaign_v1/approved_contract.json)
- **S13:** [Matched three-way evidence](../../routing_policy/recording_18_18d_36d_54d_matched_comparison_v1/final_validation.json)
- **S14:** [Three-way scientific consolidation](../recording_18_three_hop_comparison_v1/README.md)
- **S15:** [Corrected MD3 two-episode evidence](../corrected_md3_two_episode_meeting_review/v1/README.md)
- **S16:** [Historical MD3 fifty episodes](../md3_fifty_episode_analysis/README.md)

The standalone original journal was not located in the bounded repository source collection. Mathematics was checked against the actual master and recording documents, which transcribe the paper; this is disclosed rather than silently substituting a different manuscript. Later approved geometry contracts supersede earlier pending geometry text. Master left-first versus historical north-first and 5,720 affected labels remain disclosed and unchanged.

## Figures and exact tables

- [Architecture and privacy boundary](figures/architecture.png) · [Editable schematic](figures/architecture_editable.pptx)
- [E1 and E7 raw client-local Y loss](figures/onehop_loss.png)
- [E1 and E4 raw client-local Y loss](figures/quantization_loss.png)
- [Nine-action model versus utility response](figures/response.png)
- [Preference-wise immediate U1](figures/immediate_utility.png)
- [All 36 fixed-teacher comparisons](figures/matched_kl.png)
- [Native teacher destination and first-hop U1](figures/teacher_gap.png)
- [Raw local loss and client variation](figures/threehop_loss.png)
- [Recording16 STAY dominance](figures/stay_dominance.png)
- [Negative Adam-reset action result](figures/adam_reset.png)
- [Controlled inverse-round learning rate](figures/learning_rate.png)
- [Paired one-hop capacity replication](figures/replication.png)
- [Approved nested observation memberships](figures/geometry.png)

- [All 36 matched KL/action comparisons](tables/matched_distribution_metrics.csv)
- [Preference-wise immediate U1](tables/matched_immediate_utility.csv)
- [Destination versus first-hop U1](tables/teacher_opportunity_gap.csv)
- [Raw 500-round curves](tables/raw_training_curves.csv) and [client/late-round diagnostics](tables/training_diagnostics.csv)
- [One-hop metrics](tables/onehop_metrics.csv), [saved memory examples](tables/memory_examples.csv), [independent response distributions](tables/response_distribution_examples.csv)
- [Learning-rate KL](tables/learning_rate_kl.csv) and [paired seed effects](tables/seed_pair_comparison.csv)
- [Campaign/checkpoint identities](tables/experiment_identity.csv)

- [Saved paired temporal summaries](tables/paired_difference_summary.csv) and [daily differences](tables/paired_daily_differences.csv). Descriptive day variation is not seed uncertainty.

## Remaining milestones and limitations

Complete the four source-required 64–32 conditions only after separate authorization. Freeze the missing privacy mechanism and parameters before DP robustness testing. Keep charging-Z and integration of these specific standalone models separate from existing bounded MD3 mechanics. Final benchmarks, EV effects, protected evaluation and observed physical utility remain incomplete.

The optional M1–M7 multi-step proposal is not mandatory Recording17–18 work and is excluded from the next-step requirements. No new proposal or approval request is made here.

## Reproduction and validation

[Numeric reconciliation](numeric_validation.json) · [Evidence and source hashes](evidence_provenance.json) · [Final document validation](final_validation.json).

The package scripts read saved evidence and generate documents only; they do not deserialize models, run inference or generate labels. Source CSVs retain their precision. Two prior publication MIXED decimals differ by at most two float64 units; the authoritative matched-source values are used here, with no six-decimal display change. Build and render tooling/version details are recorded in final validation. The 18-page PDF/Word report and 15-slide PowerPoint were rendered and visually inspected. The report embeds 10 figures and 12 editable tables; 13 figure assets and the full-precision companion CSVs are retained. Final numerical, link and source-preservation results are recorded in the validation manifest. Reproduction uses the package-local build scripts, the bundled document/presentation runtimes and the established data-analysis environment; it requires no model deserialization.

Historical datasets, experimental outputs, scientific code and checkpoints are unchanged. The root README is the only existing document updated.
