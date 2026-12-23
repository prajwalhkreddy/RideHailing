# 21 December decision reconciliation addendum v1

This is an addendum, not an overwrite of the supplied decision document. All three named DOCX sources are present locally and were read directly from their actual `word/document.xml`. Paragraph references below are zero-based XML indices, including table paragraphs, not page numbers. The current explicit task resolves conflicts with proposals in the six-decision document. No original-paper verification beyond these supplied documents is claimed.

| Decision | Versioned status | Reconciliation |
|---|---|---|
| D1: distribution discrepancy | RETAIN FROZEN | Mean equal-context KL(q\|\|p), empirical utility responses q to model p, in nats. The decision document calls them P and Q: map P=q, Q=p. Use stable log probabilities; q=0 contributes0; positive q at true p=0 gives infinity; invalid masked mass fails. No arbitrary smoothing/clipping. This supersedes the document's smoothing request in paragraphs9 and57. |
| D2: weighting | RETAIN FROZEN | Equal-context primary; fixed legacy simulated occupancy only supplementary. Its52,000 simulated roster observations are not human occupancy, are policy-dependent and not preference-specific. See existing frozen metric decision; do not recompute weights. |
| D3: higher hops | BLOCKED | Exact ordered two/three-hop offsets, dimensions, paths and first-hop approval remain missing (decision paragraphs17-28,65; meeting paragraph88). No36D/54D builders. |
| D4: ties | RETAIN HISTORICAL | STAY,N,NE,E,SE,S,SW,W,NW; deterministic first exact maximum of unrounded raw utility. Preserve teachers. Master left-first discrepancy and5,720 tie-sensitive historical labels remain documented. New higher-hop conventions still need explicit approval; this does not silently adopt a new geometry. |
| D5: Eq5/Eq6 | REFERENCE VALIDATED | Alpha smooths successful-dispatch mean; beta smooths absolute deviation around the PREVIOUS mean, not variance or population SD. Proposal alpha=beta=0.1 is analytical only; saved integrated alpha=beta=0.3 remains unchanged. Zero-dispatch carry-forward is a proposed convention, not a journal requirement. |
| D6: learning rate | COMPLETE - NEGATIVE | For actual rounds r=1..500, set t=r-1;0.1/(1+t)=0.1/r. This exact treatment already completed500 rounds,500,000 local updates,32 million presentations. The proposed repeat in paragraphs43-61 is superseded. No repeat, extra seed, or new schedule is recommended. |

## Completed learning-rate evidence (unchanged)

| Group | Constant0.001 mean KL | Tested0.1/r mean KL |
|---|---:|---:|
| H05 | 1.654509190 | 2.075124185 |
| H10 | 1.701769082 | 2.119797617 |
| H15 | 1.823217230 | 2.164525631 |
| MIXED | 1.416334810 | 1.816476542 |

All four development KLs worsened. This is the saved seed42 treatment result, not a claim that every possible schedule is inferior. The completed two-seed capacity finding remains unchanged: normalized18D,128-64-9,constantAdam0.001 is the current tested one-hop reference, without significance or real-world superiority claims.

## Direct source locators

- [Six-decision document](../../../notebooks/plan/masterdocument/Final_Implementation_Decisions_Six_Pending_Questions.docx): paragraphs4-16 (metrics),17-33 (geometry/ties),34-41 (equations and zero dispatch),42-61 (schedule/repeat recommendation).
- [Combined master](../../../notebooks/plan/masterdocument/FINAL_COMBINED_MASTER_DOCUMENT_NO_CONTENT_OMITTED.docx): paragraphs553-557, successful dispatch reward and exact Eq5/Eq6; paragraph50, left-first indexing. It does not prescribe a zero-dispatch fallback.
- [Updated recording guidance](../../../notebooks/plan/masterdocument/Three_Recordings_Detailed_Explanation_Updated.docx): paragraphs72-80, alpha/beta and previous-mean absolute deviation; paragraph88, unresolved geometry.
- [Frozen distribution decision](../recording_18_learning_rate_v1/evaluation_metric_decision.json), [completed LR validation](../recording_18_learning_rate_v1/final_validation.json), [saved KL table](../recording_18_learning_rate_v1/kl_comparison.csv).
- [Completed two-seed conclusion](../recording_18_seed_replication_v1/scientific_report.md) and [existing geometry decision sheet](../../publication/recording_18_multihop_decision_v1/scientific_decisions.md).

The earlier geometry packet's D1-D6 labels name geometry sub-decisions, not this document's six research questions. That approval sheet remains pending; this addendum does not imply geometry approval.
