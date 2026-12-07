# Corrected MD3 two-episode meeting review

**FIXTURE VALIDATION ONLY**

Two episodes are a methodology review, not evidence of policy convergence or superiority. Routing is NONPRIVATE equal-client FedAvg. Weather availability uses assumed 120-minute persistence. Observed minimum fares are empirical minima, not economically validated fares. Per-context exploration branch was not recorded; epsilon and action are recorded. Empirical calibration-versus-sample comparisons and matched policy controls are unavailable in these committed partitions. Private utility examples are bounded samples; public utility tables aggregate these samples and omit identifiers and preferences. Zero charging events do not establish charging-cycle coverage. Episode-boundary censoring is retained. No protected evaluation data are read by this exporter.

Visual QA: INCOMPLETE_RENDERER_UNAVAILABLE. Structural/media/link checks are mandatory; this label is not a claim of visual inspection.

[Word report](meeting_report.docx) · [Data dictionary](data/README.md) · [Provenance](provenance.json) · [Figure sources](figure_sources.json)

Restricted original diagnostic evidence (including private preference samples) is preserved in the separate lossless archive named and hashed in restricted_companion.json. This companion is NOT in the public meeting ZIP; grant access only to authorized researchers.

## Complete evidence and tables

- [data/000001/source.csv](data/000001/source.csv)
- [data/000001/passengers.csv](data/000001/passengers.csv)
- [tables/slots.csv](tables/slots.csv)
- [tables/grids.csv](tables/grids.csv)
- [tables/ewma.csv](tables/ewma.csv)
- [tables/actions.csv](tables/actions.csv)
- [tables/utility.csv](tables/utility.csv)
- [tables/losses.csv](tables/losses.csv)
- [tables/events.csv](tables/events.csv)
- [tables/sensitivity.csv](tables/sensitivity.csv)
- [tables/state_examples.csv](tables/state_examples.csv)
- [tables/exclusions.csv](tables/exclusions.csv)
- [tables/episodes.csv](tables/episodes.csv)
- [data/000001/transitions.npz](data/000001/transitions.npz)

## Figures

- [Passenger outcomes by committed slot](figures/acceptance.png)
- [Recorded sensitivity draws (bounded histogram)](figures/sensitivity.png)
- [Selected versus feasible OD actions](figures/actions.png)
- [Physical routing actions](figures/routing.png)
- [Mean sampled candidate utility by action](figures/utility.png)
- [Beginning-of-slot idle supply](figures/supply.png)
- [Beginning idle supply minus eligible requests](figures/imbalance.png)
- [Equation 5: mean across valid grids](figures/ewma_5.png)
- [Equation 6: mean across valid grids](figures/ewma_6.png)
- [Equation 7: mean across valid grids](figures/ewma_7.png)
- [Equation 8: mean across valid grids](figures/ewma_8.png)
- [Successful assignment revenue and replay reward](figures/reward.png)
- [Recorded pricing minibatch loss](figures/loss.png)
- [Replay population](figures/replay.png)
- [EV movement and charging energy](figures/energy.png)
