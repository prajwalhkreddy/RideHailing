# Independent corrected-MD3 implementation PDF audit

**Verdict: NOT_APPROVED.** 2 critical, 3 high, 7 medium, 2 low discrepancies. Counts refer to unique issues, not duplicate citations.

The original PDF is unchanged. Its figures and aggregate results are authentic, but the active sensitivity estimator/PMF and dispatch eligibility are inaccurately described. Missing master-ordering and continuous-weather qualifications prevent approval as a complete account.

## Scope and authority

31 PDF pages, 79 grouped claims, 40 equation entries (including repeated-page references), 16 figures, 40 displayed tables, and all 22 pipeline stages. This is a bounded source/evidence audit, not a new behavioral experiment. Original data download completeness and exact DOCX rendered page count remain unverified. Detailed matrices distinguish implementation, configured behavior, observed evidence, proposed methodology, and pending research.

PDF SHA256: `5481119972fd4555ec0deba0ee5fa5c580d988f835331d022653192c98bef028`.

Master SHA256: `c9598f2ed19b0523cc031d523f36cbdc1f40ce9e8393dbf0abcdd538c50a9664`.

Current Git HEAD: `12623c24e2002a1102cae09f34ca29f8ebbe9533`. Bound scientific sources match the completed experiment; initial dirty state is recorded in provenance.

## Independent numerical results

- 2 episodes  / 32 slots; 762176 OD transitions; each 18D.
- 70106 source =68845 eligible +1261 excluded.
- 18315 accepted;50530 rejected;17326 assigned;989 accepted-unmatched.
- Revenue USD389197.44592866045 = supported386287.68333333335 +fallback2909.7625953271713.
- 256 pricing updates;149312 local routing updates;32 federation rounds.
- 18176 EWMA component rows;10168 missing and 3004 observed-zero observations.
- Four station grids 28, 36, 37, 46 each record zero queue-wait observations throughout 32 slots. This includes selected grid 46; the other selected grids have missing observations.
- Two charging starts and zero recorded completions; this does not validate completed charging-cycle behavior.
- Both 16 × 142 idle-supply matrices reconcile; full fleet status sum 5000 at each boundary.
- All 16 PDF images are pixel-exact matches to recorded meeting figures; underlying transition/grid/loss totals reconcile. Historical CNN MAE/RMSE recomputed from saved predictions and labels before March 17 match to six decimals.

## Files

- [Claim register](claim_by_claim_audit.csv)
- [Equation audit](equation_verification.csv)
- [22 module contracts](module_io_contracts.csv)
- [Numerical reconciliation](numerical_reconciliation.csv)
- [Figures and tables](figure_table_validation.csv)
- [Implementation statuses](implementation_status_matrix.csv)
- [Discrepancies and missing requirements](missing_requirements.csv)
- [Prioritized corrections](prioritized_corrections.md)
- [Provenance](provenance.json)
- [Audit validation](audit_validation.json)
- [Independent calculations](independent_calculations.json)
- [Recomputed slot totals](recomputed_slot_totals.csv)
- [Recomputed EWMA](recomputed_ewma.csv)
- [Complete PDF text inventory](pdf_statement_inventory.csv)

## Tests, visuals and limits

No optimizer, inference, simulation or calibration code was executed. Offline assertions independently checked partition hashes/receipts, source populations, masks, prices, ceilings, rewards, EWMA, grid counts and historical CNN errors. Existing test files/recovery proof are supporting historical validation, not newly rerun tests. All 31 PDF pages were rendered with macOS PDFKit and visually reviewed in contact sheets; no material clipping was observed. Protected March17–31 labels were not read. Full checkpoint tensors were not loaded; receipt/manifest identities are verified.

## One next action

Prepare a versioned corrected PDF using this register, explicitly separating the active trip-level MD3 contract from the binned master formulation and recording the routing-order/weather-alignment decisions. No scientific-code correction is authorized by this audit; whether to change scientific behavior requires an explicit methodology decision. Do not retrain to repair documentation.
