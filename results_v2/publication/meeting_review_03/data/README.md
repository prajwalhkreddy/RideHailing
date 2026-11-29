# Source-referenced analytical data

[Review](../README.md) · [Manifest](../manifest.json)

`trip_elasticity.parquet` contains8,692,819 selected rows (Jan1–Mar15) in processed source scan order, referencing `data/processed/price_distance_sensitivity_record029/cleaned_price_distance_jan_mar_2026.parquet`. `source_row_index` is that artifact's original immutable cleaned-source position, not the replay's month/prepared-row request ID. These identities must not be joined without a verified crosswalk.

| Column | Definition / unit |
|---|---|
| source_row_index | Existing source observation identifier |
| pickup_timestamp | Source naive America/New_York civil timestamp; calendar filtering only, no elapsed-time simulation |
| weather_code | Original Meteostat categorical code, unchanged |
| hour | Original local hour |
| distance_km | Source miles×1.609344 |
| category | 0..5 follows proposed ordered categories; −1 above75; −2 invalid/negative |
| split | calibration Jan1–Feb28; development Mar1–15 |
| r_P | (source fare−Pbase)/Pbase, dimensionless |
| epsilon | Signed r_L/r_P; exact-zero/nonfinite denominator yields null |
| source_valid | Positive finite fare/distance and original≤100mile rule |
| scope | Source valid and1.5≤km<75 |
| resolved | abs(r_P)≥0.05 |
| valid | Scope, resolved and finite signed elasticity |
| positive | Valid and epsilon>0; fitting subset |

All selected observations remain present, including out-of-scope/negative values. No transformed magnitude or cap. Fare can be traced through the source identity; original raw TLC fields are deliberately not duplicated. The selected source rows' content hash and source document/code hashes are recorded in the manifest. Whole-quarter content was not hashed/read for this task; selected-row hashing avoids protected rows. Source files already had cleaning applied; raw pre-cleaning exclusion totals cannot be reconstructed from this population alone.

Histogram percentages use valid signed counts, not all trips. Positive fitting bins use inclusive extrema and a variable-width overflow tail, never fixed0.2–8 truncation. SD is population except the explicitly sample-SD January OD `std` column. Quantiles use NumPy linear interpolation. Likelihood is per-observation common-bin cross entropy; infinite held-out loss is retained for unsupported data, not numerically repaired.
