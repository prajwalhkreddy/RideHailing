# Utility interpretation

For each saved context, target maximum is the largest U1 among eligible destinations within the observation radius. Immediate achieved U1 is at the executed one-hop grid. Immediate regret is best supported one-hop U1 minus immediate achieved U1. Target regret is target maximum minus best eligible destination U1 associated with the selected first-hop action; it is not generally target maximum minus immediate achieved U1. The latter is separately saved as reachable_utility_gap.

| Hop | Mean target maximum | Mean immediate achieved | Mean immediate regret | Mean target regret |
|---|---|---|---|---|
| 1 | 0.918677356856 | 0.750839671593 | 0.167837685263 | 0.167837685263 |
| 2 | 0.971154672370 | 0.749988331362 | 0.167606467428 | 0.221162174349 |
| 3 | 0.990359543902 | 0.751553155874 | 0.167789563890 | 0.238801495575 |

For STAY, action-conditioned target is the current grid, so target regret equals reachable_utility_gap. This holds in all saved STAY rows. For 2/3-hop movements those quantities may differ. One-hop target and immediate regret coincide. Higher-radius maximum is an expanded opportunity set, not realized multi-hop travel. U1 is a modeled price-tail probability, not observed satisfaction. More movement is not intrinsically better.

Saved initial_u1 supports a same-visited-context STAY comparison on 623,971 finite-origin rows per arm; policy and STAY utilities there are exactly equal. No utility is assigned to the 29 unsupported origins. Their forced departures are retained in full-policy means. Saved one-hop regret supports the same-context greedy utility benchmark (achieved plus regret), but not that greedy policy's counterfactual trajectory. A matched rollout requires frozen initial fleet, price times and preferences, and an explicitly defined supported fallback whenever STAY lacks support. No new baseline, labels or utility values were simulated.
