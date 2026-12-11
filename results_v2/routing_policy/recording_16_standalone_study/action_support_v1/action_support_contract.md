# Proposed action support contract

`RECORDING16_EVALUABLE_FIRST_HOP_V1_PROPOSED`; approval required before activation.

The nine output indices and 18/50/98 public feature dimensions remain unchanged. For action a define G(a) as geographic executability, P(a) as finite nonnegative causal mean/SD at its executed first-hop grid, and E(a)=G(a) AND P(a). An invalid geographical index has P=false; a geographically valid but unsupported grid also has P=false. Neither implies a zero price or U1.

STAY is always geographically valid. It is utility-evaluable only when the current grid has causal support. E, explicitly exposed separately from G and P, is the proposed mask for label generation, CE, inference and evaluation. Mask changes are scientific experimental inputs, not a silent alteration of the nine logits.

A reachable destination qualifies for max-U1 search only when both its own price and the first-hop grid on its existing deterministic shortest/lexicographic path are supported. Preserve the existing path; do not reroute to a different path to rescue a destination. Other intermediate grids are not executed in this decision. Ties remain maximum target U1, shortest path, lexicographic action sequence; supported STAY wins exact ties. Empty E/candidate sets fail closed.

Record selected target, target U1, path, first-hop grid, first-hop support and immediate U1 separately. Target U1 is never substituted for immediate U1. The label still maximizes distant target utility, not immediate utility; that distinction remains intentional.

Immediate regret = maximum U1 over supported executable one-hop grids minus executed first-hop U1. A nine-action classifier does not select a unique distant destination: target-opportunity regret is maximum eligible target U1 minus best eligible target U1 reachable through the predicted first action. Report that definition explicitly. Target-optimal U1 minus achieved immediate U1 is a horizon gap, not classification regret. Outputs include agreement and masked CE independently of these utilities.

No individual preference is added to state, output mask or platform-facing metric fields. Masks depend only on geography and causal prices. Restricted/synthetic preference-group evidence is labeled; shared public-state classification still cannot guarantee personalized optimality.
