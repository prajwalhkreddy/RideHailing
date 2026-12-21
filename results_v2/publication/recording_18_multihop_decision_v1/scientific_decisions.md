# Scientific decision sheet

**Multi-hop launch status: BLOCKED until D1-D6 are explicitly confirmed.** Page3 of the PDF is the one-page meeting sheet. Exact source facts are in the source matrix; the alternatives below are not adopted methodology.

## D1. Exact ordered two-hop positions

Provide an ordered row/column offset list or numbered diagram. State whether origin and inner neighbours are included. No 18-cell set is currently established.

Confirmation / source / date: ______________________________

## D2. Exact ordered three-hop positions

Provide the corresponding ordered list/diagram, including origin, inner cells and target reachability. No 27-cell set is currently established.

Confirmation / source / date: ______________________________

## D3. Spatial definition or fixed dimension?

Confirm whether 18/27 positions (36D/54D) are mandatory, or whether the existing cumulative 25/49 positions (50D/98D) are intended. A feature count alone does not define a neighbourhood.

Confirmation / source / date: ______________________________

## D4. Action indexing and utility ties

Confirm north-first versus master left-first numbering, separately from equal-utility priority. Decide deterministic ties, seeded random ties, or a separately specified response rule; define exact/numerical equality. Do not retroactively relabel.

Confirmation / source / date: ______________________________

## D5. First-hop path and path ties

Specify how a distant target maps to one immediate neighbour, including the path objective, equal-path rule and multiple-target ties. Historical fewest-edges/lexicographic paths are an option, not a new approval.

Confirmation / source / date: ______________________________

## D6. Boundaries and missing prices

Define fixed-slot representation and masks for outside/unused cells and unsupported prices. Confirm target AND first-hop causal support; define empty support behaviour. No duplicated cells, invented prices, arbitrary truncation or silent remapping.

Confirmation / source / date: ______________________________

The one-hop reference recommendation is settled for this packet: normalized18D,128-64-9,constantAdam0.001. It does not authorize more training. The guide documents dimensions; the combined master documents left-first indexing; the latest meeting guidance explicitly leaves higher-hop details and a replacement tie rule unresolved. Approximate counts cannot define unique spatial offsets.

A direction-preserving permutation of output names is distinct from changing teacher tie priority. Existing active order: STAY,N,NE,E,SE,S,SW,W,NW. Master one-based clockwise-left order translates to STAY,W,NW,N,NE,E,SE,S,SW. Prior audit found5,720/192,000 labels would change if left-first tie priority replaced the current first-maximum rule. The meeting's random-tie discussion is not approval to regenerate labels.

After approval: freeze the signed ordered-offset/action/path/mask contract, implement separately versioned higher-hop state and first-hop teacher builders, and run static geometry/interface tests. Do not launch training until that contract is complete and its input/checkpoint compatibility gates pass. DP and integrated MD3 remain out of scope.
