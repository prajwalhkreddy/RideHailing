# Bounded source excerpts

Zero-based word/document.xml paragraphs, including table paragraphs; not page numbers.

## Combined master
- XML paragraph 47: The operating region is divided into fixed-size grids G. The paper uses one-hop neighbourhoods Ng, including the current grid itself.
- XML paragraph 49: The meeting discussion confirms a proposed 3 km × 3 km grid size. The number of grid indices and feasible neighbouring/destination grids must be calculated from the selected study-area boundary.
- XML paragraph 50: Relative neighbourhood indexing for the routing network: current grid is index 1; its neighbours are indexed 2–9 clockwise starting from the left. Boundary grids may have fewer than eight neighbours.

## Recording 17 guide
- XML paragraph 69: 2. State vector and hop configurations
- XML paragraph 70: The recordings define the current routing state using dispatch-price mean μ and standard deviation σ for the represented grid positions. Each position contributes two values.
- XML paragraph 71: Neighbourhood setting
- XML paragraph 72: Grid positions
- XML paragraph 73: State dimension
- XML paragraph 74: Interpretation
- XML paragraph 75: 1-hop
- XML paragraph 76: 9
- XML paragraph 77: 18
- XML paragraph 78: 9 positions × (μ, σ)
- XML paragraph 79: 2-hop
- XML paragraph 80: 18
- XML paragraph 81: 36
- XML paragraph 82: 18 positions × (μ, σ)
- XML paragraph 83: 3-hop
- XML paragraph 84: 27
- XML paragraph 85: 54
- XML paragraph 86: 27 positions × (μ, σ)
- XML paragraph 88: s = [μ₁, σ₁, μ₂, σ₂, …, μₘ, σₘ] ; dimension = 2m
- XML paragraph 89: Use the same definition and ordering of relative grid positions in every run. The centre/current grid and neighbour positions must map consistently to the nine relative action outputs. The paper’s broader system includes additional statistics such as dispatch frequency and charging wait time; the 18/36/54 dimensions above reflect the μ/σ state representation discussed in these recordings, not every feature in the integrated paper.

## Latest meeting guidance
- XML paragraph 5: Across the three recordings, the professor is guiding the project through a sequence of research tasks. The central goal is to show that a federated neural policy can represent the collective routing behaviour of vehicles, then extend the routing model from one-hop to multi-hop decisions, and finally evaluate how privacy-related changes affect the quality of that representation.
- XML paragraph 6: First: validate whether the neural policy reproduces the distribution of actions that vehicles actually choose under the utility-based decision mechanism.
- XML paragraph 7: Second: investigate whether considering two-hop and three-hop routing options improves vehicle utility, while ensuring that the vehicle still executes a physically valid immediate move.
- XML paragraph 8: Third: evaluate privacy robustness, including whether greater privacy cost is associated with greater mismatch between the learned policy and empirical vehicle behaviour.
- XML paragraph 9: The professor’s comments are a research direction and set of questions to test. They should not be treated as proof that a particular metric, learning rate, geometry, or outcome has already been finalized.
- XML paragraph 83: The professor discussed the observed decrease in utility as preference increases from H05 to H10 to H15. One explanation is that a higher threshold (for example, μ_g > P_min) leaves fewer grid cells satisfying the preference requirement. With fewer attractive options, a vehicle may have to choose a less preferred destination. This is the meeting’s interpretation of the observed trend.
- XML paragraph 84: The professor therefore asked for multi-hop experiments. Considering additional candidate routing information may improve utility, potentially especially for H15, and may reduce the decline. This is a question for experimentation; it is not an established result.
- XML paragraph 86: Compare one-hop, two-hop, and three-hop routing under the same experimental conditions. Evaluate homogeneous H05, H10, H15 populations and the mixed population where appropriate.
- XML paragraph 87: A critical constraint from the professor: the selected next hop must be the first hop towards the destination. A vehicle cannot jump directly to a destination several grid cells away. If the policy or utility calculation identifies a farther destination or path, map that choice back to a physically valid immediate-neighbour action.
- XML paragraph 88: Before implementing higher-hop routing, settle the authoritative grid geometry, offset definitions, indexing order, path logic, and boundary handling. The discussion notes unresolved 36D/54D higher-hop definitions and a north-first versus left-first indexing discrepancy. Those details are not resolved by the recordings and must not be guessed.
- XML paragraph 93: The professor noticed cases where multiple actions had the same utility (for example, two actions both having utility 1) and asked how ties are resolved. The response in the meeting was that selection is random. The recording does not finalize a replacement rule.
- XML paragraph 94: If random tie-breaking is retained, document it and use a controlled random seed for reproducibility.
- XML paragraph 95: Alternatively, define a deterministic priority rule or represent the full set of tied optimal actions if that is compatible with the formulation.
- XML paragraph 96: Do not silently change the tie-breaking method, because that can change the teacher labels and downstream results.
- XML paragraph 104: Resolve the authoritative grid geometry, higher-hop offsets, indexing convention, path construction, and boundary rules.
- XML paragraph 105: Ensure the selected action is always the first physically valid hop toward the chosen farther destination.
- XML paragraph 106: Compare one-hop, two-hop, and three-hop under matched conditions for H05, H10, H15, and mixed populations.
- XML paragraph 107: Retain the one-hop baseline and save new experiments as separate, versioned results.
- XML paragraph 136: The recordings do not resolve the higher-hop geometry or final tie-breaking policy. The journal equations for the mean and deviation updates are now transcribed in Section 3.6.
- XML paragraph 137: Preserve existing one-hop checkpoints, labels, and results. Version new experiments separately so comparisons remain traceable.
