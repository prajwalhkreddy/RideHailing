# Frozen evaluation attempt

No learning updates. See [recovery report](../README.md).

## Completed normalized one-hop arm

500 actual FedAvg rounds;500000 local updates;32million presentations. Fixed-source training and7384 frozen development contexts evaluated. Quantized/capacity/higher-hop arms remain unrun. No inference of convergence from loss alone.

|group|euclidean_distance|teacher_mean_u1|policy_expected_u1|policy_greedy_u1|
|---|---|---|---|---|
|H05|0.8602476779328164|0.9747714234326564|0.8914076423248792|0.8937339592816518|
|H10|0.8742424900124585|0.9157673866651554|0.7345576374320835|0.7312915713479352|
|H15|0.8941451804861503|0.801070576193032|0.5361819626871609|0.5269657917878644|
|MIXED|0.7476569303841623|0.916595202430875|0.7633887211922508|0.7614313204247758|

- [aggregation_history.csv](aggregation_history.csv)
- [evaluation_metrics.csv](evaluation_metrics.csv)
- [action_confusion.csv](action_confusion.csv)
- [response_distributions.csv](response_distributions.csv)
- [preference_utility_summary.csv](preference_utility_summary.csv)
- [final_validation.json](final_validation.json)

![equation19_loss](figures/equation19_loss.png)

![multiple_context_response_examples](figures/multiple_context_response_examples.png)

![response_and_utility_summary](figures/response_and_utility_summary.png)

![response_distributions](figures/response_distributions.png)
