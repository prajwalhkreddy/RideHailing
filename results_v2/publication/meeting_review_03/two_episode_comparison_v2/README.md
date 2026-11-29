# Preserved failed first revised training attempt

The two original reset/restoration defects were corrected; 24 focused and 22 historical tests passed. The first real-data slot reached its first pricing optimizer step, which failed before applying gradients: the masked target was float64 while network Q was float32. No successful pricing update or completed training slot was recorded. Routing/local work in this interrupted attempt is not a completed experiment result.

[Exact failure](blocker.json), [execution log](execution.log), [configuration](configuration.json), [tests](tests_final.log), [historical regressions](historical_regressions.log).

No checkpoint was produced. Passenger rows were not persisted before this failure; this evidence limitation is explicit. The retry persists rows immediately after physical slot completion, before optimizer updates. A dtype cast to the network dtype preserves the specified squared Bellman objective; a real optimizer-step regression now covers it.

The fresh retry is stored separately in [version 3](../two_episode_comparison_v3/README.md). No historical artifacts were overwritten.
