# Corrected MD3 50-episode launch preflight

**NO-GO. No training, inference or simulation was started.** Scientific settings are recorded, but the existing fresh corrected checkpoint path and historical multipass campaign path are incompatible. This is a blocked preflight, not a launch authorization or a new training result.

- [Frozen settings](frozen_campaign_config.json)
- [Launch verdict and exact blockers](launch_preflight_results.json)
- [Checkpoint retention requirements](checkpoint_retention_plan.md)
- [Measured resource evidence and missing measurements](storage_and_resource_budget.json)
- [Development evaluation requirements](evaluation_protocol.md)
- [Source and evidence fingerprints](contract_fingerprints.json)
- [Provenance](provenance.json)
- [36 bounded regression results](tests.txt), [3 blocker reproductions](blocker_tests.txt)
- [Prepared fail-closed launch gate](launch.sh)

V2 calibration contains 105 pools. The 18→64→64→7 pricing architecture, actual seven factors, distance masks, successful-dispatch rewards, private one-hop utility and equal-client NONPRIVATE federation are unchanged. Seed42 fresh initialization is required; no historical checkpoint may seed this new campaign. January references and Jan–Feb calibration are retained. The 35 chronological eight-hour windows end March12 17:00 EDT; episodes36–50 repeat the first15 under explicit multipass exposure identity, not strict historical prospective learning.

Thirty-nine focused tests passed, including reproductions of the fresh-multipass and corrected-checkpoint incompatibilities. Passing rejection tests supports the NO-GO verdict; it does not mean campaign resume is validated. Reused observability evidence compares actual scientific tensors, replay, fleet and RNG, with zero optimizer updates. Its later serialization-hardening amendments are recorded in the original integration provenance.

The launch gate intentionally exits2 and launches nothing. Do not substitute the historical continuation command. Next single task: implement and test a separate fresh corrected multipass campaign adapter joining V2 identity guards, per-slot diagnostic commits, full-runtime role-aware retention and 18D masked frozen evaluation; resolve the 50-episode evaluation cadence before enabling selection.

Historical results, checkpoint weights and scientific runtime files were not changed. No protected labels were opened.
