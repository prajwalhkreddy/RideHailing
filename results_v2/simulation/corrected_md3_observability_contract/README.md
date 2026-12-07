# Corrected MD3 observability contract

**Integration update:** [Runtime capture, atomic recovery and bounded equivalence validation](integration_validation.md) passed. Opt-in use requires a scientific checkpoint after every logged slot. No campaign launched. The original freeze evidence below is retained as historical context.

Integration evidence: [equivalence](logging_equivalence_results.json), [atomic recovery](atomic_recovery_results.json), [storage](storage_budget_results.json), [schema](evidence_schema_manifest.json), [tests](integration_tests.txt), [provenance](integration_provenance.json), [committed partitions](integration_run_003/partitions/).

**Contract frozen; helper validation completed; full campaign logging readiness remains blocked on integration. No training or simulation performed.**

- [Routing observation contract](routing_observation_contract.md)
- [Frequency definitions](frequency_definition_matrix.csv)
- [Evidence schema](evidence_schema.csv)
- [Storage budget](logging_storage_budget.md)
- [Validation](validation_results.json), [test output](tests.txt), [source fingerprints](provenance.json)
- [Representative fixtures](fixtures/representative.json)

Existing independent controls demonstrate utility/action correctness, actual boundary supply and Eq5–7 behavior. They contain zero charging events, so they do not certify charging cycles. Historical online experiments supply learning summaries but not the missing full event histories. No missing historical trajectories are reconstructed here.

Read-only helper primitives classify fleet supply, validate exact state/grid transition balance, select bounded deterministic samples and independently calculate EWMA references. They are deliberately not installed into the historical runtime. The new contract requires explicit live capture points before actions, at actual vehicle events, around EWMA updates, and at checkpoint commit. Current MD3 state is18D, not the older13D OD state.

**Remaining gate:** wire the isolated observer to the corrected campaign runner, including charging/arrival events and atomic evidence commit/recovery, then prove logging-on/off and resumed equivalence with small fixtures. Existing production RNG/resume tests are regression evidence, not proof that these unwired hooks work. Passenger actual pickup waiting time remains unavailable unless actual pickup events are represented. No research assumption is introduced to fill it.

Recommended single next task: implement and validate those opt-in live capture/commit hooks in a bounded no-training fixture. Do not launch a50-episode campaign based on this contract alone.
