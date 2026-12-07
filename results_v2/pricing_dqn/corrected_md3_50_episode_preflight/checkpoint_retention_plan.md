# Required checkpoint retention — not yet campaign-validated

Commit after every logged slot: stage diagnostics, write and verify scientific checkpoint, bind diagnostic hashes, atomically publish checkpoint and diagnostic receipt, then update recovery cursor. Retain latest, previous, one designated full-runtime milestone and best validated checkpoint (if one exists); these roles may alias. Keep one staging generation. Retire only generations absent from all role references after successful publication. Never delete historical directories.

Existing continuation_storage.publish tests cover current/previous rollback, but do not establish milestone/best role protection. Its physical guard checks reserve before and after writing. The existing multipass writer does not bind diagnostics; the corrected writer does not restore MultipassHierarchy. These paths cannot be combined by changing the save cadence alone.

On resume verify complete corrected calibration, source fingerprints, private memories, exposure IDs, learner/replay, fleet and RNG. Quarantine post-checkpoint uncommitted evidence; never duplicate a slot. Use semantic weights/optimizer tensor comparisons for Keras, not ZIP-container hashes. Prior two-slot evidence establishes this for the corrected single-pass fixture only.
