# Multi-pass continuation resource preflight

The approved repeated-exposure decision resolves the previous methodological blocker. It is recorded in approved_multipass_decision.json; the runtime implementation is not yet changed. episode_schedule.csv records all 50 episodes, preserving actual UTC/New York source boundaries and a separate cumulative exposure index.

The existing checkpoint serializer writes each retained private observation as JSON containing base64 arrays. One actual saved observation occupies 1,167 serialized bytes. The unchanged capacity is 1,000 observations for each of 5,000 drivers. At capacity, observations alone occupy approximately 5.43 GiB per generation, or 16.30 GiB for current, previous and temporary generations. This excludes model/optimizer state, timestamps, exposure metadata, replay, passenger evidence and milestones. This is a capacity projection, not a claim that all buffers are currently full or will necessarily become full.

The source checkpoint currently occupies 1,820,813,002 logical bytes. Free disk measured once: 173.08 GiB. Physical capacity is available, but the 15 GiB additional-allocation target does not cover the unchanged serializer at the configured memory capacity. A larger explicit budget or a separately validated lossless serialization change is needed before launch. No memories were truncated and no source checkpoint changed.

The original status.json and blocker.json are preserved as prior-preflight evidence. This document and storage_capacity_preflight.json supersede their unresolved-methodology explanation. No process was launched, no resume CLI is validated, and no training tests or simulations were run. Schedule assertions passed; these are not runtime continuation tests.
