# L1 resident primitive and CPU Gamma feasibility

This is component evidence, not a complete forward or speed result. Actual A3
resident probe object 95ae69b716e07fae1cfe192877196c99a05cce359b7508ff740a6a33618b2175
passes random20 and random/zero/basis640, two state updates and L1 projections per
job, original FP64 dot bounds, BF16 RNE, poison and finite checks. The fixtures
are CPU-derived. The three Gamma reports use actual NPU factors but CPU recurrence;
all original mixed attention checks pass. H8 and true online Gamma FULL remain untested.

archive.json and reuse-and-gamma.json preserve raw extraction hashes. Exact local
SDK declarations and architecture implementation excerpts are in sdk-api-evidence.json.
Binary/context archives remain in ignored outputs/kda-c32-autonomous/round-state-resident.
No public route change and no 1.5/1.8 target claim.
