# Development turn handoff

This development chat reports **once**, immediately before its final reply, to the main coordination chat `01a22f4a-c1f5-7931-8172-9eadb5d2a937` (local host). Do not send a cross-chat message for every build, probe, or intermediate experiment. Continue authorized work within the turn without waiting for coordination replies.

The handoff states the retained source commit and any experimental candidate/fallback; the exact precision gate and same-device full-call performance numbers with sample/statistical scope; kernel and launch count; source/object/OPP or raw evidence paths; failed candidates and the reason they were not promoted; the current bottleneck; the next highest-return step; and whether work is still running. A planning or source-only audit is labeled as such and never reported as a device result. If the main chat cannot be reached, include the same complete handoff in the final reply. The eight fixed dense/varlen cases and 1.8× goal remain open until actually measured and passed.

2026-12-04 bulk-L0 phase A: device validation and same-A3 eight-case measurements
are closed; see `bulk-l0-results-2026-12-04.md`. H-only gains about 1–2%, but FULL
has no sufficiently clear net gain to promote a route. All original fused
fallbacks remain. No slot pipeline/double-head/state rewrite was attempted.
Future private replay launches must explicitly initialize hardware sync base
with the matching 14-argument ABI; preserve the old 13-argument objects/evidence.
