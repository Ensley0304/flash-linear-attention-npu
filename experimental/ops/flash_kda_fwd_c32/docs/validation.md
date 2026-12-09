# Persistent generic R1 development validation (temporary)

Base combined17618d13 full20/byte/original-mixed/performance proven externally.
Current D0 counts/metadata/raw-tail diagnostic: unbuilt WIP, not accepted.
No NPU job; .166 phy0 last HealthOK/ErrorNA/No process.

Design: docs/design.md and external PERSISTENT_GENERAL_R1_IMPLEMENTATION.md.
CPU model194 mapping cases/1,833,684jobs and1320 randomized actor traces/
4,183,808steps supports scheduler only, not24 hardware or numerical precision.
D0 packed input bytes before D1 full pipeline; D2 original mixed+same-actor wrap
and reset; D3 full20 paired raw/load proof. A probe is never FULL correctness.

Old1..16 numerical implementations stay available. This development-only file
must be removed after evidence is finalized and before production integration.


D0v1 81fa4ee6 built fd18e0ab940b, canonical MD5 lib+packed kernel PASS using
explicit extracted experimental-vendor paths. First probe failed header check:
only first32B of128B updated, remainder poison. No runtime fault/timeout;
card0 HealthOK/ErrorNA/No process afterward. Actual CANN9.2 kernel_scalar.h
WriteGmBypassDCacheImpl documents writes only offsets[0,32) per128B range.
The diagnostic header/journal incorrectly used contiguous bypass stores.
Counts at separate128B addresses and inherited ring flags already obey this.
D0v2 changes only header/journal to four uint64 words per128B line; numerical
implementation still absent. Rebuild/retest required, no D0 pass claimed.
