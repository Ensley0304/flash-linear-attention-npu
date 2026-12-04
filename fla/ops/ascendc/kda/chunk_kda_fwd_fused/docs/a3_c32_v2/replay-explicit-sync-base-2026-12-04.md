# Private replay launch: explicit hardware synchronization base

The original 13-argument replay objects and evidence remain unchanged at
`/data/codex-kda-c32-replay-20261204/named-v3/replay-build`. On this turn's A3
processes, both those objects and byte-identical fresh rebuilds failed with
507015 (invalid scalar GM address), before the bulk H kernel was reached.
The unchanged original Python harness also reproduced the failure. No device
reset, service restart or shared environment modification was performed.

An independent two-group MIX diagnostic narrowed the precondition:

| diagnostic | outcome on A3 Phy-ID15 |
| --- | --- |
| block mapping + bypass write | correct AIC 0/1, AIV 0/1/2/3; blockNum=2 |
| same + 2 KiB live scalar local array, no SyncAll | passes |
| same + SyncAll, no array | 507015 |
| same + SyncAll + array | 507015 |
| same + explicit synchronization base + SyncAll + array | passes |

The target P009 SDK exposes `aclrtGetHardwareSyncAddr(void**)` in
`include/acl/acl_rt.h:5735` and `AscendC::SetSyncBaseAddr` in its basic API.
The hardware implementation of SyncAll uses FFTS cross-core instructions;
it does not initialize that base. Official context:
[sync base](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/C-API/sys_var/asc_set_ffts_base_addr.md),
[SyncAll](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/SyncAll.html).
Actual compilation/execution above, rather than documentation for another
version, is the compatibility evidence for P009.

`KDA_REPLAY_SYNC_BASE=1` now adds a **private fourteenth scalar argument** to
the diagnostic entry. Python obtains the address once on the current device;
the kernel calls SetSyncBaseAddr before its original body. `--sync-base` selects
the matching `replay_launch_sync` shim and objects. The old 13-argument entry
and shim function remain available. Public schema, host routing, CP/C64 and
all mathematical/pipe/ready/free operations are unchanged. No extra launch is
introduced. Mixing a 13-argument object with the 14-argument option is invalid.

Both A/B sides must use this same initialization. The comparison uses fresh
`replay-sync-build` baseline objects versus the explicit-sync bulk H object;
it never splices old measurements into the new A/B/A table. The original
without-sync baseline was rebuilt before this fix and all five SHA256 values
matched the archived objects exactly. This also establishes that default
BulkCopy=false did not change the old code generation.

The failure does **not** demonstrate that every previous numerical/performance
record was invalid: previous records include successful output/state checks.
It does demonstrate an omitted explicit initialization and an unreliable
dependence on prior register/runtime state, so future direct-launch sessions
must use the initialized entry. The explicit-base H1/two-chunk nonzero-state
FULL/capture/HO/H/bulk-H sequence has passed bytewise checks. Remaining gates
and timing are recorded with the bulk experiment results.

Two early independent-layout scaffold failures are retained separately:
the original probe accidentally executed AIC buffer code on AIV, fixed by a
Cube compilation guard; mixed-shape launches could observe an unwritten old
output until explicit prelaunch synchronization was added. Fixed-shape probe
entries plus input-ready synchronization pass all 24 matrix/pattern cases.
No production helper was altered to address either scaffold problem.

A separate authorized A2 diagnostic used an isolated user directory and old
objects; it timed out (124) without a result, and an external task appeared on
the same card during that attempt. It is not precision or performance evidence.
Its process exited; other users' tasks were untouched. No A2 measurements enter
the A3 table.
