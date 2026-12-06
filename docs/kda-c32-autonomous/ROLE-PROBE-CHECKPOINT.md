# S2 actual per-core PMU and pending sparse waits

The production main20 control is frozen at
`9011ac0b093ffdddf5137c522ce8e274e5dd4892`, package-v5. This diagnostic
checkpoint does not change the production mathematical headers or objects.
S2 has not received coordinator acceptance; S3 has not started.

The normal control passed 26 whole / 156 head / 2760 original-mixed windows,
NF0, and bytewise old20 = Core20 = accepted S1 attention. All 2939 raw tasks,
572 ordered complete C64 triples and 1170 measured samples remain available.
Original eight minimum complete C64/Core20 ratio is 1.8512467871392368.
Original accepted FP64 tensors are reused with exact file/input/executor/rule
SHA checks, not described as freshly recomputed CPU goldens. Real24 is pending
hardware, explicitly authorized by the user; 20/24 variants compile.

Local evidence root:
`C:/Users/w00929470/Documents/ChatGPT/flan/outputs/chunk-kda-c32-design/autonomous-coreplan-20261206`.
See `S2-control-and-role-checkpoint.md`,
`main-v5/main-control-v5-frozen/main-control.json`, `performance.csv`, both
complete original `main-v5/raw/*op_summary.csv`, and `main-v5/accuracy/`.
The `.pt` containers remain on A3 with exact SHA/path receipts.

## PMU actually captured

`role-pmu-task-block-v5b` is one exact H8/T131072 CU
`[0,16384,49152,131072]`, raw seed20261201/input/flags unchanged.
Public frozen20/Core20/C64 are in the same physical2 process/session.
`--task-block=all --aic-mode=task-based --aic-metrics=PipeUtilization`
produced 113 context and 5900 true per-block records, not replicated aggregate
rows. Every record is assigned; physical ID and logical block/subblock are
in the same hardware record. C64 Finalize is 20 AIC, no AIV on this actual
platform. C32 is 4 score AIC,16 state/output AIC,40 Prepare/Solve AIV.

`decode_role_pmu.py` uses the actual P009 decoder and actual stream expansion
DB. `summarize_role_pmu.py` preserves all cycles and separately reports
per-role total pipe core-us, mean per core, longest core and frequency-ramp
records. Never add overlapping pipes/roles into a makespan. Converted numbers
use actual sampled stable1650MHz and HWTS50.005001MHz; no reverse inference
from aggregate task duration. Metric-on times are diagnostic, not formal speed.

`role-v1/path-map.json` maps all 447 downloaded original archive paths to short
Windows paths. Exact raw FFTS SHA256:
`03c39691fba9c824392c7f3c320e9f42c5f9db1e4a632e832c568adb89b99d6a`.
Run the independent standard-library verifier:

```text
python scripts/kda_c32_autonomous/verify_role_archive.py --path-map <local-root>/role-v1/path-map.json --output <new-receipt.json>
```

It independently checks all6013 records /101769 scalar fields,5900 derived
rows, and rejects missing raw records / altered physical mappings. Core20
block median AIV Vec=.468, Scalar=.4066; score AIC MAC=.0787,
Scalar=.3760; state/output AIC MAC=.1472, Scalar=.8642. Scalar polling is
included, so these ratios alone do not prove Scalar or Vec bound.

## Independent full-forward wait diagnostic: not NPU accepted

`generate_role_probe.py` copies the exact canonical full H8 CU body. The
protected DMA/MMAD/FIX/event/publication API sequence is asserted equal.
All original all-L1 FIX_MTE1/FIX_MTE2 guards and final-reader FREE stores
remain in place. Host shares `MakeConfig` and `KdaC32Core::Select`, actual
20/40 device count is checked,14-argument hardware-sync launch is used.
Only raw model inputs enter; no host mathematical factors are supplied.
The private diagnostic output pointer repurposes an unused final pointer
only for this export=false test, never a production ABI change.

Six actual readiness/lease waits have deterministic sparse sampling:
`chunk<2 || chunk%64==0`, using the concatenated/global C32 chunk coordinate
(`Job.chunk`), not the sequence-local `Job.local`. This samples the first two
global chunks and each64th global chunk. For this exact fixed case, sequence
starts0/512/1536 all coincide with64-boundaries; the second chunk of sequences
1 and2 is not specially sampled. All job/wait call counts remain explicit.
Maxima are sampled maxima, not whole-run maxima.
The exact poll/throttle loop is preserved; counters are local and dumped
only after each actor completes. SYS_CNT ticks are retained without
assuming AI Core GHz or subtracting different actors' clocks.

v1 compiled but not run; v2/v2b captured an invalid statistic layout:
DAV2201 `WriteGmBypassDCache` writes only offsets[0,32) in each128B
range, per actual SDK `asc/impl/basic_api/kernel_scalar.h:129`.
v2b actual stats are preserved. v3 fixes the layout to four uint64 values
per128B line, leaves all holes as checked canaries. v3 full objects:

- off: `6262d55b6d1124eb00ee0e0246065f4b8d6a729e242c4d1d388942bbe938e989`
- trace: `4d46bc58c8b0cc7114f4b31397cc349e6508ffb6d0570693a6e71cc9f219aab7`
- bridge: `862cd8991f709245b76e26c8b45937fe1e221615ce5b46cd9ca714ea3db1e580`

v3 physical2 failed at SetDevice with507033/E39007, before a diagnostic
kernel launch. All16 A3 chips then became occupied by foreign Python jobs
3142475..3142490 at100% AICore; no reset or foreign cleanup attempted.
The subsequent physical4 bounded idle precheck opens no NPU context while
waiting. Do not classify the unvalidated v3 output or waits as passing.

Once stably idle, use `run_public_core_control.py --role-probe-build <v3>`
with the frozen package-v5 and fixed role matrix. Required gates are
bytewise off/trace/off = production/S1 attention, original mixed/NF0,
all guards and actual job/actor counts, plus off/trace/off perturbation.
Then archive actual counters and all raw tasks. No new main26 measurement
is needed merely to fill this missing diagnostic gate.

Remote root: `/data/codex-kda-c32-coreplan-a3-20261206`.
Production core, valid PMU, failed candidates and pending diagnostics have
separate paths/identities. No S2 final acceptance or original goal completion
is claimed by this checkpoint.

## Main-control delivery update

The coordinator explicitly separated the extra wait diagnosis from main S2
acceptance. The main20 block is ready for independent acceptance; the pending
diagnostic does not indefinitely gate S3. S3 still requires the coordinator's
explicit main-control acceptance first. Real24 remains pending by the user's
decision.

`freeze_core_control_handoff.py` archived the exact9685 Git blobs at9011ac0,
the existing complete build tree/generated inputs/third_party/history (20318
file or symlink records), compiler identities and actual measured wheel,
without rebuilding. Every production source matches9011ac0; only the current
extra-diagnostic runner differs in that measured source tree.

Delivery root: `C:/Users/w00929470/Documents/ChatGPT/flan/outputs/kda-c32-s2-v5`.
It contains the actual17545253B wheel (SHA ea593098...),987 RECORD/49object
local verification, source/build archives and `source-build-wheel-binding.json`.
The actual SDK `data_struct_size_constant.py` and `struct_decoder.py` are
downloaded, SHA respectively297f434b... and a1b42913...; actual SDK uses
`=4HQ4HQ12Q` and `=4HQ2HBBHLHH12Q`, both128B. Actual A3 is little endian,
so the independent '<' decoder is byte-equivalent, not a native-aligned 'L'.

`index_tensor_storages.py` independently opened all26 actual containers
(14.9756GB) and44 unique original input/FP64 containers (15.7052GB), using
restricted pickle metadata and streamed actual ZIP storage bytes, no torch
import/NPU context. All actual/frozen/C64/FP64 logical storage hashes and all
seven actual input hashes agree with prior receipts. `actual-storage-index.json`
includes exact member/key/dtype/shape/stride/offset/bytes/file and storage SHA
chains, with original remote paths. Large tensors remain immutable at source;
they were not redumped or copied into another giant package.

Extra wait v3c did execute35 calls and pass output bytewise original/production,
original whole mixed, NF0, all60 actor/job counts and stats/output/workspace
canaries. However msprof reported the application terminated by signal9 after
writing its actual result. Device task raw data/op_summary is missing. This is
an incomplete rejected diagnostic profile, not a valid kernel perturbation
measurement. The cause of signal9 is unproven. Original actual stats and logs
are retained in `role-extra-checkpoint-v2.tar.gz` / its path map. The strict
analyzer rejects missing task CSV; `--stats-only` is explicitly a rejected-profile
inspection mode with null kernel times and all_raw_tasks_accounted=false.

The next private driver records the shell's actual app exit code, explicitly
unloads its own private binaries and requires clean exit + complete task CSV.
That v3d process only reached the bounded CPU idle precheck because all16 chips
became occupied again; the precheck was stopped at the coordinator's explicit
offline-only instruction, with PID/starttick recorded. No NPU context was held
waiting, and no main-control NPU cases were repeated.
