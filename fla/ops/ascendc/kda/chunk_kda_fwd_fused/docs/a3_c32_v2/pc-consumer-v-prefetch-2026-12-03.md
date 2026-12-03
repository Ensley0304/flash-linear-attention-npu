# P/C consumer S4 V prefetch

Baseline `3ff5d081`, after the rejected D half handoff `0db8972b` (documentation only). This single variable moves the consumer AIV's 16 strided V GM→UB copies from after `CubeReady1` (full D) to before that wait. V is an immutable input and does not depend on D, M/A, state, or S2. The existing `MTE2_S`/`MTE2_V` waits in `CorrectValues16Batch64/128` still ensure V and D reads retire before FP32 subtraction and beta multiplication. V occupies UB `[32,36)` KiB; state uses `[0,32)`, metadata `[40,44)`, and D/work/Ccorr start at `WorkUb=44 KiB`, so no new allocation or alias. S4's BF16 handoff, VecReady1, FREE, Delta/S7, producer, C64/CP, and launch count remain unchanged.

The safe H4 quartet trace measured roughly 23 diagnostic ticks for all of S4 including V reads, and 61 ticks waiting D. This prefetch can hide at most the V-read portion of S4; it cannot alone cover the ~84 tick/chunk gap from current ~212 to the 1.8× target ~128. The trace metric `traceDWait` is reanchored after V enqueue and therefore still times the flag wait; V enqueue time is not assigned to that metric in this experiment. Only full-call profiling decides whether MTE2 overlap outweighs any new contention.

The first full-prefetch wheel (`38dee5fb137a22a9b8a8a9c5e23b646bbc91daa29604a8be583de7facf1f9315`) passed all eight checkpoint comparisons, but H8 three-segment varlen did not improve. The final experiment gates those two cases back to the original V load position; the other six prefetch. This branch is still an opt-in P/C experiment, not the public default route.

On `hostname-xttmd.foreman.pxe`, user `chenlinxin`, Ascend910B3 physical device 2, CANN 9.2.0, the gated wheel SHA256 is `ca68db593fb31bba1fbfb5800319877c495e21a938bd7d32039704f9bbc3f44e`. Its two embedded fused objects are `ff1c48af361df4ac55c44f388cc2738430076b2ae79c5403749635bd550e1f7c` and `c8f987175dc80c1000a8643cc6f751ae4a2aed0c5b938b2aaee98f411ccfad30`. Repository and staged `chunk_kda_fwd_32_pc.h` SHA256 both equal `9325167f7af7154f272f5468050dff754c78dcb47531b03ba0ef040e96329227`. A private venv and embedded OPP were used. The public host guard was unchanged; the A2 test-only shim remained inside that venv.

All eight B1/K=V128 cases, dense and `cu=[0,T/8,3T/8,T]`, were bitwise identical to the previously FP64-validated checkpoint (`max_abs=rmse=0`, no nonfinite values). This is a checkpoint comparison, not a fresh direct FP64 run. `msprof --task-time=l0 --ai-core=off`, warmup 2 and five samples, counted one fused C32 task and three Prepare/FwdH/Finalize C64 tasks per call. The profiler's 32 before/after device checks all reported idle. Medians below are microseconds; both fixed `3ff5d081` baseline rounds used the same physical device and inputs. The second was immediately after the full-prefetch round.

| H | T | Path | Gated C32 | Fixed 3ff round 1 / 2 | C64 V2 | Gated / fixed round 2 | C64 / gated |
|---:|---:|---|---:|---:|---:|---:|---:|
| 4 | 16,384 | dense | 2,207.36 | 2,247.72 / 2,244.72 | 2,236.90 | 0.9834 | 1.0134 |
| 4 | 131,072 | dense | 17,527.58 | 17,745.92 / 17,817.36 | 19,147.74 | 0.9837 | 1.0924 |
| 8 | 16,384 | dense | 2,774.84 | 2,805.32 / 2,801.72 | 2,940.64 | 0.9904 | 1.0598 |
| 8 | 131,072 | dense | 22,040.64 | 22,289.60 / 22,309.02 | 23,428.26 | 0.9880 | 1.0630 |
| 4 | 16,384 | three segments | 1,716.78 | 1,736.24 / 1,737.92 | 1,887.74 | 0.9878 | 1.0996 |
| 4 | 131,072 | three segments | 13,604.28 | 13,768.38 / 13,723.88 | 16,329.70 | 0.9913 | 1.2003 |
| 8 | 16,384 | three segments | 2,442.64 | 2,432.40 / 2,421.70 | 2,643.80 | 1.0086 | 1.0823 |
| 8 | 131,072 | three segments | 19,309.46 | 19,293.24 / 19,249.80 | 21,615.08 | 1.0031 | 1.1194 |

The six prefetched cases improve about 0.9–1.7% against the second fixed round; the two routed-back H8 varlen cases are 0.3–0.9% slower, plausibly from the residual per-chunk runtime branch or sampling/code-layout effects. Thus the gate does **not** prove a no-regression eight-case route, and no case reaches 1.8× over C64. Preserve this as an experimental checkpoint only. The initially proposed next experiment, duplicate state L1→L0B loads in S3/S8a, had already been tested in `42e87c58` and rejected in `f5bcb827`: eight-case accuracy passed but H4/T128K three-segment performance regressed 3.0%. `506fd392` does not change that dependency, so it is not repeated.

Raw evidence under `outputs/chunk-kda-c32-design`: `pc-vroute-full8.log`, `pc-vroute-card2-summary.json`, `msprof-pc-vroute-card2-raw.tgz`, `pc-vprefetch-card2-summary.json`, `msprof-pc-vprefetch-card2-raw.tgz`, `pc-3ff5-card2-summary.json`, `pc-3ff5-card2-raw-csv.tgz`, `pc-3ff5-card2-repeat-summary.json`, and `msprof-pc-3ff5-card2-repeat-raw.tgz`. Source wheel/OPP and full profiler directories remain isolated under `/home/chenlinxin/wys/codex-kda-c32-a2-verify-20261202` on that server.
