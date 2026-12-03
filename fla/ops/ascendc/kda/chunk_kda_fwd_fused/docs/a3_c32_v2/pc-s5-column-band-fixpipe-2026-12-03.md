# S5 32×16 NZ Fixpipe column-band experiment

Base `506fd392`; one variable is S5's FP32 L0C→BF16 L1 NZ write geometry. The full 32×128 MMAD and BF16 rounding remain in place. The previous 16 calls wrote one 16×16 fractal each, with `FixpipeParamsV220(N=16,M=16,srcStride=16,dstStride=32)` and L0C/L1 offset `colBand*32*16+rowBand*16*16`. The candidate writes both row fractals of one column band in one call: `N=16,M=32,srcStride=32,dstStride=32`, offset `colBand*32*16`. Target CANN 9.2.0 `kernel_struct_fixpipe.h` declares the argument order `(nSize,mSize,srcStride,dstStride,reluEn)`. The source and destination both hold each 32×16 column band contiguously in NZ order. This reduces S5's Fixpipe issue count from 16 to 8 for V128 and from 8 to 4 for quartet V64. It does not change the MMAD or GM bytes and may be hidden by other stages.

An older attempt with `N=128,M=32` covered only part of the NZ destination. It does not prove that this narrower column-band geometry works; an isolated S5→S8b ACL probe must check both row bands and all column bands before a full fused build. The existing FIX_M and PIPE_ALL, L0C short-result bank, retained Y in L1, E in a separate L0C bank, all P/C events, and the single launch remain unchanged. A probe failure or an eight-case precision/performance regression rejects this candidate. The eight-case validation scope remains B1 K=V128, H4/8×T16K/128K, dense and three-segment varlen `[0,T/8,3T/8,T]`, same FP64 threshold and same-card C64 V2 full-call timing.

The first A2 Ascend910B3/CANN9.2.0 isolated probe was compiled with `ccec --npu-arch=dav-2201` from the current `y.h` and extracted as a 71 KiB `.aicore_binary`. The existing ACL runner feeds a basis vector and general BF16 data through S5 to S8b in the same launch. Basis mode reported both row bands and all eight column bands with zero tile error and no nonfinite output; general mode reported maximum absolute error `6.10352e-5`, no nonfinite output, and all 16 tiles populated. This establishes the 32×16 NZ mapping for this isolated sequence, not the full P/C event lifecycle or complete-call performance. Probe binaries/logs are in the private A2 directory `pc-s5-band-probe/`.

## First full-kernel A/B and route correction

The first full-kernel wheel SHA256 `01c79f26cfa489de18fee431db6ec48c19e4ec17d7ac6bffa3a12c00fa36d490` changed the shared `ComputeY32` implementation, so it also changed the public `RunFixed` fallback. This wheel was useful as a controlled S5 geometry experiment but is **not** an acceptable final route. Its two embedded fused `.o` SHA256 values are `59fed6abe3073150eeca7e6f1b678da91c7490a0d7e806ad76a5c8763c17b980` and `5cc0048f15ae9e1fbf2d31cbf65b52bdb446e70a15afd18e433cfb019f9262ba`; repo/staged `y.h` SHA256 both `455b3a777d8d9f85d883118d92f23802517377e90c93efbdf738d6755c86ed50`. Eight fixed cases were bitwise identical to the FP64-validated checkpoint, no nonfinite outputs, one fused launch. On the same A2 physical device 2, CANN9.2.0, `msprof --task-time=l0 --ai-core=off`, warmup2/repeat5, all 32 occupancy checks idle, the following medians (µs) compared with the immediately preceding `506fd392` wheel and three-launch C64:

| H | T | Path | First S5 wheel | 506fd392 | C64 | First / 506 |
|---:|---:|---|---:|---:|---:|---:|
| 4 | 16,384 | dense | 2,172.94 | 2,207.36 | 2,211.86 | 0.9844 |
| 4 | 131,072 | dense | 17,187.54 | 17,527.58 | 18,996.44 | 0.9806 |
| 8 | 16,384 | dense | 2,709.98 | 2,774.84 | 2,893.42 | 0.9766 |
| 8 | 131,072 | dense | 21,563.88 | 22,040.64 | 23,198.34 | 0.9784 |
| 4 | 16,384 | three segments | 1,676.68 | 1,716.78 | 1,873.22 | 0.9766 |
| 4 | 131,072 | three segments | 13,316.38 | 13,604.28 | 16,167.00 | 0.9788 |
| 8 | 16,384 | three segments | 2,442.40 | 2,442.64 | 2,667.38 | 0.9999 |
| 8 | 131,072 | three segments | 19,412.48 | 19,309.46 | 21,485.42 | 1.0053 |

Because H8 three-segment cases failed to benefit and the default path must remain fixed, a second private wheel uses compile-time `FastConsumer` specialization. The fused kernel chooses once at entry: H8 three-segment P/C runs the original V-load ordering and original 16×16 S5 Fixpipe; the other six model routes use V prefetch and 32×16 S5 Fixpipe. `RunFixed` instantiates `ComputeY32`'s original geometry by default. This duplicates some PC device code (both fused objects grew from roughly 63 to 103 KiB), but adds no hot-loop runtime route branch, workspace, flag, or launch. This is a distinct routing/compilation experiment and requires its own full eight-case precision and performance evidence before it can be retained.

The first full-kernel raw CSV and occupancy log are in local `outputs/chunk-kda-c32-design/msprof-pc-s5-band-card2-raw.tgz`; summary and accuracy log are `pc-s5-band-card2-summary.json` and `pc-s5-band-full8.log`. Private A2 wheel/OPP and full profiler directory remain under `/home/chenlinxin/wys/codex-kda-c32-a2-verify-20261202/`.

## Final specialized route: eight-case checkpoint

The second wheel SHA256 is `cdf3cc49558523f5e036d1cf17fc960fb440b39684c81fa30d6f9f950b735738`, with embedded fused `.o` SHA256 `f3fa78346e9ebbf0dacdaa485374a66ca86a13421f42253c9c066d83730e2380` / `04d7033b88815c70934a6d10e65ba19dd329fe2d711ef5d9c94d9d444dd76e81`. Repo and staged hashes matched for the changed entrypoint (`42a42be9...`), `pc.h` (`f369ce7f...`), and `y.h` (`e6fd00b0...`). The two fused objects increased to about 103 KiB each because both PC specializations are compiled. H4 dense is the existing 2P:2C V64 quartet; the other six cases retain their 1P:1C V128/balanced-varlen mapping. Only H8 three-segment selects `FastConsumer=false` at fused entry and executes the original V-load/S5 geometry; the other six select `FastConsumer=true`. `RunFixed` retains the original `ComputeY32` geometry. The private A2 RunFixed H4/T16K smoke output was bitwise identical to the checkpoint; public default routing, C64 and CP were not changed.

All eight specialized P/C cases were bitwise identical to the FP64-validated checkpoint, no nonfinite values, and one fused launch. Same actual A2 physical device 2/CANN9.2.0, `msprof --task-time=l0 --ai-core=off`, warmup2/repeat5, every candidate one fused task and every C64 comparison three Prepare/FwdH/Finalize tasks. All 32 before/after occupancy checks were idle. Medians are complete-call Task Duration sums in microseconds. `3ff5d081` was measured twice on the same device and inputs before this experiment; the table uses its second round, while the first round is retained in the raw archive. The final wheel's C64 was measured in the same profiling run as each candidate case.

| H | T | Path | Routed C32 | Fixed 3ff round 2 | C64 V2 | Routed / 3ff | C64 / routed |
|---:|---:|---|---:|---:|---:|---:|---:|
| 4 | 16,384 | dense | 2,158.96 | 2,244.72 | 2,220.92 | 0.9618 | 1.0287 |
| 4 | 131,072 | dense | 17,108.76 | 17,817.36 | 19,012.78 | 0.9602 | 1.1113 |
| 8 | 16,384 | dense | 2,711.08 | 2,801.72 | 2,895.52 | 0.9676 | 1.0680 |
| 8 | 131,072 | dense | 21,554.42 | 22,309.02 | 23,175.14 | 0.9662 | 1.0752 |
| 4 | 16,384 | three segments | 1,683.38 | 1,737.92 | 1,896.62 | 0.9686 | 1.1267 |
| 4 | 131,072 | three segments | 13,246.88 | 13,723.88 | 16,163.52 | 0.9652 | 1.2202 |
| 8 | 16,384 | three segments | 2,381.38 | 2,421.70 | 2,712.52 | 0.9834 | 1.1391 |
| 8 | 131,072 | three segments | 19,119.38 | 19,249.80 | 21,871.06 | 0.9932 | 1.1439 |

Each median is lower than both measured `3ff5d081` baseline rounds, but the H8/T128K varlen margin is only 0.7–0.9% and should not be overinterpreted. The unexpectedly improved H8 varlen route reflects compile-time path selection and code layout together; it is not proof that removing a particular runtime branch alone saved that time. All eight cases remain well below the required C64/C32 ≥1.8, so this is a verified incremental checkpoint, not objective completion. The exact raw `op_summary` CSVs, occupancy log and per-call samples are in local `outputs/chunk-kda-c32-design/msprof-pc-s5-route-card2-raw.tgz`; the summary and accuracy/default-smoke logs are `pc-s5-route-card2-summary.json`, `pc-s5-route-full8.log`, and `pc-s5-route-runfixed-smoke.log`.
