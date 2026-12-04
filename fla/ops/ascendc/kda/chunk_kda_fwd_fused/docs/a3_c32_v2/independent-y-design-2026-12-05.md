# G3 independent Y inputs — pre-implementation contract

Base7bc423d3, fixed G1 five AB/three old; G2 branch82196cc8 retained.
Private default-false KDA_C32_INDEPENDENT_Y_INPUTS. No G2 epochs/initial-state
handshake, no numerical/layout/workspace/mapping change. Original VecReady0
is consumed before D and still orders initial-state/metadata completion.

Consumer AIV finishes both lanes' Ccorr MTE3_S, then sends Corr-only VecReady1.
The S2 owner no longer waits solve there. AIC, after D/E and O(previous), probes
the unique owner solve epoch once. A hit acquires DDR then issues M/A DMA;
a miss proceeds without polling. After Corr-ready, Ccorr DMA is issued first;
only then a miss waits solve, acquires DDR and issues M/A exactly once.
Existing LoadY MTE2_MTE1 waits for BOTH operands before L0 loading/MMAD.
Replay has immutable ready factors, so the probe is a compile-time hit.

Owner: native4*pair+(chunk&1); quartet8*head+4*(chunk&1)+((chunk/2)&1).
Expected solveEpochBase+chunk/4+1, including balanced-varlen physical pair reuse.
Existing owner MTE3_S→bypass epoch publication/DDR is unchanged. AIC uses
ReadGmBypassDCache and DDR acquisition, never cached volatile or new flags.

|Bank/bytes (KiB)|producer|last reader / reuse|
|---|---|---|
|M96–98 /98–100|AIC MTE2|Y L0A load; reused j+2|
|A100–102 /102–104|AIC MTE2|O(j) L0A load; reused j+2 after O(j) issued/retired|
|Ccorr104–112 /112–120|AIC MTE2|Y L0B load; reused j+2|
|small L0A24–26|original slot protocol|Y/O MMAD input; unchanged acquire/release|

V64 uses only4KiB per Ccorr bank, V1288KiB. All L0/L1/UB allocations unchanged.
Early M/A stays L1 only, never takes small L0A before O(previous). Its bank
belongs to j, while O(previous) uses opposite bank; O(j-2) is already drained.
Previous Y FIX global L1 exclusion remains exactly as G1. No directed-Y retry.

Startup: Vec0→D/E→probe M→Corr-only wait→Corr DMA→remaining M acquire/DMA→Y.
Steady j=1,2,3: D/E(j),O(j-1),probe M(j),input join,Y(j),Delta/state(j).
Tail: original last O and task drain unchanged. Original lag choices frozen.
Same M pipe remains serial; independent MTE2 may cover Corr/solve waiting.

FREE(j-1) can occur earlier but all producer-owned fields of j-1 were read in
iteration j-1 before Y/Delta/state completion; old-state(j-1) GM read for D(j)
completed before D-ready. O(j-1) uses resident E/A/Y only. Producer does not
overwrite State/Delta/Ccorr. FREE does not authorize overwriting consumer state.
Future producer lease already follows current solve publication, unchanged.
Fast CAV cannot emit next Vec0 until S7 receives current Delta, requiring Y's
real two-input join. Vec0/Vec1 counts,15 rotation, task-done unchanged.

Validation pending: baseline safe sparse ready observations, true M-first and
Corr-first delayed diagnostics, components/short1/2/3/5/9/16/21, nonzero legal
init, varlen reuse/poison, full-T bytewise, original mixed/FP64 receipts; A3
G1/G3/G1 warm2 repeat5 full8 and C64 ordered3-task sum. Trace-off timing,
actual objects/hashes and occupancy required. No performance claim yet.
