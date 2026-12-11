# Benchmarks
Measured results of speed work on Strict itself, newest first. Open tasks are in [performance.md](performance.md), other repositories keep their own numbers.

## 2026-12-11
- Processor groups (Threadripper 3990X, 2 groups of 64 logical processors): the cold `strict test Bytecode/Linking/KeptInference.strict unit` takes 18.3 to 26.9 s when the main thread starts in group 1 and 28.1 to 30.5 s in group 0, the cold `Compiler/NativeCache.strict unit` 70 to 88 s against 100 to 116 s (one thread: 110 to 115 s). A fast run has 85 collections inside pool jobs, a slow one 6.
- `FolderTypes.Repeating` (e0765b69), old and new stage alternating with the group fixed: `KeptInference` 26.0 and 26.9 s before, 18.3 and 22.2 s after in group 1; 30.0 and 30.5 s before, 28.1 and 29.7 s after in group 0. The large test allocates 137.3 instead of 141.2 million objects. Type inference of Strict's 663 files 4.3 s before, 3.1 s after, of a 285 file project with repeated type names 5.7 to 6.9 s before, 1.4 to 1.6 s after, same results.
- `ShapeTyping` settles each constant once per type (c7570948): inference of Strict's 663 files 11.3 s before, 5.0 s after, of the 285 file project 29 to 35 s before, 5.7 to 6.2 s after, same results.
- Inference and link caches carry the compiler stamp in their file name (04a404b0): first `Gemma4Benchmark` build after another executable built it 27 to 35 s before, 6 to 7 s after.
- Warm rebuilds of `Gemma4Benchmark` (355 files, GPU off, touched, A B B A): plain and windows builds alternating 11.1 to 12.2 s before, 6.2 to 7.3 s after (no native clang jobs); steady rebuild 5.7 to 8.6 s before, 3.5 to 3.9 s after. `strict Program.strict` 8.7 s before, 5.4 to 5.6 s after. Project link cache keyed by the built file's signature: touched windows build 4.0 to 4.9 s before, 3.0 to 4.2 s after.
- A tiny game with a content builder, touched windows build: 1.1 to 1.4 s before, 0.5 to 0.6 s after the builder's cache key lost its output folders (e83fc7ed).
- `CachePrune`: `obj` held 13 GB of inference and link caches (2 to 4 GB more a day), the first run cut 32067 inference files to 13861.
- Install of 2026-12-11 (e6d685c8): first stage 170 s fresh and 20 s with all 6006 functions reused, 11 checks of the new executable 308 s, second stage 106 s, third stage 180 s, 10 gate programs 42 s, cold sibling checks Ben 383 s, BenServer 16 s, DeltaEngine 240 s, DeltaEngineServer 13 s, Solver 70 s, StrictComfy 132 s; 1516 s in all.
- Parked pool threads give their processor away after 1024 pauses (`strict_yield`, bb501b64): `FormulaBatch.Failures` 137000 to 201000 candidates/s before, 345000 to 415000 after with the default pool of 128 threads, process CPU time 76 to 128 s down to 19 to 22 s; the self-build is unchanged (178.6 and 176.6 s).
- `List.Add` in a native loop (plain build): 480000 adds into a `Mutable(Number)` list take 28 ms, a calculating loop fills the same list in 1 to 2 ms; `FormulaValues` layout of 160000 cells 50 ms with `Add`, 5 ms without.

## 2026-12-10
- Pool loops for callees that handle numbers alone (fdfca224): `FormulaBatch.Failures` 24400 candidates/s before, 142800 to 151700 after (plain build, 20000 candidates, 8 rows, A B B A), the compiler keeps its 733 pool loops. The general version (branch `wip-pool-loops`): name validation 31.0 s to 11.3 s, cold link pass of a 261 type file 66 s against 37 to 41 s.
- `strict build` of strict with no source change: 101 s (second stage 52 s, check programs 39 s), 733 s before the sibling checks were skipped for it.
