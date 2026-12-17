# Performance
Tasks only, one line each: what to do next and why. Measurements go into [benchmarks.md](benchmarks.md).
- Cold folder check (`check Compiler`): share `InputOutputs`/`SureMethods`/`Mutations`/`ProductUsers` validator scans across subfolders and trim chunk worker startup and `.strictbinary` writes.
- `test Compiler native` after one edit (12.3 to 13.7 s with 12 threads: frontend 3.7, emission 2.3, lowering 1.3, tests about 2.5 s): function bodies 0.64, globals 0.5, safety 0.39 and helpers 0.39 s run over all functions for one edit, so do inlining 0.8 and struct lanes 0.45 s, the link cache is read 2 times in the main process (0.17 s each).
- `test Compiler native` from scratch (36 s with 12 threads: frontend 10.4, function bodies 5 to 5.6, lowering 4.5, clang 7.8 s): each register is an `alloca` with a zero store (5 % of the emitted text), each call loads the address of its trace text again (3 %).
- A loop that reaches GPU loops opens the GPU before it forks (`strict_parallel_forkable`, about 300 ms per process), also when no GPU loop runs: ask only whether there is a driver until a GPU loop needs it.
- `strict build full` critical path: overlap or trim Wave 2 sibling checks and `IsNewFailure` baseline reruns so pending sibling issues do not double wall time.
- Gate checks after a self-build with a changed module: reuse Stage 2's emitted functions in gate check programs instead of re-emitting functions keyed on the new executable.
- Stored test results across repos: profile `ArenaWars/Renderer`, preserve tests when rewriting stale linked homes, and avoid invalidating sibling stored verdicts on a refused gate.
- Warm served requests (`strict serve`): batch or avoid per-file `@strict_file_changed` handles in `Answer.Changed` and reuse `SourceFiles.Of` traversal on unstored failing files.
