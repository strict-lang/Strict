# Performance
Tasks only, one line each: what to do next and why. Measurements go into [benchmarks.md](benchmarks.md).
- Cold folder check (`check Compiler`): share `InputOutputs`/`SureMethods`/`Mutations`/`ProductUsers` validator scans across subfolders and trim chunk worker startup and `.strictbinary` writes.
- `test Compiler native` after one edit (19 s with 12 threads): all 8 chunks that reach the edited type are compiled again (3.4 s), only the one holding it has to be when its signature did not change; `Emission / reachability` and the keys of all functions 2.5 s, helpers and globals 0.9 s.
- `test Compiler native` from scratch (38 s with 12 threads): the error trace of every call is 54 of the 348 MB of emitted text (`MlirValues/Memory.strict` `Trace` and `Line`), each register is an `alloca` with a zero store; chunks 6.8 s.
- A loop that reaches GPU loops opens the GPU before it forks (`strict_parallel_forkable`, about 300 ms per process), also when no GPU loop runs: ask only whether there is a driver until a GPU loop needs it.
- `strict build full` critical path: overlap or trim Wave 2 sibling checks and `IsNewFailure` baseline reruns so pending sibling issues do not double wall time.
- Gate checks after a self-build with a changed module: reuse Stage 2's emitted functions in gate check programs instead of re-emitting functions keyed on the new executable.
- Stored test results across repos: profile `ArenaWars/Renderer`, preserve tests when rewriting stale linked homes, and avoid invalidating sibling stored verdicts on a refused gate.
- Warm served requests (`strict serve`): batch or avoid per-file `@strict_file_changed` handles in `Answer.Changed` and reuse `SourceFiles.Of` traversal on unstored failing files.
