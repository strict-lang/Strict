# Performance
Tasks only, one line each: what to do next and why. Measurements go into [benchmarks.md](benchmarks.md).
- Cold folder check (`check Compiler`): share `InputOutputs`/`SureMethods`/`Mutations`/`ProductUsers` validator scans across subfolders and trim chunk worker startup and `.strictbinary` writes.
- `test Compiler native` after one edit (24 s): 6 of the 33 chunks are compiled again (3.6 s), `FolderBuild.SeedLinks` writes the whole link cache (1.3 s), emission walks all functions although one changed (3.6 s), lowering and linking 3.7 s.
- `test Compiler native` from scratch (46 s with 12 threads): clang 8.7 s, the error trace of every call is 54 of the 348 MB of emitted text (`MlirValues/Memory.strict` `Trace` and `Line`), each register is an `alloca` with a zero store; chunks 6.8 s.
- `strict build full` critical path: overlap or trim Wave 2 sibling checks and `IsNewFailure` baseline reruns so pending sibling issues do not double wall time.
- Gate checks after a self-build with a changed module: reuse Stage 2's emitted functions in gate check programs instead of re-emitting functions keyed on the new executable.
- Stored test results across repos: profile `ArenaWars/Renderer`, preserve tests when rewriting stale linked homes, and avoid invalidating sibling stored verdicts on a refused gate.
- Warm served requests (`strict serve`): batch or avoid per-file `@strict_file_changed` handles in `Answer.Changed` and reuse `SourceFiles.Of` traversal on unstored failing files.
