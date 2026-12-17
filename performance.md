# Performance
Tasks only, one line each: what to do next and why. Measurements go into [benchmarks.md](benchmarks.md).
- Cold folder check (`check Compiler`): share `InputOutputs`/`SureMethods`/`Mutations`/`ProductUsers` validator scans across subfolders and trim chunk worker startup and `.strictbinary` writes.
- `test Compiler native` (41 s, 85 s with 12 threads): reuse the functions `Strict.emitted` already holds (6,272 of 10,968 are the same text, bodies take 4 s, 12 s with 12 threads), cut subprocess-spawning unit tests inside `Tests.test.exe` and shorten the 33 chunk processes (5 s) and the work around them (4 s).
- `strict build full` critical path: overlap or trim Wave 2 sibling checks and `IsNewFailure` baseline reruns so pending sibling issues do not double wall time.
- Gate checks after a self-build with a changed module: reuse Stage 2's emitted functions in gate check programs instead of re-emitting functions keyed on the new executable.
- Stored test results across repos: profile `ArenaWars/Renderer`, preserve tests when rewriting stale linked homes, and avoid invalidating sibling stored verdicts on a refused gate.
- Warm served requests (`strict serve`): batch or avoid per-file `@strict_file_changed` handles in `Answer.Changed` and reuse `SourceFiles.Of` traversal on unstored failing files.
