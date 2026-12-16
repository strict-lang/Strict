# Performance
Tasks only, one line each: what to do next and why. Measurements go into [benchmarks.md](benchmarks.md).
- Cold folder check (`check Compiler`): share `InputOutputs`/`SureMethods`/`Mutations`/`ProductUsers` validator scans across subfolders and trim chunk worker startup and `.strictbinary` writes.
- `test Compiler native`: cut 33-worker `$Tests` codegen/linking, 10,800-function fresh MLIR body emission, and subprocess-spawning unit tests inside `Tests.test.exe`.
- `strict build full` critical path: overlap or trim Wave 2 sibling checks and `IsNewFailure` baseline reruns so pending sibling issues do not double wall time.
- Gate checks after a self-build with a changed module: reuse Stage 2's emitted functions in gate check programs instead of re-emitting functions keyed on the new executable.
- Stored test results across repos: profile `ArenaWars/Renderer`, preserve tests when rewriting stale linked homes, and avoid invalidating sibling stored verdicts on a refused gate.
- Warm served requests (`strict serve`): batch or avoid per-file `@strict_file_changed` handles in `Answer.Changed` and reuse `SourceFiles.Of` traversal on unstored failing files.
