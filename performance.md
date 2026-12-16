# Performance
Tasks only, one line each: what to do next and why. Measurements go into [benchmarks.md](benchmarks.md).
- Hybrid Intel P/E laptops: measure P-cores only against all logical cores, and pin heavy user MLIR/clang parts to P-cores with runtime/places parts on E-cores; keep whichever builds faster.
- Cold folder check (`check Compiler`): share decoded inference across worker chunks and cache `Mlir*` link passes so cold chunks stop reloading `.inference` and relinking from scratch.
- `test Compiler native`: cut 33-worker `$Tests` codegen/linking, 10,800-function fresh MLIR body emission, and subprocess-spawning unit tests inside `Tests.test.exe`.
- `strict build full` critical path: overlap or trim Wave 2 sibling checks and `IsNewFailure` baseline reruns so pending sibling issues do not double wall time.
- Gate checks after a self-build with a changed module: reuse Stage 2's emitted functions in gate check programs instead of re-emitting functions keyed on the new executable.
- Stored test results across repos: profile `ArenaWars/Renderer`, preserve tests when rewriting stale linked homes, and avoid invalidating sibling stored verdicts on a refused gate.
- Warm served requests (`strict serve`): batch or avoid per-file `@strict_file_changed` handles in `Answer.Changed` and reuse `SourceFiles.Of` traversal on unstored failing files.
