# Performance
Tasks only, one line each: what to do next and why. Measurements go into [benchmarks.md](benchmarks.md).
- Bootstrap Stage A frontend (49 s on 12-core laptop): cut cold 720-type linking and name validation, and refresh Bootstrap.mlir at release so Stage A uses logical-core parts.
- Hybrid CPUs: measure P-cores only against all logical cores, and schedule heavier MLIR/clang parts on P-cores with lighter parts on E-cores; keep whichever builds faster on laptops.
- Cold folder check (`check Compiler`): share decoded inference across worker chunks and cache `Mlir*` link passes so cold chunks stop reloading `.inference` and relinking from scratch.
- `test Compiler native`: cut 33-worker `$Tests` codegen/linking, 10,800-function fresh MLIR body emission, and subprocess-spawning unit tests inside `Tests.test.exe`.
- `strict build full` critical path: overlap or trim Wave 2 sibling checks and `IsNewFailure` baseline reruns so pending sibling issues do not double wall time.
- Gate checks after a self-build with a changed module: reuse Stage 2's emitted functions in gate check programs instead of re-emitting functions keyed on the new executable.
- Stored test results across repos: profile `ArenaWars/Renderer`, preserve tests when rewriting stale linked homes, and avoid invalidating sibling stored verdicts on a refused gate.
- Warm served requests (`strict serve`): batch or avoid per-file `@strict_file_changed` handles in `Answer.Changed` and reuse `SourceFiles.Of` traversal on unstored failing files.
