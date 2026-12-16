# Performance
Tasks only, one line each: what to do next and why. Measurements go into [benchmarks.md](benchmarks.md).
- Bootstrap build repeats full emission, lowering, and ThinLTO linking in Stage B after Stage A; reuse Stage A MLIR/objects or skip Stage B when sources match, and cut lld link time.
- Hybrid CPUs: measure P-cores only against all logical cores, and schedule heavier MLIR/clang parts on P-cores with lighter parts on E-cores; keep whichever builds faster on laptops.
- Cold folder check (`check Compiler`): share decoded inference across worker chunks and cache `Mlir*` link passes so cold chunks stop reloading `.inference` and relinking from scratch.
- `test Compiler native`: cut 33-worker `$Tests` codegen/linking, 10,800-function fresh MLIR body emission, and subprocess-spawning unit tests inside `Tests.test.exe`.
- `strict build full` critical path: overlap or trim Wave 2 sibling checks and `IsNewFailure` baseline reruns so pending sibling issues do not double wall time.
- Gate checks after a self-build with a changed module: reuse Stage 2's emitted functions in gate check programs instead of re-emitting functions keyed on the new executable.
- Stored test results across repos: profile `ArenaWars/Renderer`, preserve tests when rewriting stale linked homes, and avoid invalidating sibling stored verdicts on a refused gate.
- Warm served requests (`strict serve`): batch or avoid per-file `@strict_file_changed` handles in `Answer.Changed` and reuse `SourceFiles.Of` traversal on unstored failing files.
