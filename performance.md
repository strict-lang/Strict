# Performance
Tasks only, one line each: what to do next and why. Measurements go into [benchmarks.md](benchmarks.md).
- A self-build with one changed source spends about 50 s before the gate (frontend 10 s, emission 13 s with a cold emission cache after every install, host lowering 6 s, linking 14 s) and the gate about 55 s (stage 2 27 s, Check programs 14 s, file checks 12 s).
