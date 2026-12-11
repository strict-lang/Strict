# Performance
Tasks only, one line each: what to do next and why. Measurements go into [benchmarks.md](benchmarks.md).
- A strict process whose main thread starts in processor group 0 (Windows hands out the two groups of a 128 thread machine in turn) runs its pool loops mostly on one thread: cold file tests take 100 to 116 s there and 70 to 88 s in group 1, and are slower than with `STRICT_THREADS=1`. Find what the pool decides differently in group 0 and fix it in the runtime.
- Cold linking (623 types) and name validation (550 files) of a Strict file test run on one core and are most of its 70 s: split them per file over the pool.
- A project with repeated type names infers the same file list once per order of its files (`InferenceDisk.ChosenFiles` puts the compiled folder's types first): derive a reordered inference from the canonical one.
- Every new strict executable recompiles every file of every project once (the sibling checks of an install are cold, 4 to 6 minutes each for the big ones): narrow the stamp to the sources that can change a result (frontend for inference and bytecode, codegen for emission).
- Pool loops for callees that handle texts and objects (branch `wip-pool-loops`) speed up name validation 3x but fork loops of 2 to 5 short iterations and slow the cold frontend 1.7x: add a count threshold for bodies of unknown cost, or a probe that remembers the time per element.
- `strict build` of strict with no source change still rebuilds and reinstalls: nothing changed should install nothing. After a bootstrap the compiler stamp changes twice (`CodegenStamp.Built` hashes the builder's codegen stamp), so the first two builds recheck everything cold.
- Plain and release builds of a program still share the `base-N.o` parts, each switch recompiles them (Host clang 54 to 62 jobs): give them the flags in their name like the native C objects.
- A release build copies both 16 MB runtime ptx files and compares every kernel library each time (1.1 s of 3.6 s): skip both when their stamps are unchanged.
- The build profile has no line for reading the project link cache (decoding 221 types) and for the inference cache rewrite on a stamp change: add them, then cut the larger one.
- `List.Add` in a native loop costs about 58 ns per element against 3 ns for a calculating loop: the in-place append from the ideas.md queue removes it.
