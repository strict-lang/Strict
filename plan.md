# Handoff (2026-11-30, 22:00, written for the agent taking over)
Done this evening (committed, installed by the staged self-build, nothing pushed): a member's `value.Bits` constraint is read after its own `with` (bugs.md), the nightly run also tests natively, the trait candidates are computed once per build into `typeIndex` (`MlirTraitIndex`), the keys hash each instruction once (`CallGraph.Hashes`), and the emission cache file is appended instead of rewritten (`EmissionFile`). Module identical in every comparison.
Next (performance.md, the "Emission of a fresh big build" line): `MlirCallees.Call` per phase (1.9 s of a 6.1 s main thread: native helper lookup and KindOf), `Targets` twice in CallGraph (0.17 s, small). Not measured: a served warm rebuild after a one-line edit, and programs other than the compiler.
Measuring here: fresh emissions swing 7 to 12 s with the other agents' load; per-phase numbers of alternating runs (`obj/ab.sh`) or CPU samples (`obj/prof/prof.py`, keep the capture under a minute, a loaded machine made a 357 MB report that took 35 minutes). A rebuild with a few new keys is simulated by cutting the last entries of `Compiler/obj/Strict.emitted` (`obj/edit.sh`).

# Earlier handoff (2026-11-30, 19:20)
Was doing: emission speed of fresh native builds, guided by CPU samples of the compiler building itself (steps in the working notes below and in the agent memory `server-request-profiling`). Today's emission went 14.5 -> about 9.6 s with an identical module; the last batch is committed and installed, the tree is clean, no hold, nothing pushed.
Next, by expected gain (performance.md, the "Emission of a fresh big build" line): 1) `MlirCallees.Call` is recomputed for every call in five phases, its trait scan still runs for Socket (foreign methods have no body, so it counts as a trait) and MlirEmitting; 2) `CallGraph` for the keys, 0.8 s (`HashTypes` 0.33 s, `Targets` twice); 3) `EmissionCache.Save` rewrites the whole cache file for one new key. Then the bugs.md lines.
Open measurements: single timings swing 15 to 40 % here, compare two stages built alike in alternating runs; the narrowing precheck saves 0.25 s (2.4 % of the emission, just under the 3 % bar, kept because it removes the whole phase; revert `MlirNarrowing.Find`'s first two lines and `MlirGpuContract.IsContracted` if the bar is strict). Not measured: a served warm rebuild after a one-line edit, and any program other than the compiler.
Rules that bit today: gate each self-build on `strict check Compiler`, never trust a profile's kernel frames under `strict_parallel_forked`, do not add members to `VmValue`.

# Earlier handoff (2026-11-30, evening)
State: master is committed, nothing pushed, no `obj/Strict.hold`. `strict.exe` in the root was built from 6f502c15 then (see git log for the commits after it) by the staged self-build (the new executable builds a second stage, tests with it and compares both modules before the root changes, about 80 s). The GPU is back after the second reboot, but go light until the end of the week: everything runs with `STRICT_GPU=0`, no native GPU test suites, no GPU benchmarks, ask the coordinator before any short GPU step and check `nvidia-smi` before and after.

Done today after the first reboot:
- 22e27703: a project's own tree skips what git ignores (answers kept in `obj/Strict.folders`).
- 4b56274a: small edits are lowered in process through `Tools/StrictLower.<hash>.dll` (a one-line edit 0.54 -> 0.36 s inside the build).
- 538dc545, 78fa553d: a parameter of a method named like a member is refused by tests and builds, a `from` parameter may be.
- 4437a773: an inlined body reads its own parameter, not the caller's member (`FromSame(2)` is 4).
- efafe84e, bf1b9c7a: the owner's choice (b), a loop over 64 bit numbers is never refused and compiles serially; `strict check` prints a speed hint for loops that could be vector loops (kept per folder in `obj/Strict.hints`).
- 7eb0590c: the VM builds a Regex natively (20 constructions 58-61 ms -> 6-8 ms), instead of the memo Solver asked for.
- bd6fc607: a collecting nest of two number counts with a calculating body runs as one parallel loop (468-500 ms -> 20 ms on the CPU); Math/Size's iterator stays a nest until the GPU can be used (design in ideas.md).
- dc24ca83: MlirDeviceSums.IsAccumulation no longer crashes on an Add that is not stored (Ben's RunningMin).
- 3d738006: a platform build runs the game's one `*ContentBuild.strict` (DeltaEngine's renamed builders).
- b196a381 to ca6cdbac: 534 of the 542 surviving mutants killed with tests (Validators, Expressions, Examples, Math, Json); the 8 left are equivalent and listed with their reason in `EquivalentMutants.txt` of their folder (97abdd00), the runner leaves them out.
- 7783a507: VM equality (is, is in, Index, list difference) no longer depends on the constant slots an instance copied when it was built; TrialMachine.Covers passes in its own run.
- 4da72d4f: dictionary keys on the VM use the same equality (Examples/Collections/KeyedPair, VM and compiled).
- 036f5bba: emission reachability keeps its symbols in a dictionary, 3.9-5.4 s -> 1.6-2.4 s for the compiler, a two-stage self-build takes about 77 s; performance.md has the two items found on the way (VM dictionaries are quadratic, MlirCallees.Callees is what is left of reachability).
- 993bf2d1: the second stage compares its `Compiler/obj/Strict.mlir` with the first stage's, prints the first differing lines and installs only after a third stage emits the second one's module again (`Compiler/Fixpoint.strict`).
- 5b70160b: a native module no longer depends on the order its types arrive in (`NativeFolder.Order`: mains first, the rest by name). That was the two outputs of the self-build: a bytecode cache hit and a fresh link handed over the same types in another order. Hit, miss and a cache written by a VM test run emit the same module now, a self-build after an edit is back at 80 s without a third stage. A differing pair keeps `Strict.mlir.was` and `Strict.mlir.differs` in `Compiler/obj`.
- 788d9e09: `MlirTraits.Candidates` asks once whether a callee's type is a trait (it was 48 % of `MlirCallees.Callees` and ran in the safety, purity and token phases too): reachability 2.0 -> 1.5 s, safety 1.4 -> 1.1 s for the compiler.
- 6f502c15: the emission cache keys hash every call closure in one pass over the call graph (`MlirClosures`, strongly connected components, one hash per component) instead of walking each function's closure twice: a fresh emission of the compiler 14.5 -> 10.4 s, module identical, `STRICT_EMISSION_CHECK=1` clean after an edit. performance.md lists what the same sample shows next (instruction hashes computed eight times, `MlirNarrowing.Find`, the keys computed twice).
- VM dictionary index measured and not kept (performance.md): 16000 keys 20 times faster, but a fifth VmValue member costs value-heavy VM loops 10 to 15 % and the unit tests of Solver and Ben do not move.
- 9a7453d2: a path with .. is collapsed before strict changes into the file's project (builds from another folder poisoned that project's caches).
- 389f2229: another type's constant does not make a test count as using input (Ben's skipped Search methods).
- 76efa663: Process.OperatingSystem is no input for the mutation run, mutation cache version 29.
- f3e943a2: an Error check on the right of and/or keeps its place, only the check of a name the left side uses comes first (46 lines in the repos change order, list sent to the coordinator).
- 7692cfe6: a constant that nests values which are not only numbers is built once, also as the default of an omitted constructor argument (strict.exe 19.5 -> 16.5 MB).
- 910ec20e: a mutant in a `for as long as` condition changes both copies of the condition (false survivors, Solver's Gap.Skip), mutation cache version 26.
- cb1c3d73: a call with too many arguments to a method with a plural name is a check issue (StrictComfy's `MachineUse.Models` with 6 of 5); the generic exemption of the count check read `Type.Method` as a list type.
- bc59e9b7: the pinned Windows installer brings gcc and lld, a fresh machine builds the lowering library.

Open, in the coordinator's order:
1. Older: Math/Size's iterator as one GPU loop (ideas.md, the coordinator chose to wait for the GPU), a fully cached `strict test <file> unit` of a file with many linked homes (Solver's `Language/Assignment.strict` 5.3 s before its first line, `Validators/ValidateCheck.strict` 1.1 s here; a shelved attempt is `obj/shelved-linkedhomes.patch`), the bugs.md lines (the nightly program without native tests, CheckFrames, a text constant containing `with value.Bits is 32` taken as a 32 bit member) and StrictComfy's `Defaults` member flagged by `DefaultCheck`.

Not to touch for now (the owner edits them): the file-row code of `Compiler/WebRuntime.js`, StrictComfy and DeltaEngine's visual diffs.

Working notes:
- Hold `obj/Strict.hold` before a compiler or runtime edit (Compiler, Bytecode, Expressions, Runtime), a strict command rebuilds strict.exe from the working tree otherwise. Run the package's `strict check` before a self-build: the new executable checks the changed files itself and refuses to install with an issue.
- `./strict.exe build strict` builds, tests and compares the stages itself. A throwaway stage beside the root: `STRICT_SERVER=0 STRICT_STAGE=7 ./strict.exe build Compiler/Strict.strict` gives `strict.stage7.exe` in about 35 s and replaces nothing (staged builds ignore the build cache); compare `Compiler/obj/Strict.mlir` after each to compare emissions.
- Phase times of a build: `STRICT_BUILD_PROFILE=1` prints every `[build]` step. To compare two compilers build both as stages (`STRICT_STAGE=6` from the old sources, `STRICT_STAGE=7` from the new ones) and let each build `Compiler/Strict.strict` again with another stage number, alternating; a new executable's first run is slow, discard it. Where the time goes: link `strictprof.exe` from `Compiler/obj/Strict-*.o` with a map file and sample it with nsys (CPU only), the steps are in the agent memory (server-request-profiling), the import of a 30 s capture takes 7 minutes.
- Timing on this PC swings 15 % with the other agents' load: alternate the executables and read the fastest of about ten short runs. A copied `strict.exe` has its own cache stamp and recompiles every file it runs.
- Scratch scripts through a Bash heredoc lose one level of backslashes: a `\n` or `\t` inside a text to replace has to be edited with the Edit tool.
- Orca: a worker_done closes the dispatch at once; reports go out with `--type status` to `orca_session_id:f964a9c9-20b9-4fbd-9888-0f14204d089a`. Agents: Solver dispatch ctx_28ad7cbcbafe and ctx_7568ad685d9f, Ben dispatch ctx_c354827cc316 and ctx_e094504d76bb.
