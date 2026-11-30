# Handoff (2026-11-30, late morning)
State: master is committed, nothing pushed, no `obj/Strict.hold`. `strict.exe` in the root is built from 33925b8e by the two-stage self-build (b054671a: the new executable builds a second stage and tests with it before the root changes, about 106 s). The GPU is back after the second reboot, but go light until the end of the week: everything runs with `STRICT_GPU=0`, no native GPU test suites, no GPU benchmarks, ask the coordinator before any short GPU step and check `nvidia-smi` before and after.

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
- b196a381 to 9b2f04be: 484 surviving mutants of Validators and Expressions killed with tests (twenty-four batches); every file was run again after the runner fixes (bc3cf634), the counts in bugs.md are real.
- 9a7453d2: a path with .. is collapsed before strict changes into the file's project (builds from another folder poisoned that project's caches).
- 389f2229: another type's constant does not make a test count as using input (Ben's skipped Search methods).
- 76efa663: Process.OperatingSystem is no input for the mutation run, mutation cache version 29.
- f3e943a2: an Error check on the right of and/or keeps its place, only the check of a name the left side uses comes first (46 lines in the repos change order, list sent to the coordinator).
- 7692cfe6: a constant that nests values which are not only numbers is built once, also as the default of an omitted constructor argument (strict.exe 19.5 -> 16.5 MB).
- 910ec20e: a mutant in a `for as long as` condition changes both copies of the condition (false survivors, Solver's Gap.Skip), mutation cache version 26.
- cb1c3d73: a call with too many arguments to a method with a plural name is a check issue (StrictComfy's `MachineUse.Models` with 6 of 5); the generic exemption of the count check read `Type.Method` as a list type.
- bc59e9b7: the pinned Windows installer brings gcc and lld, a fresh machine builds the lowering library.

Open, in the coordinator's order:
1. The mutation backlog in bugs.md: 58 survivors in 21 files are open (Validators 7 in 6, all noted as equivalent or unreachable; Expressions 32 in 3: ArgumentTypes 30 and two noted as equivalent; Examples 13, Math 5, Json 1), lists in `obj/MutationSweep.results` and `obj/mutationlogs/` (rerun with `strict test <file>` per file when obj was cleaned). Small commits. A deleted condition in Expressions, Bytecode or Compiler code that the compiler itself runs (not a validator) needs the staged fixpoint before the root changes: 9b2f04be passed every test and check and still built a compiler that could not link (29308a6b).
2. Older: Math/Size's iterator as one GPU loop (ideas.md, the coordinator chose to wait for the GPU), a fully cached `strict test <file> unit` of a file with many linked homes (Solver's `Language/Assignment.strict` 5.3 s before its first line, `Validators/ValidateCheck.strict` 1.1 s here; a shelved attempt is `obj/shelved-linkedhomes.patch`), the bugs.md lines (the nine Slow tests first, the nightly program without native tests, CheckFrames, the two outputs of the self-build, a text constant containing `with value.Bits is 32` taken as a 32 bit member) and StrictComfy's `Defaults` member flagged by `DefaultCheck`.

Not to touch for now (the owner edits them): the file-row code of `Compiler/WebRuntime.js`, StrictComfy and DeltaEngine's visual diffs.

Working notes:
- Hold `obj/Strict.hold` before a compiler or runtime edit (Compiler, Bytecode, Expressions, Runtime), a strict command rebuilds strict.exe from the working tree otherwise. Run the package's `strict check` before a self-build: the new executable checks the changed files itself and refuses to install with an issue.
- A fixpoint needs two stages of the same kind (bugs.md): delete `Compiler/obj/Strict.strictbinary` with `Strict.nativecache` and `Strict.emitted` before each stage to force a fresh link. Build the stages with `STRICT_SERVER=0 STRICT_STAGE=1 ./strict.exe build strict`, then `STRICT_STAGE=2 ./strict.stage1.exe build strict` (staged builds ignore the build cache) and compare `Compiler/obj/Strict.mlir` after each; `./strict.exe build strict` then installs, and it builds and tests a second stage itself first.
- Scratch scripts through a Bash heredoc lose one level of backslashes: a `\n` or `\t` inside a text to replace has to be edited with the Edit tool.
- Orca: a worker_done closes the dispatch at once; reports go out with `--type status` to `orca_session_id:f964a9c9-20b9-4fbd-9888-0f14204d089a`. Agents: Solver dispatch ctx_28ad7cbcbafe and ctx_7568ad685d9f, Ben dispatch ctx_c354827cc316 and ctx_e094504d76bb.
