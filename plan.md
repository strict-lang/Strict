# Which tests are needed, and a quarter per run (2026-12-18, the verdicts of tests are built and only report, the quarter is built)
Measured in benchmarks.md (2026-12-18). What decides the design: the test lines are 6 % of the time a file takes, the rest is starting, linking and caching per file. The way to save is to visit fewer files, not fewer lines of each file.

## Stored verdicts that go stale only for what a file used (agreed 2026-12-18, build it before the quarter)
- Today one changed byte in any file reached makes a verdict stale. Replaying the commits of 14 days: tests 135 files per commit, 43 when only used methods count; validation 184, 27 to 39.
- Tests: next to the stamp of each source the `.strictbinary` keeps the names the linked result used of it and one hash over them: each linked method with its header and body (without its leading tests), the constants and members those name (followed inside the file), and all `has` lines. When a stamp differs the source is split into blocks once (Memo) and the hash is made again. The same hash: the verdict stays valid and the new stamp is written.
- Validation: the same with the resolved interface of `TypeInference` (types of members, constants, returns and parameters, so a type that changed over another file counts too) and the facts the rules take from bodies: input or output, sure, mutating, used outside. Only names the file itself mentions count.
- Must make it stale, each a test written first: changed signature; changed constant, also over a second constant; changed body of a called and of an indirectly called method; changed or new member; new overload of a used name; new or removed `from`, `to`, `in`, `for` or operator; a new type that takes over a used name; a new type that implements a used trait; a body that becomes an input, mutating or no longer sure (validation); another strict.exe.
- Also stale, each with its test: changed default of a parameter or member; a type that moves to another folder or package or takes over a short name; a removed or renamed file; a changed file the tests read; a changed rule file or RuleExceptions.txt; a rule that looks across files (cycles, unused, repeated text); a method reached only through a trait or a function passed as value; a result reused at compile time. Where it is unclear what a file used it is stale.
- Must stay valid: changed tests or body of a method that is not used, a new unused method, a moved method.
- Proof: it first only computes both and reports. One day of normal work and 50 replayed commits with 0 differences before it decides anything. The replay reads old versions out of git into obj as plain files (no checkout, no clone) and cleans up. `full`, the install gate and CI leave it out until it held for a week.
- Built for tests (`Bytecode/Verdicts`, 2026-12-18): 50 commits replayed, 956 runs of files with a changed source, 116 of them with other bytecode, all 116 stale. 687 stay valid, 153 stale without need, 0 wrong (the tests of `ResolveCheck` failed once with the same bytecode, they read the disk and always run). A text in `obj/Verdicts.on` lets it decide, off until the day of normal work is over.
- Validation: proposed to drop it, it saves 35 ms CPU per file.
- With it few files are left to rotate. Then the quarter is worth it only for the expensive parts and after a new strict.exe.

## A quarter per run (owner: 25 %, spread evenly, everything after 4 runs), built
- How it works is in README.md ("Command line") and Runtime/README.md (`Rotation`), measured in benchmarks.md (2026-12-18), checked with the real command by `Runtime/Rotation/CheckTurns.strict`, also in the gate. Fast test lines and validators rotate by whole file; slow lines and native tests are no part of a folder run and do not rotate; rules that look across files run every time.
- Different from the first design, each for a measured reason:
  - Only from 51 stale files on. With fewer, finding out why each is stale costs as much as it saves (Math 1.1 to 1.7 s against 0.9 s for all).
  - No list of failed files: a failure deletes the stored pass, so the file is unknown for every command and runs until it passes.
  - After a new `strict.exe` changed base files do not count as edits in other projects, else each would do everything again.
- Known risk: a fault that only shows in a file that uses the edited type over another type is found up to 3 runs later. In 37 planted faults it did not happen.

## Looks unneeded, the owner decides (nothing is removed before)
- Code: `Shape.Perimeter` (Examples/LinkChain), no test and no user, a fault in it is noticed by nothing. `Area` next to it is what the example needs.
- Test lines from 50 ms on: `Regex/Regex` line 53 catches no mutant alone (it came with 5e768840). `Examples/Values/CutText` line 35 stays. `NeuralNetworks/Models/Qwen3` lines 160 and 161 are not measured yet. Slow and native tests: next section.

### Slow and native tests (native folder runs of 15 folders, 2026-12-19, one run on a loaded machine)
21591 lines take 25.7 s together, 101 of them take 50 ms or more and 18.4 s of it. Times are measured. What a line catches is read from the code, no mutants were run here.
- Can never fail, only a crash would show: `Compiler/Checks/Nightly` line 44 `Nightly(Logger).Load >= 0` (852 ms, starts PowerShell) and `GpuLoad >= 0` in the same file. `Percent` turns every unreadable answer into 100. Remove both, or let them fail on an unreadable answer.
- Same check with a shorter wait: `Runtime/HostedProcess` line 31 waits 1 s for a program to be stopped, 0.3 s shows the same (saves about 0.7 s).
- Not the test but the product is slow: `Runtime/Remote/Forwarding` line 74 (2 s). Windows tries a refused connection to the own PC again for 2 s, so the first command after a server died waits that long too. A socket option brings the refusal to 0.1 ms in a small C program. Keep the line, change `Socket.c`.
- Same call twice: `Compiler/NativeBuild` lines 208 and 209 build the same web module (79 and 73 ms), one constant saves one of them.
- Keep, nothing else starts the real thing: `HoldCheck` 66 and 73, `ToolRunner` 43 and 44, `WindowsLink` 51, `Lowering` 54 and 71, `CubinBuild`, `DeviceBuild` (PowerShell, cmd, compilers), `Forwarding`, `FolderServe`, `WarmChanges` (the server), `SiblingBaseline` (10 lines of 50 ms or more, 0.8 s, git).
- Not judged yet: `SourceFiles` 17 (719 ms), `NativeChunks` 40 (666 ms), `Intermediates` 67 (589 ms), `TrialRun` 6, `Execute` 69, `ValidateCheck` 27, `Mutants` 50, `ProjectRules` 13 (350 to 480 ms each) and the rest below 220 ms.
- Missing: Qwen3 lines 160 and 161, NeuralNetworks and the GPU folders (no card now), files whose mutation run takes 3 s or more.

## Analyzer: what does an expensive test still catch alone (reports only, deletes nothing)
- Built: `strict run Runtime/Cost/TestValue.strict <files>` (Runtime/README.md), the difference of two ordinary mutation runs with and without the line. Open: the list of all lines from 50 ms over all folders (needs RAM, and the install with b1156555, older versions judge comparisons with NaN wrongly), files whose mutation run takes 3 s or more, native tests.
- For each of them it runs every mutant of the methods the line reaches against each test alone once and keeps which tests kill which mutant (today the run stops at the first). Then: killed by this line alone, or also by others; the same with the line's largest number at a tenth.
- A line is never called unneeded by mutants alone:
  - Files that are not mutated (Compiler, Bytecode, Runtime, NeuralNetworks, base types) can only get keep, reduce or move, unless faults planted in the code generator are also caught by another test.
  - Native tests: compare the runtime functions and emitted instructions each test reaches, a test that alone reaches one stays.
  - A line that came with a fix (`git log -S`, the commit also changed production code) stays unless another test fails with that fix taken out.
- Asked for every line that came with a fix only native code needs: does it notice the bug on the VM at all? If not it belongs to the native run only.
- One line per test: time, what it catches alone, the commit it came with, and keep, reduce, move to the VM or a unit test, or remove. The owner decides.
- Validators: time and number of real reports per rule. The rules stay, an expensive one is made cheaper: most parse the same file again, one shared parsed body serves all.

### Suggested removals (nothing is removed before the owner decides on the whole list)
- `Runtime/Frame.strict` line 27 `FrameSlots.Preserve(12000) is 1`: remove. The same line as `Runtime/Core/FrameSlots.strict` line 5. With the bug of c590295b back both fail natively in 3 of 3 runs, so the second adds nothing. Saves 340 ms on the VM, 15 ms natively.
- `Runtime/Core/FrameSlots.strict` line 5: native only. With the bug back it passes on the VM in 3 of 3 runs, so it never notices it there. Saves 270 to 340 ms on the VM, the native run keeps it at 10 ms.

# State (2026-12-02 night, paused)
Paused with a clean tree, `strict.exe` the staged self-build of cc8fb8a4, nothing pushed. Done tonight: reuse misses read the cycle counter only while learning (cc720910), methods reaching themselves through their own type are reused (b32f5e77), reuse takes purity and sealing from the whole module so Ben's `Evaluator.Evaluate` qualifies (cc8fb8a4, strict.exe 40 -> 209 reused methods at equal emission time; Ben's agent measures practice), regex threads keep captures apart (fa81fcbd) and a capture-free start scan (348246f0), regex FindAll over 48 KB natively 820 -> about 260 ms; scratch-run timings against `python -c` are in performance.md. Left: the root-type methods `Text.Repeat`, `Byte.Hex`, `Byte.from(hex)`, `Number.Bytes` wait for the owner; the 32-bit member layout (memory model step 3) waits until the GPU is free, its GPU paths cannot be checked before; plain lists as reuse keys wait for a workload. Bugs from other repos come through the coordinator.

# State (2026-12-01 evening, paused)
Paused with a clean tree, `strict.exe` the staged self-build of the last commit, nothing pushed. Bugs from Solver, Ben and other repos come through the coordinator. Done since the morning (git log): emission keys per call closure and used types (adding a method or a linked home's content no longer re-emits everything, self-builds settle at stage 2), the shared part cache keyed by the lowering tools, kept chunks start no job, candidate batches about 32 -> 20 ms per candidate, and bugs from Solver and Ben (Code of one-member types, Range to Numbers, else value, broken text in a linked file, Gpu.Require with STRICT_GPU=0, for Range(n)). Removed from ideas.md: requests in threads of one server (measured 2026-11-30, 5 to 16 parallel callers stay at 100-150 ms each, no cliff, stopped by its own plan) and the nightly checks (Compiler/Checks/Nightly.strict is built and running). Left in performance.md: GPU, model and large-design items, a VM dictionary index waiting for a workload, and items under 3 %.

# Earlier state (2026-12-01, paused to save tokens)
Paused after the cached-test work; nothing is half done, the tree is clean, `strict.exe` is the staged self-build of the last commit, nothing pushed, the owner's push has not arrived. Resume when Solver or Ben report Strict bugs or the owner pushes (merge it first and tell Wagga: MachineUse.Models' 6th parameter for StrictComfy).
Done in this stretch (see git log): emission speed (trait index, single hash, appended emission cache), per-method host parts with small helpers kept with their caller, lazy part texts and a cheaper caller scan, direct lld-link and cached tool paths, the served edit at about 0.7 s (FizzBuzz) and 1.1 s (Interpreting), cached test runs (LinkedHomes: one open and stamp per home, freshness by method names, per-home summaries kept by the server: ValidateCheck served 0.23-0.4 s), Solver's from(words Texts) bug.
Open: Solver saw a served cached run 15x slower than local in its own folder (0.9 against 0.06 s, not reproducible from the Strict folder, served is faster here now); the next leads are in performance.md (module kept as lines through lowering, the caller scan over every line) and the remaining ideas.md items need the GPU, a Mac or a browser.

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
1. Older: Math/Size's iterator as one GPU loop (ideas.md, the coordinator chose to wait for the GPU), a fully cached `strict test <file> unit` of a file with many linked homes (done 2026-12-01: `LinkedHomes` opens every linked home once and stamps each source once, `Validators/ValidateCheck.strict` 1.03-1.26 -> 0.64-0.85 s locally; Solver's `Language/Assignment.strict` was 5.3 s, not re-measured here), the bugs.md lines (the nightly program without native tests, CheckFrames, a text constant containing `with value.Bits is 32` taken as a 32 bit member) and StrictComfy's `Defaults` member flagged by `DefaultCheck`.

Not to touch for now (the owner edits them): the file-row code of `Compiler/WebRuntime.js`, StrictComfy and DeltaEngine's visual diffs.

Working notes:
- Hold `obj/Strict.hold` before a compiler or runtime edit (Compiler, Bytecode, Expressions, Runtime), a strict command rebuilds strict.exe from the working tree otherwise. Run the package's `strict check` before a self-build: the new executable checks the changed files itself and refuses to install with an issue.
- `./strict.exe build strict` builds, tests and compares the stages itself. A throwaway stage beside the root: `STRICT_SERVER=0 STRICT_STAGE=7 ./strict.exe build Compiler/Strict.strict` gives `strict.stage7.exe` in about 35 s and replaces nothing (staged builds ignore the build cache); compare `Compiler/obj/Strict.mlir` after each to compare emissions.
- Phase times of a build: `STRICT_BUILD_PROFILE=1` prints every `[build]` step. To compare two compilers build both as stages (`STRICT_STAGE=6` from the old sources, `STRICT_STAGE=7` from the new ones) and let each build `Compiler/Strict.strict` again with another stage number, alternating; a new executable's first run is slow, discard it. Where the time goes: link `strictprof.exe` from `Compiler/obj/Strict-*.o` with a map file and sample it with nsys (CPU only), the steps are in the agent memory (server-request-profiling), the import of a 30 s capture takes 7 minutes.
- Timing on this PC swings 15 % with the other agents' load: alternate the executables and read the fastest of about ten short runs. A copied `strict.exe` has its own cache stamp and recompiles every file it runs.
- Scratch scripts through a Bash heredoc lose one level of backslashes: a `\n` or `\t` inside a text to replace has to be edited with the Edit tool.
- Orca: a worker_done closes the dispatch at once; reports go out with `--type status` to `orca_session_id:f964a9c9-20b9-4fbd-9888-0f14204d089a`. Agents: Solver dispatch ctx_28ad7cbcbafe and ctx_7568ad685d9f, Ben dispatch ctx_c354827cc316 and ctx_e094504d76bb.
