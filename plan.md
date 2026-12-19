# Open work, in this order (2026-12-19, for the agent taking over)
Master holds everything, nothing is half done. Bugs are in bugs.md, speed work in performance.md, long work in ideas.md.
Installed: 011999a4 (strict.exe 251eb490, 2026-12-19 19:07), nothing is pushed, the owner pushes. `obj/Strict.hold` ends with the process of the last agent: write your own (Agents.md, Install) before the first command, otherwise a pull of the owner installs a new strict.exe without the checks while others work.

## 1. New names for 13 types (the owner approved them, not started)
- The other repositories have types of the same name. `NeuralNetworks/Network` becomes `NeuralNetwork`, `NeuralNetworks/Gpu` `GpuRequirement`, `NeuralNetworks/Training/Reach` `ArmReach`, `Training/Draw` `RandomDraw`, `Training/Curve` `LearningCurve`, `Runtime/Core/Need` `ResourceNeed`, `Runtime/Profile` `ProfileReport`, `Compiler/MlirValues/Entry` `ProgramEntry`, `MlirValues/Memory` `MemoryEmission`, `MlirValues/Tensors` `TensorEmission`, `Compiler/MlirLoops/Groups` `LoopGroups`, `MlirLoops/Guards` `LoopGuards`, `MlirLoops/Handed` `HandedArguments`. These keep their names: Image, Folders, Layout, Command, Steps, Changes, Defaults, Limits, Looping, Repeating, Scan.
- Order: NeuralNetworks and Runtime in one commit, then Compiler in batches. Only renames in these commits: file name, every use, tests, docs, texts that mean the type. Saved data and network formats stay. A better name is fine when it exists in none of the seven repositories, tell the coordinator.
- Not the type, must stay: `Need` in `Runtime/Core/CheckCache.strict` (own method), `Entry` in `Compiler/Command.strict`, `Mlir/EmitBody.strict` 36 and 43, `MlirLoops/DeviceEmit.strict`, `MlirLoops/WgslShader.strict` (own constants and methods), `Memory` in `MlirBase/MetalInstruction.strict`, `Guards` in `MlirValues/HandBack.strict` 86 and 87.
- By hand: the text in `NeuralNetworks/Gpu.strict` line 4; the native function found by its type name in `Compiler/MlirFacts/Helpers.strict` lines 134 and 146 (`"Gpu"` becomes `"GpuRequirement"`, the function stays `strict_gpu_require`); `Compiler/Checks/CheckGpuEnding.strict` line 13; comments in `Compiler/NativeRuntime.mlir` around 24078 to 25083; `Gpu.Require` in the .md files.
- Lines that pass 120 characters by it: `Mlir/ParallelEmit` 114, `Mlir/EmitBody` 7 and 18, `MlirLoops/NestedEquality` 52, `MlirLoops/GroupMemo` 88, `MlirLoops/Handed` 50, `MlirValues/Equality` 81, `MlirValues/NativeCalls` 123, `MlirValues/PairSlots` 108.
- Used elsewhere: only `StrictComfy/Shared/Backend.strict` lines 49 and 129 (`Gpu.Require(name)`). StrictComfy has no agent: change these two lines in the same step, sources only, no .exe in its Release folder. An installed strict from before does not know `GpuRequirement.Require` natively, so commit that name shortly before an install.
- Done when: check and all tests pass, and one program from each of two repositories gives the same `obj/Name.mlir` before and after.
- The other 24 of the 37 names belong to the other repositories, their agents do them.

## 2. Faults with a known cause (bugs.md)
A trait in the main folder of a project, `rows(0)(1) = 5`, a name nobody declared, `List(Level)` next to a type `Levels`. Each line there says where, how to see it and the idea.

## 3. Second list of expensive tests for the owner
The lines of "Not judged yet" below. For each: plant the fault it came with, run the native tests of Bytecode, Compiler, Runtime and Validators, list which other lines fail. Nothing is removed before the owner decides. Known faults to plant:
- `Compiler/SourceFiles` 17 (011516e87, take `.Sorted` of the rest out of `Of`), `Compiler/NativeChunks` 40 (7542e08f1), `TrialRun` 6 (d757d3e47, compare with line 7 from de5c85018), `ValidateCheck` 27 (8bd76ad54, drop `issues + Folders.TestFolder`), `Mutants` 50 (6ff673ca9), `ProjectRules` 13 (9f8e793a4). `Execute` 69 and `Intermediates` 67: the commit is not looked up yet.
- 11 lines take 81 of the 127 s of all test lines on the VM and only say something about native code: `NativeChunks` 40, 102, 162, 177, `NativeBuild` 117, 119, `Execute` 184, 188, 189, `NativeFolder` 66, `DeviceBuild` 62. Proposal: run them natively only.

## 4. The verdict rule after a day of normal use
The stored verdicts (below) only report. Compare what they said with what the tests did (`.used` files in the obj folders, 664b4ba6). With no difference `obj/Verdicts.on` switches them on, with the coordinator's yes.

## 5. A copy of the repository in obj
`obj/morning` (208 MB) is a copy of this repository from 2026-12-12 with the log of a bootstrap that stops in the middle. It has no .git and nothing uses it. It was not made by the agent before you, so it was left alone: delete it when the owner or the coordinator says so. `obj` also has about 50 old `strict.*.exe` from November and December.

## 6. Graphics card, only when the coordinator allows it
- Until then everything runs with `STRICT_GPU=0`, no native windows.
- The test that the program ends cleanly when the card is lost uses a stand-in driver. Rules: it stays under obj and is never installed or committed as a binary; only that one test program runs without `STRICT_GPU=0`; before it calls anything the program checks the full path of the `nvcuda.dll` it loaded and stops if it is not the stand-in, Windows may take the one in System32.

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
- Test lines from 50 ms on: `Regex/Regex` line 53 catches no mutant alone (it came with 5e768840). `Examples/Values/CutText` line 35 stays. `NeuralNetworks/Models/Qwen3` lines 160 and 161 are not measured yet. Slow and native tests: next section.

### Slow and native tests (native folder runs of 15 folders, 2026-12-19, one run on a loaded machine)
21591 lines take 25.7 s together, 101 of them take 50 ms or more and 18.4 s of it. Times are measured. What a line catches is read from the code, no mutants were run here.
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
