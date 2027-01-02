# Strict development

[Overview](README.md) | [Language](Language.md) | [Agent rules](AGENTS.md)

## Setup

Put the Strict root with strict.exe and Any.strict on PATH. No .NET runtime is required.
For a first compiler or an unusable one, use `Compiler\Bootstrap.cmd` on Windows or `sh Compiler/bootstrap.sh` on Linux and macOS.
This stops old servers, builds a temporary compiler from the seed in Compiler/Bootstrap and rebuilds the compiler with current sources. It runs no tests.
An existing compiler stays in place until the new one starts and answers its version. One that does not start is renamed to strict.broken.exe.

After `git pull` type `strict build`. It builds the pulled sources with the strict.exe that is there, incrementally, runs no tests and replaces strict.exe.
Only when that build fails it says so and goes to the seed. Without a changed source it ends at once.
A long garbage collection during bootstrap is a warning.

Use LLVM 23 with mlir-opt, mlir-translate, llvm-split, clang, opt and llc.
Bootstrap installs missing tools with `Compiler/Tools.cmd` through MSYS2 on Windows and with `Compiler/Tools.sh` on Linux and macOS. Both compare every download with a fixed SHA-256 before anything of it is unpacked.
If Windows blocks a tool, ask for a targeted allow-list entry. Disabling Smart App Control can require reinstalling older Windows to restore it.
Windows prefers LLVM with the Windows SDK and the C runtime of Microsoft for linking and STRICT_SYMBOLS=1 PDB files. MSYS2 ucrt64 is the fallback without PDBs. Check obj/windows-link, delete it to make strict look again.
MSYS2 gcc and lld enable Tools/StrictLower.<hash>.dll for changes up to 40 KB of MLIR. Inspect the .failed marker before retrying. Set STRICT_LOWER=tools before server startup to force external tools.

### New Windows computer

Visual Studio is not needed. Tested on Windows Server 2022, which has no winget.
1. Install Git, clone Strict and put its folder on PATH: tests start `strict` by name and are red without it.
2. As administrator `Compiler\Tools.cmd sdk`: LLVM in `C:\Program Files\LLVM`, the Windows SDK with signtool, the C and C++ runtime of Microsoft in `C:\Program Files\Microsoft Visual C++ Libraries`. clang, clang++ and clang-cl find both through two .cfg files beside clang.exe, a direct lld-link needs /libpath. Skip it when no .pdb files are needed. The license terms of Microsoft apply.
3. `Compiler\Tools.cmd llvm`: MSYS2 in `C:\msys64` with mlir-opt, mlir-translate, llvm-split and gcc.
4. Copy a strict.exe into the folder or run `Compiler\Bootstrap.cmd`, then `strict Examples/Sum.strict 5 10 20` prints 35.
5. Only when used: an NVIDIA driver for GPU programs, Emscripten for web (strict installs it into Tools/emsdk), WSL with gcc once for linux (Tools/LinuxSysroot), Android SDK and NDK, Python for some scripts.
Other programs need clang on PATH: add `C:\Program Files\LLVM\bin` and start the terminal again.

## Command line

Use real paths in place of Policy, Games/App, A.strict and B.txt. Run game commands from the game checkout.
```
strict Examples/Sum.strict 5 10 20        run Examples/Sum.exe with these arguments, built first when outdated (or `strict Sum` in Examples)
strict run [Examples/Sum.strict]          run the program on the VM, no tests, no build, a saved change of a method, constant or member is in the running program at once. It says when a change needs a new start: in a method that does not end, as one with the loop of a game, or a member added to values the program holds. Without a name, with . or a folder it takes the program strict build takes there
strict run -c "logger.Log((1 + 2) to Text)"  run these lines as the body of Run on the VM of the resident server, no file is written
strict test Examples/Sum.strict           explicitly run this file, including Slow tests, on the VM of strict run
strict test Examples/Sum.strict Run       explicitly run the tests of one method
strict test Examples/Sum.strict unit      run only unit tests, no mutation testing (a folder on the VM too)
strict test Math mutations                mutate every method of every file of Math (a folder run only takes a sample)
strict test Math full                     use nothing stored: remove what strict stored in the obj/ folders of Math and for the types it uses (other files and folders there stay, one line names them), then retest everything with Slow tests and all mutants
strict build Examples/Sum.strict          build Examples/Sum.exe at once, the tests of the changed files go on in the background
strict test --last                        wait for these tests and show the red ones, exit code 1 with a red test
strict build Examples/Values/OwnLength.strict  a type without Run: build obj/OwnLength.test.exe and run it, the exit code is its failed tests
strict build Examples/Sum.strict windows  also the executable in Release/Windows (Release/<Platform> on other systems)
strict build Examples/Sum.strict linux    also the Linux executable in Release/Linux (Windows links it itself, WSL with gcc is only needed once: its library files are kept in Tools/LinuxSysroot, delete that folder after installing another -dev package there; STRICT_LINUX_SYSROOT names other files)
strict build Examples/Sum.strict web      .html, .js and .wasm for the browser in Release/Web (Emscripten, installed when missing)
strict build Examples/Sum.strict web edit faster web build to try an edit in Release/Trial/Web (not optimized, no Closure, also for games, also with a Strict folder ahead of its strict.exe), publish with web
strict build Examples/Sum.strict android  arm64-v8a shared library and assets in Release/Android (Android NDK)
strict build Examples/Sum.strict ios      arm64 iOS static archive and assets in Release/iOS (native packages need Xcode)
strict build Examples/Sum.strict ios simulator  the same for the iOS Simulator of this Mac
strict build Examples/Sum.strict full     use nothing stored: remove what strict stored in the obj/ folders of Examples and for the types it uses (other files stay), then build everything again; a running server starts anew
strict build full                         install Strict after approval and all gate checks
strict build Examples/Sum.strict fast     quick build here: GPU loops run on the CPU, no Release (refused for NeuralNetworks and games)
strict build Policy.strict library        Policy.dll (.so, .dylib) exporting the public methods for C and C#, plus Policy.cs
strict build Games/App/App.strict         a windowed program goes into Games/App/Release with its Content (macOS: a signed .app)
strict check Examples                     validate a folder (type rules, unused members, limits)
strict format Examples/Sum.strict         print the file in its canonical form
strict format -                           the same for the source read from standard input
strict test Examples/Sum.strict native    build and run the tests natively
strict test Examples/Sum.strict steps     run the tests in the VM of strict run, nothing is compiled or linked
strict test . native --no-recursive       build and run only the root types' tests
strict test Examples/Sum.strict shown     run every test, including Slow, and print each one, without mutation
strict test A.strict candidates:B.txt     test candidate bodies: A.strict holds the members and tests, B.txt the
                                          rest of each candidate (body, helpers, constants) separated by --- lines,
                                          each prints Candidate N and its results, exits with the failed count
strict test Examples/Sum.strict lines     run the tests natively, then show how often and how long each line ran
strict test Examples/Sum.strict values    run the tests on the VM of strict run, then show the values each line of this type produced
strict test Examples/Sum.strict profile   run all its tests on the Strict VM, sample the running line every ms, show the slowest lines and methods
strict update .                           download the packages of a folder again
strict version                            version and build time of this strict executable
```

- `strict <file or type> [arguments]` builds a missing or stale program and runs it from the caller's directory. A type without Run builds native tests. A plain build does not execute those tests.
- A console program builds beside its source. A windowed release includes Content and may use a single *ContentBuild.strict, started with the source folder, the target folder and the system (Windows, Linux, MacOS, Web, Android or iOS). Two give SeveralContentBuilders.
- Platform releases require a full folder check. ReleaseRefused leaves no release. Keep desktop GPU files in ptx beside the executable.
- In DeltaEngine's FractalZoomer folder use `strict build web`. A page program with a custom shell and no Socket or Http needs the web target. A web page uses the graphics card for loops only when the program asks for it: `GpuRequirement.Require("purpose")` when it can not run without, or any other use of `GpuMemory` like `GpuMemory.Trim` when it also runs on the processor.
- Icons: a program uses `Name.ico` next to it or `<Folder>/<Folder>.ico` (else `Strict.ico`) for its executable. A macOS app gets every size the icon holds as PNG and 512 and 1024 px from `MacIcon.png` beside it (rounded corners: macOS 15 cuts none) or else `Icon.png`. Web builds copy that own icon into `Release/Web/favicon.ico` and link it in the page, without one the page links https://strict-lang.org/img/favicon.ico; a `<Name>.shell.html` with its own `rel="icon"` keeps it.
- Signing a macOS app with a Developer ID asks Apple's time server for a timestamp. Without an answer the build signs again after 2, 4 and 8 s and names each try, then it stops with CodesignFailed. Every other error of codesign stops it at once.
- Details of a Windows program or macOS app: the version comes from `Version.txt` in the program's folder, else from `Content/Version.txt`, like on macOS (`v1.0`, 1.0 without it), `Details.txt` in the project folder gives `Product: `, `Company: ` and `Copyright: `, one per line, UTF-8. A macOS app takes the product as its name and the copyright from it, its Info.plist has no place for a company. Every program carries a manifest with the UTF-8 code page and long paths (Windows 10 1903 and newer), so names of users, folders and files in any script work, paths over 260 letters where Windows allows them. A console window shows UTF-8 as well.
- A custom <Name>.shell.html can send lines through Module.strictInput and files through Module.strictFile. Module.strictFiles maps URLs. Model files use 16 MB range requests and browser storage.
- The web shell reports download and startup failures. Set Module.waitsForFirstFrame before startup and call Module.firstFrameShown after rendering.
- Content loads before startup unless the program uses IsContentReady. Ask Window.IsContentReady before opening deferred assets. First access schedules a download.
- WebContent.txt uses skip or later and a path or folder glob. First match wins. Unmatched rules fail the build. Module.contentReady prioritizes an asset. Module.contentFailed reports failure after retries. Missing files give FileNotFound.
- Standard input: `Process.Input` reads all of standard input, `Process.InputLine` reads the next line without its line break (`""` at the end), and `Process.InputLines` reads every remaining line until standard input ends (`for Process.InputLines`).
- Exit codes: 0 success, `test` returns the number of failed tests, `build` returns nonzero on a compilation or toolchain failure, 2 wrong usage (also a program argument that is no valid Number or Boolean for its `Run` parameter) or a missing file, an unhandled Error from `Run` exits with 1.

## Scripting

- Inline snippet: `.\strict.exe -c '<code>' [args...]` (or `.\strict.exe run -c '<code>' [args...]`).
- Multi-line / script file (larger transforms, helpers, same style as `-c`: no `Run` header or tests needed): `.\strict.exe run <file.strict> [args...]`.
- Syntax rules in `-c` / script files: one statement per line (no `;` separator; use `\n` or PowerShell `@' ... '@`). Top-level statements wrap into `Run`, `logger` is injected when used, mentioning `arguments` adds `Run(arguments Texts)`, helper methods go at the bottom, and `for` with a body must be the last expression of a method or collect into `mutable` inside a helper.

For an exact-once replacement and piped stdin see [AGENTS.md](AGENTS.md#scripting).
File.ReadText and Write preserve the existing newline style when the replacement leaves line endings intact.
Set STRICT_SERVER=0 for stdin in a script file. Use a quoted here-string to preserve backslashes.

- Regex search / extract / capture replace (`Regex` supports `IsMatch`, `Find`, `FindAll`, `Groups`, `Replace`, `Split`, run natively by the VM; escape `\d`/`\w`/`\s` as `\\d`/`\\w`/`\\s`; a plain substring is faster with `IndexOf`, 20000 lines in 0.7 s against 4 s):
  `.\strict.exe -c 'logger.Log(Regex("(\\w+)=(\\w*)").Replace("a=1, b=2", "$2=$1"))'`
- Files & directory globs / recursive walk:
  `File(path).Exists`, `.ReadText`, `.ReadLines`, `.ReadBytes`, `.Write(text)`, `.Write(lines)`, `.Rename(newPath)`, `.Delete`, `Directory.Create(path)`, `Directory.Files("Runtime", "*.strict")`. Recursive helper:
```strict
Walk(folder Text) Texts
	mutable found = Directory.Files(folder, "*.strict")
	for Directory.Directories(folder)
		found = found + Walk(value)
	found
```
- External process / env vars (`Process.RunTool` returns `ProcessResult` with `exitCode`, `Output`, `error`, `HasSucceeded`):
```powershell
.\strict.exe -c @'
res = Process.RunTool("git", "status -s")
logger.Log((res.exitCode to Text) + ":" + res.Output.Trim)
'@
```
  The arguments are one text. Blanks and tabs part its words, double quotes hold a word together, `\"` is a double quote inside. The program gets the words as they are, on Linux and macOS too: `$`, `~`, `*`, `;`, `|` and `>` mean nothing. Build a word from a value with `CommandLine.Quote(value)`, it takes blanks, quotes, a newline and an empty text on every system.
  Pipes and variables need a shell by name: `Process.RunTool("sh", "-c 'ls | wc -l'")`. Single quotes hold a word together only on Linux and macOS and only from its start. Text from outside never belongs into `sh -c`, `cmd /c` or `powershell -Command`, no quoting makes it safe there.
  A zero character is `InvalidArguments`, and so is a quote that stays open on Linux and macOS (on Windows each program reads its own line). `RunTool` then gives exit code 1, `Launch` and `Start` an Error.
  Input, output and errors of `RunTool` and `RunToolBatch` are pipes, no files. The call ends with the tool: a program it left running can write nothing more to it, start one that stays with `Launch`.
  `File(path).HasTakenLock` takes the lock for this program, true when it holds it now, until `File(path).Delete` or its end. `IsLocked` is the old name for the same and goes in a later version. A missing file is made, Windows removes an empty one at the end of the process, a file with content always stays with its content and time. False means another process holds it, it is read-only or its folder is missing.
  `File(path).Delete` gives the Error `FileNotDeleted` when the file is still there: another program holds it open or it is a running program (both are tried again for up to half a second), it is read-only or a folder. A missing file and a lock this process holds are no Error. Write `ignore(File(path).Delete)` where the file may stay.
  `Directory.Delete(path)` removes a folder with all inside, of a link only the link. The root, a drive and a path that ends in `.` or `..` are `DirectoryNotDeleted`.

## Validation

- Run `strict check <folder>`. It prints file, line, rule and detail. Folder cycles fail with PackageDependenciesMustNotCycle.
- [Validator limits](Validators/README.md) describe exceptions. RuleExceptions.txt stores existing issues as `<file>: <rule>: <what>` with an optional reason. Unknown, missing and unused entries fail.
- `strict check . baseline` writes an initial baseline once. Never reset it to hide a failure.

`strict suggest <file> <method>` (`Suggestions`, `SuggestionCalls`, `SuggestionTests`) compiles candidate bodies for a method, links their combined dependencies once into one program and keeps each body that passes the method's tests in a process of its own, at most 32 candidates from the own, parameter and member types; a method name or its header line number selects an overload, `-` reads unsaved source from standard input. Passing tests never create a validation issue. `strict run Validators/Suggestions/VerifySuggestions.strict` checks it end to end.

## Unit and functional tests

- Aim for under 10 ms per unit. The limit is 200 ms of test-thread CPU time including leading setup. A wait beyond two seconds also exceeds the limit. Web uses wall time, it has no thread timing.
- A plain `strict build` or `strict Program.strict` only stops for a wrong type or a program that does not translate. Its tests go on in the background below normal priority, a red one is shown by every strict command in that folder until the file is green (`strict Program.strict` writes it to the error output). A script that needs the result runs `strict test --last` after the build. Builds for a platform, `full`, CI and `STRICT_LATER=0` test first. `strict run Program.strict` uses the VM and runs no tests of the files, before and now: a script that relies on them builds or tests first.
- A plain `strict build` of a program goes on when a test is right and only slow, its line names test, time and limit. `strict check`, `strict test`, release builds and the install keep the limit.
- `STRICT_SLOW_TESTS=tell` is for installations on slow or busy computers. With it `strict check`, `strict test` and every `strict build` only tell a right test that is over the limit (`Slow test, only told: ...`), it does not count for the exit code. Wrong results, crashes, broken rules and tests without an end (over 30 s, 10 s in a method on the VM) still fail. A slow test is not kept as passed, the next run without the setting judges it again. Never set it in our own checks (CheckToldTests).
- A slow unit prints Test too slow and counts toward the failure exit code. The VM checks calls and steps. A native or blocked process may be stopped by the watchdog. Later tests are unjudged. Check the summary and exit code.
- If a file has only slow tests and no failed one, its tests run once more alone at the end. If they are then within the limit, the line Measured once more alone is printed and the file is green. A really slow test stays red.
- In a folder each test file runs in a process of its own (new VM, steps and native): variables, kept values and the folder one file changes do not reach the next. A red file stays red, only a file that was merely too slow is repeated. Files a test leaves on the disk are still seen by the next one.
- Shared constants, native library setup and first GPU startup are excluded from the triggering test. Recursive constant access reports RecursiveConstant.
- Mark integration and IO methods slow. InputOutputMustBeSlow checks transitive IO with exemptions for Run and internal packages. A unit using a small slow fixture must still meet its own budget.
- Prefer native tests beyond one second. Slow VM tests report from 500 ms and stop after 60 s. The VM of strict run stops a test after 30 s. In the older VM methods check every 4096 steps, report after one CPU second and stop after ten with MethodMustNotRunOverTenSecondsOnTheVm. Run and the test runner are exempt.
- Mark compiled-only test methods native. The VM reports how many it skipped.
- Builds, checks, VM folder tests, editor checks and traces skip slow fixtures. File tests include slow methods. Select one by name. Native-only tests need native execution.
- Compiler, Runtime, Bytecode and Expressions count as slow in automatic tests. Explicit unit runs still test unmarked methods.
- `strict test Folder nightly` runs slow tests on the VM without mutation, then all tests natively. CI schedules this at 03:00 UTC.
- When more than 50 files need reruns, each turn covers edits, direct users, failed or unknown files and a quarter of the rest. Four completed turns cover all files. Tests.turn and Checks.turn advance on completion.
- A test in the new VM notes what it looked at outside: files, missing files, times, folder listings, variables, the folder it started in, the path of its program and the locale. The list is kept as `inputs` in obj/Name.rerun and the test runs again only when one of them has another state (`Bytecode/Allowing/InputMark.strict`, `Runtime/Rotation/TestTrace.strict`). A file the test wrote before it looked is no input. The time, Random, a started tool and all else without a state to compare keep the mark `unknown` with the first such call, the test then runs in every start. C code of the project counts by what it really calls: on Windows each function its library takes from the system sets a mark when it is reached, computing and memory do not count, the names it gives to `getenv` are read from its sources (`Compiler/Steps/LibraryReads.strict`). On other systems a called C function is `unknown`.
- In the older VM a test that reads a file, the time or Random runs in every start, also one that calls a C function of the project. Only the built-in calls in `Bytecode/HostedMethods.strict` (Pure) and `Bytecode/Allowing/Allowed.strict` count as known, a new one runs in every start until it is named there. Its finished program is kept in obj/steps (at most 500 MB in each project, the oldest go first) and started again as long as the compiler, all sources, the C code with every header it includes, the stored result, the libraries, the settings, the processor type and the program itself are the same. A run that is not green goes the normal way. STRICT_FRESH, STRICT_GATE, STRICT_ALL_TESTS and release builds do not use it.
- `strict test X native` without a change starts no build. The tests of the files that look at files, the time, variables, tools or C code run again, `obj/Name.test.outside` lists them (`Compiler/Support/OutsideTests.strict`), the others stay up to date.
- STRICT_ALL_TESTS=1, full, native, nightly, full installation and CI bypass quarter selection. Inspect the selected mode and stored count.
- A windows, web or other release build runs only the tests without a remembered green result (STRICT_ALL_TESTS=missing). A red or missing result, a changed source and a changed file that a test reads always run, also when the program itself is up to date. A test that needs the time or Random runs whenever its folder is checked anew. Set STRICT_ALL_TESTS=1 by hand for all quarters and files whose used methods did not change, full starts from scratch. Tests of slow methods are no part of a release build. Tests and rules run for files of the own repository only: a used package of another repository is judged there, with its own RuleExceptions.txt.
- Release and development builds both use the new VM. Results of the older VM (STRICT_RUN=vm) are kept apart in obj/Name.strictbinary.vm and count only there, native runs have their own cache.
- Unchanged passes can be cached. Unit bytecode uses obj/Name.strictbinary, slow passes use .slowpassed and native runs use .nativecache and the test executable. Source stamps and compiler changes invalidate results. A failed test removes the bytecode. Empty source gives SourceIsEmpty.
- Strict notes every build file it writes in obj/Builds.written: size, time and name (`STRICT_SWEEP=0` turns noting and removing off). Once an hour, or already after 10 minutes when the list has grown by more than 1 MB (about 14,000 files), it removes old ones of them in the background after a build, test or check (not with `STRICT_LATER=0`), when nobody else wants the processor or the disk: the 4 newest numbered stages, 2 older compilers, 4 GB of programs and tests, 3.4 GB of front end caches and 0.5 GB of those of small programs (fewer than 100 files with the base types, so that thousands of trial programs never push out the ones of a large project) stay for each project, longest unwritten first, and nothing written in the last 2 hours (caches 10 minutes) goes. Only a file on that list goes, and only with the noted size and time, looked at again on the opened file. A finished program is never noted, only native tests and numbered stages of Strict itself. Linux and Mac can only remove a name: the file is renamed in its folder, looked at again and gets its name back when it is another one; a crash in between leaves it as Name.strictgone, the next look at the list brings it back unless a new file has the name; who has our own file open and starts to write into it in these microseconds loses that. All other files stay, and so does all of a folder whose git is missing, fails or is unsure, an inner repository and everything behind a link. `strict sweep` or `strict sweep <folder> list` only prints what would go, `strict sweep <folder> remove` removes it, `strict sweep <folder> remove-all` removes every listed file. Any other word and an empty folder name are errors. One run looks at the files of the lists for 60 seconds, long lists first, the folders it did not reach come first in the next run, and removes for at most 300 seconds. `list` looks at all of them. The run for the folder of strict.exe also looks at every version of the installed library in `obj/Library/<number>/Strict`: the same limits hold there, a version that is no longer installed keeps an eighth of the front end caches, and each version has its own 300 seconds.
- Files from before 2026-12-30 and of runs with `STRICT_SWEEP=0` are on no list and stay. Nobody removes them by script. This PowerShell command only shows them, count and size for each obj folder below the current one, also the files other programs put there:

```powershell
Get-ChildItem . -Recurse -Directory -Filter obj -ErrorAction SilentlyContinue | ForEach-Object {
	$listed = @{}
	Get-ChildItem $_.FullName -File -Filter Builds.* | Get-Content | ForEach-Object { $listed[($_ -split "`t")[2]] = 1 }
	$old = Get-ChildItem $_.FullName -File | Where-Object { -not $listed[$_.Name] } | Measure-Object Length -Sum
	if ($old.Count) { [pscustomobject]@{ Files = $old.Count; MB = [math]::Round($old.Sum / 1MB); Folder = $_.FullName } }
} | Sort-Object MB -Descending | Select-Object -First 30
```

- The front end keeps no Inference and Project file for a program of one file, they saved nothing there: a trial program gets a new path each time, so its files were never read again (about 9,400 of them in 55 minutes).
- `shown` prints tests even with cached bytecode. `unit`, `shown`, builds and checks skip mutation.

An optional second argument names the root, the folder of Strict's base types (default: the working folder when it has `Any.strict`, else the folder of `strict.exe`). Any spelling of it (backslashes, a slash at the end, another case, `..`) is the same root. A second argument without `Any.strict` in it is an option, not a root, and a `strict.exe` with no `Any.strict` beside or above it ends with `RootNotFound`.

### Code of strangers

`strict closed <Name.strict> [seconds] [megabytes]` reads the text of one file from the input (10 s and 1024 MB unless told) and runs its tests on the VM without files, folders, programs, libraries, sockets, web, environment, clock, random numbers or output of its own. `strict closed Added.strict 5 500 < obj/Added.txt`

- Exit codes: 0 at least one test line ran and all passed, 1 a test failed, 2 called wrongly, 3 refused before or while it ran, 4 out of time or memory or a test too slow, 5 a fault of Strict or a system without the needed limits (macOS until now). Only 0 is a pass.
- `StrangerText` refuses what the parser does not understand, names outside of the base data types, `native` and `slow` methods, more than 65536 letters and nesting beyond 40. `Bytecode/Allowing/Allowed.strict` is the short list of native methods a stranger may reach, a new one is refused until somebody adds it. `CallGate` walks all reachable calls before the run and `Routes` asks again at each call.
- The run is a child without rights (`TestBudget.Confine`): it writes no file, starts no program, gets no more memory than told and ends with its parent. On Windows sockets are closed only by the short list. Neither a server nor a build is started.
- `Compiler/Checks/Closed/CheckClosed.strict` tries `Attempts.txt` and the texts in BenServer/Reading, a new way around it belongs in there as one line. BenServer runs returned code through it behind its own reader, switched off until the owner opens it. It reads the lines `Test passed:`, keep their form.

### Mutation

- A plain file test or folder mutations run tries all eligible mutants. Folder sampling draws one round from three methods per file and never caches that sample.
- Each mutant represents one edit. A test failure kills it. Timeouts after two attempts at ten times baseline and stopped runs are inconclusive. A survivor fails with MutationSurvived.
- EquivalentMutants.txt records the exact survivor and reason. An unmatched entry fails with MutationEquivalentNotFound.
- Exclusions include base types, Compiler, Bytecode, Runtime, Probe, NeuralNetworks, IO, GPU, Random, failed tests and expensive methods (over 1 s or 0.1 s for a folder). Check skipped reasons before claiming coverage.
- Mutation runs cannot write, delete or launch tools. Whole results use obj/Name.mutations and invalidate on source, dependency or compiler changes. Current installations share 26 mutation slots.

## Runtime notes

- Two VMs: `strict run`, `strict test`, mutations, candidates and the tests of `strict build` run the lines the compiler writes for a build, without compiling them (`Compiler/Steps`). The older VM (`Runtime/Execute.strict`) checks every access itself and runs the code of strangers (`strict closed`), nothing else starts it. `STRICT_RUN=vm` selects it for run, test and build to compare both. Code the new VM does not know ends with `strict run, strict test and strict build do not know this yet: ...` and exit code 1.
- The compiler resolves packages from the nearest repository. See [name lookup](Language.md#rules-worth-knowing).
- Types are looked up in the current folder (and its sub folders in a project; in a git repository a folder git ignores, like a `Data` folder with user data, is never listed, a new folder that is not ignored counts at once, Strict reads the ignore files itself and asks `git check-ignore` only for a folder a rule may name, the answers are kept in `obj/Strict.folders` until the `.gitignore` of the repository changes), next to `strict` (base types and packages like `Math`), in the projects next to the current one (git repositories only, the folders of their tracked `.strict` files, read in place, never copied; a folder that is no repository or holds no tracked source is not listed; without a Strict next to the current project the projects next to the running `strict` count as well, by their relative path, so both have to be on one drive), then in GitHub repositories linked in the project's README and github.com/strict-lang (downloaded into the project with a `.origin` file).
- One stated difference between the VM and a build: a build computes `left + right`, `left * right` and the other operators of two 32 bit members in 32 bits, the VM in 64 (`NarrowSum(16777216, 1).Total` in `Examples/Collections/NarrowSum.strict` is 16777217 on the VM and 16777216 built). Rounded to 32 bits both are equal, vector loops of such members are 3 to 20 % faster this way. Where the last digits count declare one of the members as a plain Number.
- Errors before anything runs: `TypeNotFound`, `ParsingFailed`, `NameNotFound`, `MethodNotFound`, each with file and line. At runtime an Error prints its name and the stack trace back to the `.strict` source (at most the first 40 and last 10 lines), each line with the parameter values of its method (`at Moss.Generated(seed 6, line "12 monkeys") in Moss.strict:line 8`; texts cut after 40 characters, lists up to 4 values, other types by name, a native program shows the first 4 parameters, a release names files from the project or Strict folder instead of the full path), a call nested too deep returns `StackOverflow` (more than 20000 calls inside each other on the VM, a build goes on until its stack is full). In the browser about 12,000 nested calls fit into the stack of a page, one more ends the program with the same message.
- strict serve reuses loaded types and inference until their dependencies change. Up to eight compatible servers can coexist. A server ends with the tests it runs when the client of its request is gone for 5 seconds. STRICT_SLOT separates sessions. Busy or incompatible servers are skipped. STRICT_SERVER=0 forces local execution.
- strict and everything it starts (tools, stages, test programs, its server) share one limit: a third of the memory of the computer, at least 8 GB, and 4 processes per thread (64 at least). STRICT_MEMORY=20 sets 20 GB, 0 turns it off. At the limit the command ends with a LimitReached line. The line after it names what was refused: the bytes, or the program and the one that started it. Windows counts all of them together, Linux and macOS each process. A finished program has no limit. A test program that was started inside of 3 others refuses to start.
- STRICT_FRESH=1 ignores everything stored before this command and every server, nothing is deleted. A result that differs with it is a fault of a stored file: keep the obj folders and compare both programs. A program started by `strict run` gets the start of the command instead of 1, so a `strict build` inside of it ignores the same files and keeps what it stores itself. `Compiler/Checks/Incremental/CheckSameProgram.strict` compares them in the gate for a small project.
- Projects outside the Strict folder use the library of the installed strict (obj/Library, written only by an install gate started with STRICT_LIBRARY=keep), so an open change in the Strict folder does not reach them. STRICT_LIBRARY=open tries an open library change on another repository on purpose. Without that folder, or with one of another strict, the Strict folder itself is used and one line says so.
- An install is driven by the strict.exe that is installed already. After a change of the gate itself run `strict build full` twice, only the second run has the new gate, and keep a copy of the strict.exe before the first one.
- Startup falls back to local after three seconds. A server nobody asks ends by itself: after 3 hours, after 15 minutes when less than 10 percent of the memory of the computer is free, and at once when its Strict folder is gone. The next command starts a new one. strict stop ends every server of its Strict folder, also those started with other STRICT_ settings, at another priority or by another program: an idle one at once, a busy one after its request. With STRICT_SLOT set it ends only the servers of this slot. Check ownership first.
- Show the rule, source line and clickable caller chain beyond framework helpers. Distinguish the lookup type from the instance value. Include details of the failing Error.
- Parallelize by file or package. Reuse uniquely owned frames, slots and numeric storage. Keep double precision by default. Use flat float32 storage only where precision permits. Measure time and allocations.
- Use Number.Exponential and Number.Logarithm for exponentials and logarithms.

`strict run Runtime/Core/CheckTests.strict` checks test time limits, `strict run Compiler/Checks/CheckDeadline.strict` the limit of a whole command, Slow selection and fixture exclusion, `strict run Runtime/Core/CheckFrames.strict` frame initialization speed.

### What a slow test is worth
`strict run Runtime/Cost/TestValue.strict <files>` lists every test line that takes 50 ms or more on the VM and says what the file would lose without it. It mutates a copy of the file with and without the line (and with a tenth of its largest number) in `obj/Worth` and compares the survivors: keep (it alone catches these mutants, or it is the only test of a method), reduce (a tenth catches the same, or its time keeps mutants away from a method) or undecided, with the commit that brought the line. It changes no source. Undecided is not unneeded: `Regex` line 53 catches no mutant alone, it came with a fix of an O(n^2) search.

`strict run Compiler/Checks/Nightly.strict` does this for all files without a program: an eighth of them in each of the first eight nights of a month, 40 files in one command, results in `obj/Worth/<year>-<month>.txt`. A file whose copy does not compile or has a red test is named as not measured.

### Checks at night
`strict run Compiler/Checks/Night/TimedChecks.strict <quiet folder> [checks]` runs the check programs that neither the gate nor a push starts, one after another, each with its time limit, its memory in GB beside 20 GB that stay free, and `gpu` when it is left out while the card works. A check that does not get its memory within ten minutes is left out. A red check runs once more. It ends at 6:00 UTC, with the time that is left it measures what slow tests are worth (above). It waits while `<quiet folder>/obj/Strict.hold` names a living process. `obj/Night/log.txt` has one line per check, `obj/Night/<check>.txt` its output, `obj/Night/red.txt` the red results already told: only new ones are written to `obj/Night/mail.txt`, and on Mondays one line that all is green.

On AiServer the Windows task `StrictNightly` starts it at 3:00 in the test checkout at the last pushed commit, with its own log in `obj/Night/task.log` there. `Disable-ScheduledTask StrictNightly` switches it off, `Enable-ScheduledTask StrictNightly` on again.

### Coordinator
One process per OS user (`strict coordinator`) admits GPU and memory jobs. Its port is in `%LOCALAPPDATA%/Strict/coordinator` on Windows and `~/.cache/strict/coordinator` elsewhere, and it also listens on `Peers.Port` when that port is free. A program sends `need`, `holding`, `progress` and `done`; the coordinator answers `go`, `wait`, `free`, `exit` or `refused`. `fit` asks the same admission without taking the machine. `run` executes a command in the same folder and returns its exit code. `STRICT_MACHINE_RAM` and `STRICT_MACHINE_VRAM` replace the measured totals. `strict status` prints the running job. If the coordinator is not there, programs keep the `MachineUse` check and the GPU lock. `Admission` is the decision, with no sockets.

`cancel <job>` and `lost <job>` drop that job and answer `free`, which tells its backend to yield the GPU. A different job id is left running. A failed send, from Ctrl+C or a dropped client, is the same cancel for that connection. `--remote <name>` runs the same arguments, with that flag removed, on one peer. The peers are in `%LOCALAPPDATA%/Strict/peers` on Windows and `~/.config/strict/peers` elsewhere (`Peers.Place`), one line per computer with its name, address and port, as `Lab 192.0.2.2 17431`; without a port it is `Peers.Port`. Without the file there are no peers and `--remote` says what to write where. Nothing is copied; every machine already has the same folders. `--remote any` (also `Any`) stays here when this machine can start now, otherwise the first peer whose `fit` answer is `go` runs the job. If none can, the local `wait` or `refused` answer stands. Ben asks with `Remote.Ben`, which is `any`, when it does not pass a name. H3Video and MossImage stay local unless `--remote` is present. `Placement` is that choice, with no sockets.

## Install

Compiler/Strict.strict builds the root executable. `strict build Strict.strict` is an alias.
`strict build` replaces strict.exe when the compiler sources are as pushed: none of them is edited and the commit is on the remote. AiServer ran the gate before the push.
With own edits or an own commit it checks the changed files and leaves strict.new.exe, test them with `strict test <file>`. Only `strict build full` replaces strict.exe then: this folder, everything from nothing, with all tests and checks of this folder.
No strict command builds, checks or reads another repository. Use STRICT_STAGE=0 only for experiments.
A pull or checkout can trigger a rebuild. A local edit or commit can report a stale compiler.
Keep obj/Strict.hold with a live PID and process start time. An invalid or stale hold is removed silently.

1. Follow [install controls](AGENTS.md#strict-repository-only). Freeze sources for the check. Set STRICT_SERVER=0 in the Strict root.
2. Build Compiler/Strict.strict with STRICT_STAGE=8. Set STRICT_STAGE=9 and build it with obj/strict.stage8.exe. Set STRICT_STAGE=8 and repeat with obj/strict.stage9.exe.
3. Compare Compiler/obj/Strict.stage8.mlir and Strict.stage9.mlir. Test changed packages natively with stage 9. Never set STRICT_GATE for native tests here.
4. Run each Compiler/GateChecks.Programs entry with stage 9 and STRICT_CHECKED pointing at it.
5. On AiServer try the candidate on the repositories beside Strict: `powershell -File Compiler/Neighbors.ps1 obj/strict.stage9.exe -Commit <hash> [names]`. With `-Commit` it uses the types of that commit, else the ones of this folder with all open edits. It runs `check .` in each with all tests, side by side below normal priority, and reports exit codes, times and changed files. It restores and installs nothing.
6. Clear the gate, stage, checked executable and deadline settings. Ask the coordinator for install approval. Require a clean tree and all tests and checks green before `strict build full`.
7. Report commit, first eight SHA-256 digits and time or refusal. Renew the hold after install.

Compare a red neighbor with the installed strict.exe. Report existing and uncommitted issues separately. A failure that vanishes on retry still needs investigation.
Full checks keep the fixpoint on smaller machines too, their time limits grow with fewer cores. STRICT_FULL_GATE=1 requests the checks.
The gate compares emitted modules, reusing a proven match when valid. On divergence check Compiler/obj/Strict.mlir.differs. A third stage must reproduce the second.
Windows keeps the prior executable as strict.old.exe or a numbered variant. A running build can finish on the old one.
Resident programs can restart hidden with their arguments in the build directory. Check the reported PID and path on failure.
If an older compiler needs its original runtime for the first stage, preserve compatibility. See [shipped inputs](Compiler/Development.md#shipped).
Keep a working seed. VM, test and game edits alone never justify regeneration. When permitted, set STRICT_GPU=0 and run `strict Compiler/Seed.strict`, then verify with Compiler\Bootstrap.cmd.

## How it is built (from low to high level)
| Package | Responsibility |
|---------|----------------|
| root types | `Number`, `Text`, `List`, `Dictionary`, `Error`, `File`, ... define the language and are its documentation, `Strict` is the `strict` command |
| `Expressions` | Tokenizer, syntax tree, statements, type shapes, known types and type inference over all packages |
| `Validators` | Unused and never changed variables, constant folding, limits (`strict check`) |
| `Bytecode` | Compiles a type into register based instructions, inlines constants, removes tests, links used types, the `.strictbinary` cache |
| `Runtime` | The Strict VM running those instructions (`strict test` and the VS Code extension) |
| `Compiler` | Instructions to MLIR, the runtime in `NativeRuntime*.mlir`, GPU kernels, mlir-opt, mlir-translate and clang |

A native build runs in stages, each with its own cache: the frontend (parse, chunks, inlining, struct lanes) keeps `obj/Name.strictbinary`; emission keeps `obj/Name.emitted`, the MLIR of each function keyed by its source, the hash of the codegen sources and every type layout it touches; lowering (mlir-opt, mlir-translate, clang) reuses a part's object in `obj/*.parts` while its MLIR text is unchanged, and the runtime and base-type parts every program shares are kept once in `Tools/PartCache`; a plain build links without ThinLTO, a release build with it; `obj/Name.nativecache` skips the whole build while every input, the compiler stamp and `STRICT_GPU` are the same. `STRICT_BUILD_PROFILE=1` prints the time of every stage, A release build and a build with `STRICT_SERVER=0` emit every function fresh, compare the kept MLIR with it, print `(0 reused)` and log `EmissionCacheMismatch` for a difference (0.5 s for 1600 functions), `STRICT_EMISSION_CHECK=1` does that for every build and fails it. Only fresh builds are compared byte by byte, a served build gives the same values with a few bytes in another order. `STRICT_SYMBOLS=1` links a Windows program with its function names in a `.pdb` next to it (`Name.pdb`, `Name.new.pdb` when it replaced a running one) for sampling profilers, the code is the same. A loop is emitted in several variants (CPU body, GPU kernel, parallel fork, lane specializations) that all have to exist, a `GpuRequirement.Require` loop has no CPU path and a parallel loop no serial meaning.

Cache keys and invariants: `SourceDisk` validates `Version`, `FrontendStamp.Current`, `FoldersHash`, every reached file's `BinarySources.Stamp`, and every workspace folder's `DirHash`, while `SourceScans` checks `SourceDisk.Stamp` per file. `InferenceDisk` and `InferenceSignatures` validate `Version`, `FrontendStamp.Current`, exact ordered `files` (or unique names in `SharedInference`), and either matching file stamps or unchanged `LinkSignature.HasSigChange` signatures (`FileCompiler` requires `Inferred.types.names` to match `ResolveCheck.TypeNames(files)`). `BinarySources.Stamp` combines `(modified * 1000)` and `length` with content hashes for project `.strict` files (base `Strict` files rely on `CompilerStamp` and mtime+length). `UsedTypes.FullTokens` keeps both full generic specialization names and split type parts for `Closures.Close`. `PartCache.Stamp` keys by `clang`, `mlir-opt`, and `mlir-translate` paths and modified times plus `Toolchain.Parts`, `NativeSources.Fingerprint` hashes native `.c`/`.h` inputs with `LinkStamp.Digest`, and `LinkManifest` records link flags, object mtimes/lengths, input digests, and the delivered executable's mtime/length.

## ImageProcessing

`BenchBlur.strict` is a 9x9 box blur of the 4096x2048 landscape written plainly (`Neighbors(image, colors, index).Average`, no mutables), compared with the same blur in other languages in `Compare/`, all giving the same bytes.

### Blur comparison

Every program loads `Compare/Landscape.ppm` (4096x2048 RGB, made from the Armies of Steel landscape in the DeltaEngine repository), blurs it with a 9x9 box per color channel (edges kept), prints the time of the blur and writes `Landscape.<language>.ppm`. All outputs are byte for byte the same.

Create the input once in `Compare/` (Python with Pillow): `python -c "from PIL import Image; Image.open('../../../DeltaEngine/Games/ArmiesOfSteel/Content/LandscapeAll.jpg').convert('RGB').save('Landscape.ppm')"`

| Language | Run in `Compare/` |
|---|---|
| Strict | `strict build ImageProcessing/BenchBlur.strict` in the repository root, then `ImageProcessing/BenchBlur.exe` there (`STRICT_THREADS=1` for one thread, `STRICT_GPU=0` for the CPU only) |
| C | `clang -O3 -march=native blur.c` (add `-fopenmp` for the rows on all cores) |
| Rust | `rustc -C opt-level=3 -C target-cpu=native blur.rs` (`blur_parallel.rs` splits the rows over all cores with scoped threads) |
| Goose | `goose build blur.goose --cc clang -o blur_goose.exe` ([goose](https://github.com/aardappel/goose) built with CMake) |
| C# | `dotnet run -c Release blur.cs` (`blur_parallel.cs` uses `Parallel.For`) |
| TypeScript | `node blur.ts` |

Every version blurs the raw RGBA bytes (a PPM has no alpha, it is loaded as 255) with the same loop and no hand optimizations. Strict averages the Colors of the neighbors inside the image (`Neighbors(image, colors, index).Average`), the compiler turns that into one loop with a sum per member, keeps a Color as one whole number and picks the threads.

## Json

JsonWriter writes JSON: start with `JsonWriter.Object` or `JsonWriter.Array` and add members with `With(name, value)` or elements with `With(value)`, the value a Text, Number, Boolean (objects only) or another JsonWriter; `text` is the result. Texts are quoted with every control character escaped (`\t`, `\n`, `\u0001`), other characters stay as they are.
`JsonWriter.SpacedObject` and `JsonWriter.SpacedArray` write `", "` and `": "` between entries, like Python's `json.dumps` default.

```
JsonWriter.Object.With("symbol", "BTCUSDT").With("free", 1.5).With("prices", JsonWriter.Array.With(1).With(2)).text
```

## Math

Vector3, Matrix, Quaternion and Ray cover 3D rendering and picking. Matrix stores 16 numbers column major like OpenGL (translation in values 12 to 14), * multiplies left to right like the C# DeltaEngine (Translation * Rotation * Scaling scales first), Inverse handles rotation, scale and translation only (no projection). Perspective and Orthographic build the projection matrices (OpenGL clip space, depth -1 to 1). Quaternion.Rotation gives its Matrix, Lerp takes the shorter way and normalizes. Ray.Ground intersects the ray with a horizontal plane (Z up).

DoubleDouble keeps high and low double components for finite values in fractal arithmetic. Mandelbrot provides cardioid/bulb rejection, double-double reference orbits and a shared finite-iteration disk enclosure. Perturbation iterates pixels as 32-bit offsets from one reference orbit and rebases onto its start when an offset grows past the orbit or the orbit ends (Zhuoran 2021), so deep zooms keep their detail on f32 GPU kernels. FractalZoomer in DeltaEngine uses these without duplicating arithmetic in game code.

MersenneTwister.Seeded(seed).Uints(count) gives the MT19937 32 bit stream in bulk; Twister.Seeded(seed) walks the same stream one value at a time: Number, Next, Skipped(count), Whole(low, high) and Choice(texts) (both by modulo).

FormulaBatch checks many candidate formulas against example rows in one call (made for Ben's search): `FormulaBatch(nodes, ends, constants, cells, data, parameters).Failures` gives one number per candidate, -1 when the candidate is not supported (the caller evaluates it itself), else the first row whose result is not the expected one, or the row count when every row matches. `FormulaValues.Of(batch)` gives every row's value of every candidate instead: `Cells` holds 3 numbers per candidate and row (kind, first, second) in the cell format below, candidate after candidate, with kind -1 for a candidate that is not supported and 0 for a failed row, and the lists lie in `Data`; the expected cell of a row is not read.

`nodes` holds 4 numbers per node in post-order (arguments first, the root last): kind, op, index, extra. Kinds: 0 Slot (index is the parameter, -1 value, -2 total, -3 index; extra a fallback parameter or -1), 1 Literal (extra 0 Number or 1 Boolean with the value in `constants(index)`, 2 Numbers with op values from there), 2 Primitive (op code, index is the argument count), 3 Learned (never supported), 4 Loop (op 1 Filter, 2 Map, 3 MapNumbers, 4 Fold, 5 Scan; the list, the initial value of Fold and Scan, then the body), 5 Branch (guard, then, else). `extra` of the last four is the node count of their whole subtree. `ends` is each candidate's position after its last node. `cells` holds 3 numbers per value (kind, first, second): 0 failed, 1 Number, 2 Boolean, 3 Numbers (start and length in `data`), 4 text; a row is one cell per parameter and one for the expected result.

Op codes: 1 to 10 `+ - * / % is > < >= <=`, 11 and, 12 or, 13 not, 14 Negate, 15 Absolute, 16 Floor, 17 Sign, 18 Ceiling, 19 Round, 20 SquareRoot, 21 Truncated, 22 Power, 23 Sum, 24 Length, 25 Maximum, 26 Minimum, 27 First, 28 Last, 29 Average, 30 At, 31 in, 32 Count, 33 Index, 34 Through, 35 Clamp, 36 Reverse, 37 Sorted, 38 Unique, 39 Taken, 40 Stride, 41 Append, 42 Without, 43 Concat, 44 Pair, 45 Median. FormulaTyping decides before any row runs what is supported (not: Learned, Grown loops, text cells, a parameter whose kind changes between rows), FormulaRun evaluates one row (a failed number is not finite, a failed list is one such number), FormulaOperation holds the operations and FormulaOrder the ones that rearrange a list.

## Networking

- `Http.Fetch(method, url, body, headers, seconds, maximum, isElsewhere)`: the `HttpResponse`
  (`status`, `headers` and `body`) of a request, any status is a response.
  `headers` are "Name: value" lines, `body` and `headers` default to empty,
  `seconds` (15) limits each step, `maximum` (64 MB) the bytes of the response.
  Errors are `InvalidHttpUrl` (only http and https), `HttpResponseTooLarge` and
  `HttpFailed (...)` with what the platform reported, like
  `HttpFailed (Windows error 12007 in WinHttpSendRequest)` for an unknown host.
  `Http.FormHeader` is the header line of a form body (`name=value&other=2`).
- `Http.Start(...)` with the same arguments: the number of a request that runs
  on its own thread while a game or a tool goes on (on the web right away).
  `Http.Receive(number)` is its response, status 0 while it runs, and once it
  gave the response or Error the number is `InvalidHttpRequest`. 64 requests
  run at most at once (`TooManyHttpRequests`).
- `Hmac.Sha256(secret, message)`: the HMAC-SHA256 of the message as lowercase
  hex, the signature of APIs like Binance, in portable C (`native/Hmac.c`).
- `FileDigest.Sha256(path)`: the SHA-256 of a file's bytes as lowercase hex
  (`FileNotFound: path` when it cannot be opened), same C file.

Windows uses WinHTTP (TLS 1.2 and 1.3, the system proxy), Linux and macOS load
libcurl when first used (no headers needed to build), the web a synchronous
XMLHttpRequest. The OS or curl checks the certificates. Bodies are texts, their
UTF-8 bytes pass through unchanged. A redirect is followed (10 at most) while it
stays at the scheme, host and port of the url. Any other one is not followed, its
response (301, 302, 303, 307 or 308 and the `Location` line) is the result. Pass
true for `isElsewhere` to follow it to another host too. A redirect from https to
http is never followed, nor one from another computer to this one (127.0.0.1,
localhost, link local and own addresses, a name that can not be resolved counts
as own). The name is resolved once for this check and again by the system for the
request, so a name server that changes its answer in between is not covered. The
header lines of the caller are for the server of the url: once a redirect leaves
its scheme, host or port only `Accept`, `Accept-Language`, `User-Agent`, `Range`,
`If-Range`, `If-None-Match` and `If-Modified-Since` go along, with a body also
`Content-Type`, `Content-Encoding` and `Content-Language`. So a key stays behind
under any name, also when a later redirect leads back. `seconds` counts for the
whole chain: curl limits the whole request with it, WinHTTP each step (it counts
in steps of about 4 s) and every further request of a chain gets only the rest.
The browser follows redirects by its own rules and does not show them: an answer
from another origin is `HttpFailed (redirect to another host)` unless
`isElsewhere` is true. Current ones drop
`Authorization` on the way to another origin and take no `Cookie` line from a
script. `Http.strict` tests the url checks and the response format offline,
`HttpChecks.strict` the signatures and (Slow) redirects between two local ports.
`strict run Compiler/Checks/Outside/CheckHttps.strict` asks a server of the internet over
https, the nightly job starts it, no test of a push needs one.

TCP/IP sockets: a client connects to a host, a server listens on a port and
accepts, both send and receive bytes.

- `Socket.Connect(host, port)`: the socket of a client, or an Error such as
  `HostNotFound` or `ConnectionFailed`.
- `Socket.Try(host, port, seconds)`: like Connect, but gives up after the seconds and at once when
  a port of this computer refuses. Connect takes 2 s for that on Windows, which tries again because
  a server with 200 waiting clients refuses too.
- `Socket.Listen(port)`: the socket of a server; zero asks the OS for an available port,
  a port another server listens on is `ListenFailed` (a restart right after closing works).
- `Socket.Local(port)`: like Listen, but only programs on this computer can connect (127.0.0.1).
- `Socket.Port(socket)`: its local port, including the port assigned by the OS.
- `Socket.Accept(server)`: the socket of the client that connects.
- `Socket.Send(socket, bytes)`: sends all bytes (0 to 255), an Error when it
  can not.
- `Socket.Receive(socket, count)`: reads exactly the bytes, they arrive in the
  order they were sent.
- `Socket.Pending(socket)`: the bytes that are already there, a game polls it
  to read a message only when it is complete.
- `Socket.EndWithout(client, seconds)`: this program works for one client alone and ends when the
  client is gone for so many seconds, with client 0 it works on.
- `Socket.Close(socket)`: closes the socket.

Windows uses winsock2, Linux and MacOS the BSD sockets, so the same program
runs on all of them. The native code is in `native/Socket.c`, the checks in
`SocketChecks.strict` open a server and a client on the loopback interface and
send bytes between them on OS-assigned ports. After `strict test` (its VM run builds
`native/Networking.dll`) and `strict build` of SocketChecks, `strict run Compiler/Checks/CheckSockets.strict`
listens on 16 threads of one process and runs 16 copies of `obj/SocketChecks.test` at once.

## NeuralNetworks

### Model files
- `Safetensors` reads `.safetensors` files (F32, F16, BF16 and I8 tensors through `TensorFile` in `native/`, the int4 weights of ComfyUI's `convrot_w4a4` layers as I4 matrices that `Quantized` unpacks to int8 rows), `Written` writes numbers as a new file Strict, PyTorch and numpy read back, `Tuned` merges LoRAs into int8 rows at load like ComfyUI.
- `ModelSource` is the one list of known models (path, official Hugging Face address, size): `MachineUse.Weights` downloads a missing one into its path (logged, through a `.part` file renamed only at the full size), so a program asking for it continues.
- `Gguf` reads llama.cpp's GGUF files through `GgufFile` (F32, F16, BF16, Q8_0, Q5_1, Q4_K, Q5_K, Q6_K, IQ4_NL, Q2_0, PQ2_0 and PTQ1_0, blocks decode to floats exactly like ggml). `Gguf(path, bits)` keeps rows as 32, 16 or 8 bit numbers; with 4 it keeps Q4_K and Q6_K blocks and the ternary PTQ1_0 blocks as they are (`strict.h` describes the packed formats), which the GPU multiplies directly.
- `Float8` (E4M3) and `BFloat16` are the number formats of this package: a GPU loop of a method returning `BFloat16s` stores bfloat16 (from 2^20 numbers on), meant for results only int8 or 16 bit tensor core kernels read.

The scratch buffers, metadata and file handles of TensorFile and GgufFile belong to the calling thread and are freed when it exits; a returned buffer stays valid until that thread's next call. Dispatch into each provider's worker pool is serialized, its chunks still run in parallel. `strict run NeuralNetworks/CheckNativeThreads.strict` (also with `GgufFile`) checks overlapping callers.

### GPT-2
`Gpt2Block` (layer norm, attention with a key and value cache, GELU), `Gpt2` and the byte pair tokenizer `Gpt2Tokens` run GPT-2 with 32, 16 or 8 bit weights, token for token like PyTorch with the same weights. `strict build NeuralNetworks/Gpt2Text.strict` downloads the 124M model into `gpt2/` and continues a prompt, `Gpt2Benchmark` measures decoding.

`Evaluation` scores held-out text with `Perplexity` (perplexity and bits per character), `LayerDropping` and `NeuronPruning` (FLAP with bias compensation) shrink a model without retraining, `Gpt2Training`, `Gpt2Pass` and `Finetuning` train the biases and norms (BitFit) with Adam through a backward pass over the stored 16 bit rows.

### Qwen3 and its relatives
`Qwen3.Loaded(path, bits)` loads a GGUF model and `Generation` continues a prompt greedily or with `Sampling` (temperature, top-k, top-p like llama.cpp's sampler chain). `strict build NeuralNetworks/Qwen3Benchmark.strict`, then `NeuralNetworks/Qwen3Benchmark.exe <gguf> 4 30` prints the continued text and the prefill and decode times (further arguments: prompt repeats, sequences per step, cache bits, temperature).
- **Qwen3** (dense and `qwen3moe` mixtures of experts): `Qwen3Block` (RMS norm, grouped query attention with normalized and rotated queries and keys, SwiGLU), `Experts` and `Routing` choose and run the experts of every token, `Batch` multiplies a matrix with all tokens of a prompt or of several sequences at once (`Qwen3.Copies`, `Steps`, `Nexts`), `Qwen3(model, cacheBits = 8)` keeps the keys and values as 8 bit floats. `MixturePruning` removes experts and layers.
- **Qwen3.8** (`qwen35`): every fourth layer is gated attention, the others are Gated DeltaNet layers (`DeltaBlock`, a decayed memory per value head corrected by the delta rule) grouped into a `Hybrid`; prompts go through the memory in chunks of 16 tokens (`DeltaChunks`, the chunked delta rule on the 16 bit tensor cores of `Products`).
- **Ternary Bonsai** (Prism ML's Qwen3.8 models with weights -1, 0 and 1): `Qwen3.Loaded(path, 4)` keeps the PTQ1_0 blocks (1.75 bits per weight) and `Basis` rotates the input of every folded product with `Sylvester` (normalized Sylvester-Hadamard blocks), giving the tokens of Prism's llama.cpp.
- **Qwen3.8-Flash-Next** (`qwen4exp`, 104 GB): `strict build NeuralNetworks/FlashNextText.strict`, then `NeuralNetworks/FlashNextText.exe <folder>`. `FlashLayer` mixes the hyper connection streams (`HyperStreams`), `MappedExperts` runs the chosen experts on the CPU through ggml, `Ngrams` and `NgramEmbedding` give the per layer embeddings; `FlashDrafter` and `FlashSpeculation` add multi token prediction with a separate draft head GGUF.
- `Speculation` and `LookupDecoding` verify drafts looked up in the context in one `Steps` pass, lossless for greedy decoding and much faster while a model copies text it has seen.

### GPU
On an NVIDIA GPU a whole step runs there and only the chosen tokens come back: loops become kernels, the products of packed rows take 8 bit inputs (dp4a, and the int8 tensor cores from 5 tokens on), `Attention.Merged` is a FlashAttention-2 style kernel on the 16 bit tensor cores, launches are captured into CUDA graphs (see Compiler/Development.md for the switches). `GpuMemory.Trim` gives unused large pool blocks back between two GPU phases of a program without a collection (lists whose counts are gone give theirs back first), `Process.Collected` is the full collection for the boundary between two stages (both do nothing on the VM).
