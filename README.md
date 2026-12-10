# Strict

<video src="https://strict-lang.org/img/SCrunchDemo.mp4" controls width="100%"></video>

[![Strict Programming Language](https://strict-lang.org/img/StrictBanner.png)](https://strict-lang.org/img/SCrunchDemo.mp4)

[Watch the SCrunch demo](https://strict-lang.org/img/SCrunchDemo.mp4): how `.strict` code is written, tested while typing and run.

## Simple to read code for humans and computers alike

**Fastest native speed in the universe out of the box.** Cost: fewer features, unproven, still volatile. For the amount of code you write, no language comes close: highly optimized low level code, splits loops over all cores or into GPU kernels and rewrites slow parts automatically. Games, math, LLMs, and image and video generation can run faster than C, Rust, PyTorch, llama.cpp and game engines.

The published site can lag this repository. Games, charts and the docs are there:

- [LLM](https://strict-lang.org/#llm): about 10% faster than llama.cpp, including Qwen3-8B, Qwen3.5 9B with multi token prediction, Qwen3-Coder-30B and Qwen3.8 27B
- [Moss image generation](https://strict-lang.org/#generation): 3-4x faster than ComfyUI ([try it in the browser](https://strict-lang.org/moss/MossWeb.html))
- [H3 video generation](https://strict-lang.org/#generation): about 2x faster, and [H3 image generation](https://strict-lang.org/#generation): 2-4x faster
- [Leibniz benchmark](https://strict-lang.org/#leibniz): 2x faster than C on the official AMD EPYC runner, 4x on an i9-13900KF
- [Performance](https://strict-lang.org/#performance): game-engine stress tests, some rendering benchmarks 2-10x faster than Unity, plus image blur and [FractalZoomer](https://strict-lang.org/games/FractalZoomer/FractalZoomer.html)
- [Games](https://strict-lang.org/#games): Quillhop, Racing Game, Tiny Bat, FractalZoomer and the smaller games play in the browser. SoulCraft, Arena Wars and WebWars are on the way

Language docs: [Getting Started](https://strict-lang.org/docs/GettingStarted), [Overview](https://strict-lang.org/docs/Overview), [Benchmarks](https://strict-lang.org/docs/Benchmarks), [Projects](https://strict-lang.org/docs/Projects), [Platforms](https://strict-lang.org/docs/Platforms).

Every type is one `.strict` file, and the file name is the type name. Members come first (`has celsius Number`). A method such as `ToFahrenheit Number` starts with the tests that show how to use it (`TemperatureConverter(100).ToFahrenheit is 212`), then the implementation. Values are immutable, and there is one way to write each thing, so `strict check` and those tests accept or reject generated code without a line-by-line review. [The same example is in the docs](https://strict-lang.org/docs/Overview#a-first-look).

Almost every unit test finishes in well under a millisecond. That is why a large codebase can run many millions of mutation tests in seconds: each mutant is one tiny change, and the tests that catch it are already that fast. Strict is the exact low level layer under a higher level system that is not released yet, [Ben](https://github.com/strict-lang/Ben) and [Solver](https://github.com/strict-lang/Solver). Their goal is millions of lines of code and tests per second, and solving new programming problems in a few seconds, 8 to 16 of them at once. Some searches try millions of variations and keep only what Strict accepts, so a world knowledge base of skills grows with the work. This is not an LLM. There is no pre-training. It is an expert system of knowledge and skills, and it becomes more useful the more it does and learns.

What Strict does today:
- **Self-hosted**: parser, type inference, validators, the Strict VM and the native code generator (MLIR and LLVM) are written in Strict, and `strict` builds itself.
- **Sub-millisecond tests**: `strict test` runs the inline tests on the Strict VM. SCrunch in VS Code shows passing lines and the values of each line while you type. After the tests pass, mutation testing runs on the same VM.
- **Native speed**: SIMD and AVX, automatic parallelization across CPU cores, NVIDIA GPUs with tensor cores (no CUDA toolkit needed), AMD GPUs through HIP, Metal on macOS, and WebAssembly for the browser. Values are immutable, so a pure recursive or looping method of numbers hands back its kept result for arguments it already saw (`Examples/Algorithms/Stairs.strict`: 80 steps of a doubling recursion in a millisecond).
- **Platforms**: the same source builds for Windows, Linux, macOS, Android, iOS and the web. See [Platforms](https://strict-lang.org/docs/Platforms).
- **Real workloads**: Qwen3.8 27B and the other Qwen3 models, Moss image generation, H3 image generation, H3 video generation, GPT-2, image processing, and the DeltaEngine games (SoulCraft, Arena Wars, WebWars, Quillhop, Racing Game, Rocket Commander, Forest, FractalZoomer, Blocks, Breakout, Artifex, Tiny Bat, GhostWars, Armies of Steel). C and C# libraries get generated bindings. The project list is on [strict-lang.org](https://strict-lang.org/docs/Projects).

![Strict Layers](https://strict-lang.org/img/StrictLayers.svg?sanitize=true)

# Strict library
This repository is the compiler, the runtime and the standard library in one. Any folder containing `.strict` files is a package. The root folder holds the types with special language treatment, imported by default everywhere:
- Boolean, Number, Text, Character, Byte
- List (`Sorted`, `Merged`, `Slice`, `Insert`, `Unique`, `Average`, `Median`, `Shuffled`, ...), Dictionary, Range
- Error (with stack traces), Logger
- Time, Duration, PseudoRandom (deterministic, seeded), MovingWindow, PriorityQueue
- traits like Any (every type is Any), App, Generic, Mutable, File, Directory, Realtime (a game: its Presented ends a frame, the collector cleans up then)

More specific types live in packages like `Math`, `ImageProcessing`, `NeuralNetworks`, `MachineLearning`, `Compression`, `Json`, `Xml`, `Regex` and `Examples`, each with a short README. Strict is not a general purpose language: websites, databases or complex apps belong into external code, which Strict calls through native packages (C) or which calls Strict through generated libraries (C, C#).

An optional value uses `or None`, it can be checked but never assigned:
```
has Parent Context or None
if Parent is None
	logger.Log("This is the root")
```

# How to use
The base types are the documentation: every method starts with tests showing how to use it. Tests are `is` comparisons (`==` elsewhere, `=` assigns), every expression must be true or execution stops with an Error.

[!IMPORTANT]
Bootstrap a fresh checkout, or a `strict` too old to build the current sources (a failed `strict build` of strict runs it by itself when `Compiler/Bootstrap.mlir` is newer than `strict`), from the checked-in seed with `Compiler\Bootstrap.cmd` (Windows) or `sh Compiler/bootstrap.sh` (Linux and macOS): it stops the servers of an old `strict`, builds a temporary compiler from the seed (`llvm-split` cuts it into 8 parts compiled side by side), which builds a release `strict` (no binaries are in this repo), and that `strict` builds itself once more with GPU code and the current compiler. A `strict` that is already there stays until the new one passed the install checks: the seed builds `strict.stageseed` beside it. A first bootstrap has nothing to keep and skips the 8 install checks (`STRICT_BOOTSTRAP=1`), its second stage is the proof.

A long garbage collection only warns, so the first compiler still finishes on a tight machine. After changing the compiler rebuild it with `strict build strict`; building twice gives identical output. The `strict` command itself is `Compiler/Strict.strict` (with `Compiler/Command.strict`, so the base types in the Strict folder depend on nothing above them); in the Strict folder `strict build`, `strict build strict` and `strict build Compiler/Strict.strict` all build it into `strict.exe` there. `strict` also rebuilds itself before a command when its sources or the git history are newer (a failed rebuild keeps the current one until the sources change, a command that finds another `strict` rebuilding it does not wait and runs with the current one); an `obj/Strict.hold` file in the Strict folder holds that off while compiler sources are half done.

## Command line
`strict` (`strict.exe` on Windows) is in this folder next to the base types, put it on the PATH. No .NET or other runtime is needed (the C# implementation that bootstrapped Strict is commit [4e4fc3da](https://github.com/strict-lang/Strict/tree/4e4fc3da6da3075da38dc3bd2f683ef27e34b26c) in the history).
```
strict Examples/Sum.strict 5 10 20        run Examples/Sum.exe with these arguments, built first when outdated (or `strict Sum` in Examples)
strict run -c "logger.Log(1 + 2 to Text)"  run these lines as the body of Run on the VM of the resident server, no file is written
strict run Examples/Values.strict         run a script file the same way, it knows the types of its folder: logger.Log(ArithmeticFunction(10, 5).Calculate("add") to Text)
strict test Examples/Sum.strict           explicitly run this file, including Slow tests, on the VM
strict test Examples/Sum.strict Run       explicitly run the tests of one method
strict test Examples/Sum.strict unit      run only unit tests, no mutation testing (a folder on the VM too)
strict test Math mutations                mutate every method of every file of Math (a folder run only takes a sample)
strict test Math full                     remove all obj/ folders in Math, then retest everything with Slow tests and all mutants
strict build Examples/Sum.strict          pass cached or current unit tests, then build Examples/Sum.exe
strict build Examples/Values/OwnLength.strict  a type without Run: build obj/OwnLength.test.exe and run it, the exit code is its failed tests
strict build FractalZoomer web            build FractalZoomer.strict for a platform (web, linux, windows, android, ios), in FractalZoomer/ also just strict build web; a folder build skips a page program (its own Name.shell.html, no Socket or Http) unless web is given
strict build Examples/Sum.strict windows  also the executable in Release/Windows (Release/<Platform> on other systems)
strict build Examples/Sum.strict linux    also the Linux executable in Release/Linux (on Windows through WSL)
strict build Examples/Sum.strict web      .html, .js and .wasm for the browser in Release/Web (Emscripten, installed when missing)
strict build Examples/Sum.strict web edit faster web build to try an edit (no wasm-opt, no Closure, also for games), publish with web
strict build Examples/Sum.strict android  arm64-v8a shared library and assets in Release/Android (Android NDK)
strict build Examples/Sum.strict ios      arm64 iOS static archive and assets in Release/iOS (native packages need Xcode)
strict build Examples/Sum.strict ios simulator  the same for the iOS Simulator of this Mac
strict build Examples/Sum.strict full     remove all obj/ folders in Examples, then build everything again
strict build Examples/Sum.strict fast     quick build here: GPU loops run on the CPU, no Release (refused for NeuralNetworks and games)
strict build Policy.strict library        Policy.dll (.so, .dylib) exporting the public methods for C and C#, plus Policy.cs
strict build Games/App/App.strict         a windowed program goes into Games/App/Release with its Content (macOS: a signed .app)
strict check Examples                     validate a folder (type rules, unused members, limits)
strict format Examples/Sum.strict         print the file in its canonical form
strict test Examples/Sum.strict native    build and run the tests natively
strict test . native --no-recursive       build and run only the root types' tests
strict test Examples/Sum.strict shown     run every test, including Slow, and print each one, without mutation
strict test A.strict candidates:B.txt     test candidate bodies: A.strict holds the members and tests, B.txt the
                                          rest of each candidate (body, helpers, constants) separated by --- lines,
                                          each prints Candidate N and its results, exits with the failed count
strict test Examples/Sum.strict lines     run the tests natively, then show how often and how long each line ran
strict test Examples/Sum.strict values    run the tests on the Strict VM, then show the values each line produced
strict test Examples/Sum.strict profile   run all its tests on the Strict VM, sample the running line every ms, show the slowest lines and methods
strict update .                           download the packages of a folder again
strict version                            version and build time of this strict executable
```
- `strict <file or Type> [arguments]` always runs the fastest way: a program runs its executable for this platform, built first when it is missing or older than its sources, `strict` or `Compiler/NativeRuntime*.mlir` (the check of `strict build`, so the first run after a rebuilt `strict` builds it again), in the folder strict was started in; a type without `Run` runs its native tests (`.test.exe`), built first when outdated, and while they passed and nothing changed it reports them passed without running them again. Other platforms need `strict build <file or Type> <platform>`. strict works from the project folder of its file (the nearest folder above with a `.git`), so `strict Name` in a game folder builds with the packages of its project. `strict build` needs the file's unit tests to pass on the VM first, a type without `Run` produces its unit-test executable. Test failures and toolchain errors fail the command.
- Build outputs: a console program builds next to its source (`Examples/Sum.exe`, Linux and macOS without extension), a windowed one also into `Release/<Platform>` with its Content (packed first by the game's content builder when its folder has one: the one file named `*ContentBuild.strict`, a program called with the Content folder and the target folder; two of them are the Error `SeveralContentBuilders`), every platform build (`windows`, `linux`, `web`, `android`, `ios`) into `Release/<Platform>`, desktop ones with their GPU code (`.ptx`, `.fatbin`, the runtime kernels shared by the programs of the folder as `shared.runtime.ptx` and `.fatbin`) in its `ptx` folder so the folder runs on another PC. A program gets GPU code only when a loop is worth the GPU (a reduction, rows, products or at least 16 times the work of a doubling per element) or it calls a GPU native like `Attention`; cheap loops alone (filling, copying, picking) stay on the CPU, and building with `STRICT_GPU=all` keeps them all. Shipped GPU code nothing needs anymore is removed from the `ptx` folder. Everything else a build or test run writes (`.strictbinary`, `.mlir`, `.ptx`, `.fatbin`, `.nativecache`, test executables, ...) goes into `obj/` next to the source; a program reads its GPU code from next to it or from that `obj/`.
- `strict test` of a file or folder also runs mutation testing on the VM: each method written in the file gets mutants (a comparison always true or false, the result replaced by its default, a reassignment or call dropped, + and - or * and / swapped, a text emptied, a use of a constant replaced by 0, "" or false), compiled without loop peeling and hoisting and with the type's own constants kept as calls so each mutant is one source edit; constants themselves are not mutated. Every mutant runs alone and is killed by any failing test of its type; a survivor is a `MutationSurvived` error with its method source that fails the run. A mutant whose tests run out of time (10 times what they took, tried twice) or whose run the VM had to stop is not counted as killed, it is reported as `timed out` or `stopped by an error` and fails nothing. Each run prints one line per file (`Math/Size.strict: 41 mutants in 6 methods: 38 killed, 2 timed out, 0 stopped by an error, 0 not written in the source, 1 survived`) and the methods that were not mutated with the reason, survivors excused by `EquivalentMutants.txt` are named. A change of a value the VM ends with an error inside a test (like `IndexOutOfRange`) is a failed test and counts as killed. A mutant no test can tell from the code is listed in the `EquivalentMutants.txt` of its folder as `Type.Method: replaced - with +: why the result is the same` (the text of its survivor line and the reason): it fails no run any more, and a listed line that matches no survivor of a file run is a `MutationEquivalentNotFound` error. Not mutated, and reported: base package types, the compiler packages `Compiler` and `Bytecode` (specialized code that builds and runs Strict, their survivors only ask for more corner case fixtures), the speed probes in `Probe`, `NeuralNetworks` (highly optimized numeric code, its tests and benchmarks run it heavily), the VM package `Runtime` (what runs of it is the native code compiled into strict, so its mutants would not run), methods whose tests read files, fail or take over 1 s (0.1 s in folder runs), and methods that reach (or whose tests reach) file, process, socket or GPU input or Random; mutants of values that only reach Error details, log output or loop counts are skipped, so are comparisons on a loop line (they only time out or stop early) and the mutants that skip a shortcut (forcing past an `if` that returns something other than an Error, forcing a `then`/`else` into its only branch that calls something, neither branch building an Error), and mutation runs cannot write, delete or run tools. Only `strict test File.strict` and, for every file of a folder, `strict test Folder mutations` (or `full`, which empties the obj folders first) mutate everything. Folder runs are light: they skip Slow methods and test one random mutant round of 3 random methods per file, so each run checks other mutants, and their line ends with the methods drawn (`a sample: Area, Width`): a clean one proves little and is never kept. The whole result is kept in `obj/Name.mutations` (count and reasons too) until the file, a type it uses or the compiler changes; a second run of the same file waits for it and prints that result again. Exit 0 and `All tests passed` of a whole run prove that every test of the type passed and none of the counted mutants survived, nothing about the methods named as not mutated, the timed out mutants or the kinds of mutants skipped above. At most 26 mutation runs (one process each, all rounds of a file in it) run at once per strict installation, the others wait for a free `obj/mutation<N>.slot` next to strict. `unit`, `shown` and the test steps of `strict build` and `strict check` skip it. `shown` still runs every method, including Slow, and prints each test; a fresh bytecode cache does not skip that print.
- `strict build`, `strict test` (also `native`), `strict check` and `strict run` (not `lines`, `-` or scripts that read input) hand their request to a resident `strict serve` that keeps loaded types in memory for tests (until their source or one it mentions, directly or over others, changes), and the type inference of the files a tested file depends on while none of them changes and none of them mentions it (a rewritten test file with unchanged dependencies is inferred alone); the first call starts it and hands its request over once it is up (it runs the request itself when the server is not up within 3 s), it exits after 5 minutes without requests or when `strict` changes. Up to 4 servers run side by side, each keeps the `STRICT_*` settings (`STRICT_THREADS`, `STRICT_GPU`, ...) it was started with, a server of one's own is named by `STRICT_SLOT` (any text), `STRICT_THREADS` is the number of threads (1 to the logical processors, anything else ends the program): a call skips a busy server and one with other settings and uses or starts the next. A call that finds no server runs locally, `STRICT_SERVER=0` always runs locally. `strict stop` ends the server and everything it runs (requests in progress are killed with their child processes).
- Files whose tests passed on the VM get an `obj/Name.strictbinary` (their bytecode, what else it needs is listed as links with the methods used, a used type keeps only the methods asked for in its own `.strictbinary` and gets more when a program needs them): while it is up to date (it stamps every source it was linked from, also the types its linked types use, and the strict executable that compiled it) `strict test` reports them as passed right away and running and building reuse it. Desktop builds and native tests keep a `.nativecache` stamp and print `Up to date` when nothing changed.
- `strict` keeps working as it is built, also when compiler sources change. To change it run `strict build strict`: it moves the running executable to `strict.old.exe` (for comparing old and new; to `strict.old2.exe` and up while a process still runs an older copy, the next build removes the ones no longer running), `strict stop` ends the server of the old one. First the new executable checks the changed files (more than 8: the folders Compiler, Bytecode and Runtime) and tests Bytecode, Runtime, Expressions, Validators and Compiler natively, as many at once as free memory allows (2 GB each, the longest first; `New executable checks`, about 3 minutes on a large machine). With 8 cores or fewer, 16 GB or less, or in the first bootstrap (`STRICT_BOOTSTRAP=1`) the native tests and the Check programs below are skipped with one line saying so, `STRICT_FULL_GATE=1` runs them anyway; check, the second stage and the fixpoint always run. Before `strict` is replaced the new executable has to build the compiler once more (`strict.stage2.exe`, removed again) and that second stage has to pass `strict test Json unit` (`Second stage built and tested`, about a minute more) and has to emit the module the first stage was built from: when its `Compiler/obj/Strict.mlir` differs (the generated code changed, or a part of a warm build was stale) the first differing lines are printed and a third stage is built (`Third stage built`), then the tested second stage is installed when the third emits the same module again, otherwise nothing is: every other repository runs this executable at once, and a compiler can pass all its tests and still build one that does not work. On Windows 9 Check programs then run on the new executable one after the other (`GateChecks`: served verdicts, caches, linked homes, mutants, test selection, candidates, threads, the parallel pool, the command line; `9 Check programs passed`, about 2 minutes more), the first that fails is named and nothing is installed. `STRICT_STAGE=0` skips the second stage, for a quick experiment only. With `STRICT_STAGE=1` (or 2, 3) nothing is replaced and the build stays next to it as `strict.stage1.exe`, to compare `Compiler/obj/Strict.mlir` of two stages by hand. Every Windows program is replaced this way, so a program can be rebuilt while it runs. A resident program (one that keeps a `Resident` server, `obj/strict.server*` next to it) that runs from the replaced executable is stopped and started again with its arguments (`Stopping <file> (process N)`, `Started <file> again`): detached and hidden in the folder the build runs in (the folder of the old process is not known), also when it had a visible console window; for `strict` only its `serve` processes, never a running build or test. A process that does not end fails the build with its id and file.
- Icons: a program uses `Name.ico` next to it or `<Folder>/<Folder>.ico` (else `Strict.ico`) for its executable. Web builds copy that own icon into `Release/Web/favicon.ico` and link it in the page, without one the page links https://strict-lang.org/img/favicon.ico; a `<Name>.shell.html` with its own `rel="icon"` keeps it.
- Web pages: the page (its `<Name>.shell.html`) hands lines to `Process.InputLine` with `Module.strictInput(text)`, writes uploaded files into the program's file system with `Module.strictFile(name, arrayBuffer)` (with `Process.InputLine`) and maps file names to URLs in `Module.strictFiles = { 'taef2.safetensors': 'https://huggingface.co/...' }`: a mapped .safetensors or .gguf file is read in 16 MB range requests, any other mapped file whole into the program's file system before it starts (a tokenizer folder for `File` and `Directory`); both are kept in the browser's origin private file system for the next visit, and every block downloaded prints `Downloading <name>: <MB> of <total> MB`.
- Standard input: `Process.Input` reads all of standard input, `Process.InputLine` reads the next line without its line break (`""` at the end), and `Process.InputLines` reads every remaining line until standard input ends (`for Process.InputLines`).
- Exit codes: 0 success, `test` returns the number of failed tests, `build` returns nonzero on a compilation or toolchain failure, 2 wrong usage (also a program argument that is no valid Number or Boolean for its `Run` parameter) or a missing file, an unhandled Error from `Run` exits with 1.
- `strict check` prints each issue as `<File>.strict:line <N>: <Rule>: <detail>`, then runs the unit tests. Folders must not use each other in a cycle: every folder edge of a cycle is a `PackageDependenciesMustNotCycle` issue and fails the check (`Runtime/Core/CheckCycles`). A project outside Strict adds its own rules as programs in its `Validators` folder (`Examples/ProjectRule`): each gets every checked file as `Run(files Texts) Number`, logs its issues in that form and returns their count.
- Types are looked up in the current folder (and its sub folders in a project; in a git repository a folder git ignores, like a `Data` folder with user data, is never listed, a new folder that is not ignored counts at once, the answers of `git check-ignore` are kept in `obj/Strict.folders` until the `.gitignore` of the repository changes), next to `strict` (base types and packages like `Math`), in the projects next to the current one (git repositories only, the folders of their tracked `.strict` files, read in place, never copied; a folder that is no repository or holds no tracked source is not listed), then in GitHub repositories linked in the project's README and github.com/strict-lang (downloaded into the project with a `.origin` file).
- Errors before anything runs: `TypeNotFound`, `ParsingFailed`, `NameNotFound`, `MethodNotFound`, each with file and line. At runtime an Error prints its name and the stack trace back to the `.strict` source (at most the first 40 and last 10 lines), each line with the parameter values of its method (`at Moss.Generated(seed 6, line "12 monkeys") in Moss.strict:line 8`; texts cut after 40 characters, lists up to 4 values, other types by name, a native program shows the first 4 parameters), a call nested too deep returns `StackOverflow`.

Needed tools: `mlir-opt`, `mlir-translate`, `llvm-split`, `clang`, `opt` and `llc` of LLVM 22 (on Windows the msys2 ucrt64 `mlir` package and the LLVM release). `Compiler\Bootstrap.cmd` and `strict` install them when missing (Windows: winget and pacman, Linux: the LLVM release into `Tools/`, macOS: conda-forge with micromamba into `Tools/`), so a fresh Windows PC needs only winget (included in Windows 10 1809+). When `C:\Program Files\LLVM\bin\clang.exe` can compile and link a C file with the Windows SDK (`-Wl,-Brepro`, `-Wl,/STACK:67108864`), that MSVC link is used and nothing else is installed. Without the SDK, `Bootstrap.cmd` installs the msys2 ucrt64 clang (`compiler-rt`, `clang-libs`, `clang`) and targets `x86_64-w64-windows-gnu` with the ucrt64 sysroot. That link drops the MSVC `/DEFAULTLIB:legacy_stdio_definitions.lib` metadata (MinGW's libucrt already defines `snprintf`; there is no `liblegacy_stdio_definitions.a`) and does not pass `--gcc-toolchain`, which the ucrt64 clang ignores. The checked-in seed still spells the MSVC flags; on that fallback `Compiler/WindowsClang.c` rewrites them until `strict Compiler/Seed.strict` is run again with `STRICT_GPU=0`. The choice is remembered in `obj/windows-link`. Smart App Control blocks the msys2 tools (`mlir-opt.exe`); turn it off under Windows Security, App and browser control (on an older Windows 11 that cannot be turned back on without reinstalling Windows; an updated Windows 11 can turn it back on), or on a managed PC have `C:\msys64\ucrt64\bin` allowed. A build reruns a crashed external tool once (`ToolRunner.Retried`). On Windows the installer also brings msys2's gcc and lld (a machine set up before they were added: `C:\msys64\usr\bin\pacman.exe -S --needed mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-lld`, without them everything below is skipped): the first build makes `Tools/StrictLower.<hash>.dll` from `Compiler/NativeLower.cpp` (about 20 s, once per machine and per version of that file) and an edit that changes up to 40 KB of MLIR is lowered in process instead of starting `mlir-opt`, `mlir-translate` and `clang` (same objects, a one-line edit builds in 0.36 s instead of 0.54 s); bigger builds keep the tools, which run in parallel. `STRICT_LOWER=tools` keeps the tools for everything (the resident server reads it when it starts), a failed build of the library leaves its reason in `Tools/StrictLower.<hash>.dll.failed` and is not tried again until that file is deleted.

## Unit and functional tests
Unmarked inline tests are unit tests: each should take under 10 ms, the hard limit is 200 ms of CPU time of the test thread on the VM and natively (other processes running meanwhile do not count, a test waiting longer than 2 s is too slow as well) (slow CI machines, parallel runs), including its leading local setup. A test over its limit, right or wrong, is too slow, neither passed nor failed: `Test too slow: <test> in <method> at <file>:line <number> (<milliseconds> ms)` instead of its `Test passed: ` or `Test failed: ` line, with no `got:` line. The run goes on with the next test, the exit code counts too slow tests like failed ones, and the summary of a file with any is `<failed> tests failed, <slow> too slow, <count> not judged in <file>` (without one it stays `<failed> tests failed in <file>`). The VM stops a test that never returns at its next call or step check, natively and inside a call into the operating system a watchdog has to end the process: that line ends with `(stopped, the tests after it in this process are not judged)` instead of the milliseconds, a native run counts those in its summary, the VM prints `Tests not judged: <count> in this file, files not tested: <count>` (without the server; with it the call is waited for). Shared constants initialize on first use, once per run, native libraries build on their first call and the GPU opens once: that time does not count for the test that first used them. The tests of the internal packages `Compiler`, `Runtime`, `Bytecode` and `Expressions` count as Slow: builds, checks and folder runs skip them, CI and explicit runs test them (`strict test Compiler/File.strict unit` runs that file's unmarked tests, not its `slow` ones).

End a method header with `slow` to make its tests functional (file, model or application integration): `Loaded(path Text) Image slow`, `Deleted(path Text) slow`. Callers see the plain return type. A method doing file, directory, process or network input or output, directly or through the methods it calls, must be slow (`InputOutputMustBeSlow`, `strict check`): `File`, `Directory`, `Process` and the `Socket` and `Http` calls carry the mark themselves, `Run` and the internal packages need none. An unmarked test may call a slow method with a small fixture but still has to fit its budget. A slow test should take 10 ms to 1 s on the VM: from 500 ms on its run prints a `Test slow:` line recommending `native`, one taking longer than 1 s is a `Test too slow:` line (mark the method native). The VM watches itself without timing calls: a test still running after 1 s prints `Test slow: <test> has run 1 s on the VM` right away and is stopped after 60 s, and every 4096 steps a method (not `Run` or the test runner) checks how long it has computed: after 1 s of thread time it prints `Slow: Type.Method line N has computed 1 s on the VM`, after 10 s it and its callers stop with `MethodMustNotRunOverTenSecondsOnTheVm` (waiting, like a server between requests, does not count). End the header with `native` instead (`Generated(model Text) Numbers native`) for tests that only make sense compiled, like a forward pass of a 4 MB model: native counts as slow everywhere else, but the VM never runs its tests, only `strict test File.strict native` does, and a VM run ends its summary with the number of native methods it left out.

An optional second argument names the root, the folder of Strict's base types (default: the working folder when it has `Any.strict`, else the folder of `strict.exe`). Any spelling of it (backslashes, a slash at the end, another case, `..`) is the same root. A second argument without `Any.strict` in it is an option, not a root, and a `strict.exe` with no `Any.strict` beside or above it ends with `RootNotFound`.

Builds, checks, folder tests on the VM, VS Code typing checks and value tracing skip Slow tests and the fixtures only they use. `strict test File.strict` and `strict test Folder native` include them, `strict test File.strict Method` selects one method, `native` or `lines` keep that selection. `strict test Folder nightly` is the daily run: the slow tests of every file on the VM (quietly, no mutation), then all tests including native ones built natively (`.github/workflows/nightly.yml` runs it at 03:00 UTC). No test runs again while its code is unchanged: `obj/Name.strictbinary` keeps the passed unit tests with the stamps (time and length) of every source they depend on and a hash of the file itself, nothing is kept when one of them changed while it was read or tested, an empty file is a `SourceIsEmpty` error, `obj/Name.slowpassed` the slow ones (the time of that `.strictbinary`, so any change runs them again), `obj/Name.nativecache` and the test executables the native runs. `strict File.strict` runs its unit tests (neither slow nor native) and then `Run`, only when it has to build: silent for the first 5 s apart from failures, then every line as `Still testing after X s: ...` and one summary line. Only automatic unit runs write `.strictbinary`, explicit functional runs execute every time. See `Runtime/README.md` for the VM and `Compiler/README.md` for the build pipeline.

## Rules worth knowing
- Limits: 120 characters per indented line (240 for a constant), per method at most 10 leading test lines, 10 top-level plain assignments or `constant` lines and 10 other lines (`mutable`, `if`, `for`, `return`, nested lines, the result) (the VM loop `Frame.Finish` 12), 18 methods (not for base types), 15 members, 40 constants, nesting depth 5. Files in a `Generated` folder get 10 times as much, in a `Content` folder twice as much. A method has at most 4 required parameters (`ParameterCountMustNotExceedFour`: a parameter with a default does not count, a `Run` with only Text, Number, Boolean or Texts parameters is the command line), a name has 2 to 50 characters (`NameMustHaveTwoToFiftyCharacters`: only x, y, z, X, Y, Z, W, `Number.E` and the letters of `Key` are shorter), no factor for any folder. `RuleExceptions.txt` in the project folder excuses old code, one line each as `check` prints it: `<file>: <rule>: <what>`, with `: <reason>` behind it when it can not be changed (a C signature). A line nothing needs any more (`RuleExceptionNotNeeded`), with an unknown rule or a missing file (`RuleExceptionNotValid`) fails the check, so the list only shrinks; `strict check . baseline` writes it once and refuses when it is there (`BaselineExists`). A `.strict` file is ASCII only (`SourceMustBeAscii`, also refused by `strict test`, `build` and `run`): other text is loaded from a file or built from its code points.
- Precedence from loosest to tightest: `then`/`else`, `or`, `xor`, `and`, comparisons (`is`, `is not`, `is in`, `is not in`, `<`, `>`, `<=`, `>=`), `in`, `+`/`-`, `*`/`/`/`%` (left to right: `a % b / c` is `(a % b) / c`), `^`, `to`. A prefix `not` belongs to the one operand that follows it and needs no brackets inside `and`/`or` chains: `isOpen and not isLocked or isForced` is `(isOpen and (not isLocked)) or isForced`; negate a comparison with `is not`, `is not in` or brackets (`not (a < b)`).
- A conditional as one of several arguments needs brackets: `Text(value, (isShort then 2 else 4))`.
- The condition of `if`, `else if`, `then` and `for as long as` is a Boolean, `strict check` refuses any other type (`ConditionMustBeBoolean`): write `if number % 2 is not 0`, not `if number % 2`.
- Constraints follow `with`: `has Width Number with value > 0`, `Run(frames = 0 with value >= 0)`. A value that does not fit is `Error("ConstraintNotMet: ...")`, an Error that a `from` returns stays that Error.
- A decimal is a Number with a step: `has price Number with Step 0.01` rounds every value going into it (half to even), plain Number arithmetic stays binary. Only a Number has a step (`StepMustBeOnNumber`).
- Sums in a `for` may be added in any order (vectorized, parallel), compare sums of fractions with `IsNearlyEqual`.
- `(x)` is a list with one element, brackets around operators only group: `(5 + 3) * 2 is 16`.
- `and`, `or` and `xor` of Numbers are bitwise: `12 and 10 is 8`.
- Operators are methods and their argument is checked like a call argument: `2 - "a"` is `ArgumentTypeMismatch`, `"a" - 2` is `MethodNotFound` (Text has `+` and `<`). `+` with a Text on either side joins (`"x" + 2`, `2 + "x"`), a list joins only with `to Text`. `Mutable(1, 2)` is `TooManyArguments`.
- `and` and `or` of Booleans short-circuit: the right side runs only when the left side does not decide the result, on the VM, natively and in GPU kernels, so `list.Length > 0 and list(0) is 1` is safe on an empty list (`Boolean` and `Examples/LoopSpeed` `Rising` pin it). An Error check keeps its place too: `7 % number > 2 and Rest is not Error` runs the left side first and returns its Error (`Examples/ErrorOrder`). Only the check of a name the left side uses is asked first, so `found < 3 or found is Error` does not return the Error it checks for (`Examples/ErrorHandling` `IsSmallOrMissing`).
- Keywords (`from`, `to`, `is`, `in`, `and`, `or`, `not`, `constant`, `mutable`, ...) can't be names, `value` and `index` can't be declared in a method with a loop and no member is named `value` (it is the instance in every method). In a method that changes its object `value` stays the object as given: after `items(0) = amount` the member `items` is the changed one and `value.items` the one the method was called with (`Examples/Values` `Tally` pins it). A variable is declared once: a plain assignment, a `mutable` or a `constant` must not repeat a parameter (`VariableHidesParameterUseDifferentName`) or a variable of its own or an enclosing block (`NameAlreadyDeclared`), sibling blocks like `if` and `else` may each declare it. A parameter of a method is not named like a member, and no parameter like `value`, or like `index` or `outer` in a method with a loop (`ParameterHidesMemberUseDifferentName`): a method has one name space, so `strict test` and `strict build` refuse it like `strict check` does, the member is never read in its place. A parameter of `from` may be named like a member, it is the value that member gets (`has numbers` with `from(numbers Numbers)`).
- The innermost name wins: a method, member or variable named like a type hides it (also right of `is`), `outer.Marker` is the type. A constant of a member's type does not: with `has holder Holder` and `constant Wave` in Holder, a bare `Wave` stays the type Wave. Inside a loop `outer` is the value outside the loop, `outer.Marker` there is reported as ambiguous. A bare name in a loop body means the member of `value` when it has one, `Length` in a loop over numbers stays the own method: numbers have no `Length` of their own, only their `iterator` does.
- Members don't repeat their type when the name says it: `has number`, not `has number Number`.
- A member default is a literal, a constant, an empty `List(...)`/`Dictionary(...)` or a one-member type with literal arguments.
- A member of a type with a `Generic` member names that member's type: `has holder Holder(Size)`, not `has holder Holder` (`GenericMemberTypeMustBeNamed`).
- A type answers the methods of a member it is made of: its only member (`Text.Length` is its characters' `Length`) or a member named after its type (`has TextReader`). A call reaching any other member is written out, `function.method.Slots`, not `function.Slots` (`MemberMethodMustBeWritten`).
- Test lines are Boolean comparisons at the start of each method, every method needs one. Two whole numbers are equal in a test only when they are the same, numbers with a fraction when they are nearly equal (`Number.IsNearlyEqual`, `Examples/AssertionPrecision`). A failing test prints what it got as Strict code to paste as the expected value. A leading line with a Boolean value is always a test, any other line ends the tests: setup for a test is a test too (`Directory.Create(path) is not Error`).
- Every value is used: a line in a method body that is not its last line must have no value (`ResultMustBeUsed` when it compiles), only `numbers.Add(5)` on a `mutable` list, a changing call and a call returning nothing are allowed. Any other result, also a Number like `numbers.Sum` or one that can be an Error, belongs in a condition, a comparison, an assignment, an argument, the result or a test line. A call returning nothing returns its Error to the caller, so it is not checked with `is Error` just to throw the result away.
- A method either reads and returns data or writes (create, delete, change, save, send, close, ...) and returns nothing, a failure is an Error: `Directory.Create(path)` (missing parent folders too), then `Directory.Exists(path)` to know more. A creating method may return the owning type or a handle type whose name ends in Handle. `strict check` reports any other result, including Boolean, Number and Text, on a writing method in a type with native methods as `WriteMustReturnNothing`. `Socket.Connect`, `Socket.Accept` and `Http.Started` are reads, one result for each connection.
- `File(path).ReadText` and `.ReadLines` of a missing file or a folder is `Error("FileNotFound: <path>")`, of a file that exists but can not be opened (held by another program for longer than about 50 ms, or without read rights) `Error("FileNotReadable: <path>")`, the path as given. An empty file reads as `""` (one empty line), `File(path).InMemory(text)` counts as existing. `Exists`, `Length`, `Modified` and `ReadBytes` give no Error (a missing file has no bytes).
- Inside a loop a bare method name is the own method of the type, else the element's (`for texts` then `Upper`). A name that is a method of both is refused by `strict check` (`LoopMethodMustBeUnambiguous`): write `value.Name` for the element or `outer.Name` for the instance. A method the element only gets from its member (`Key` of a Text's characters) never hides the own one. A method the type answers through its own member counts as its own (`Length` in a `for characters` of a type made of characters is the type's, not 1 for each character); when the element reaches it too, `strict check` refuses it the same way.
- Outside types that the short name cannot reach are written `package/folder/TypeName` only in declarations, method bodies use the plain type name; packages come from the README.
- `constant` for values computed from constants, a plain assignment (`total = input + 5`) for everything else that doesn't change, `mutable` only when a value really changes. A constant that calls a method, joins lists or nests values that are not only numbers (`TypeInference(KnownTypes(...), NoShapes)`) is built once, a number, a text and a value made of numbers (`Complex(1, 0)`, `Size(Width(2), 3)`) are put where they are used; the default of an omitted constructor argument follows the same rule.
- An Error is handled where it shows up (returned, kept in a variable or checked with `is Error`), any other use returns it to the caller with one more stack trace line. A check of a call that cannot return Error, such as `PseudoRandom.Next`, is `ErrorCheckCannotFail`. `ignore(File.Delete(path))` calls and drops the result and any Error, the only way to drop an Error on purpose; the call must not change a mutable value (`IgnoredCallMustNotChange`), and `x is Error then a else a` is `ConditionalBranchesMustDiffer`. See `Examples/ErrorHandling.strict`.
- A result, member or parameter can have one of several types: `IsJobDone Boolean or Text`, `has input List(Number or Text)`. `value is Number` on such a value is tested when it runs and `value` is a Number in its `then` or `if` branch; on one known type it is decided when compiling. Only the Any methods (`to Text`, `is`, ...) can be called on it (`Examples/ListFiltering.strict`). Natively an or-type holds one of Number, Boolean, Character or Byte and one type whose values are references (Text, lists, records), in one 8 byte word: the test asks whether the word is a reference.
- A call of a method returning `Mutable(...)` as a statement (`numbers.Add(5)`) changes the `mutable` variable it is called on.
- A method assigning a `mutable` member changes the instance it is called on, which has to be a `mutable` variable or member: `mutable ticker = Ticker(0)`, then `ticker.Next` twice gives 1 and 2 (`ChangingCallNeedsMutableVariable` otherwise). A change of an element or of a member of a variable (`rows(0).Add(5)`, `holder.ticker.Next`) would be lost and is reported the same way: assign the changed element or call it in a method of the owning type.
- A parameter whose type has changing methods is a reference: `ColorValue(random)` with `mutable random = PseudoRandom(7)` advances `random` itself (its `from(random PseudoRandom)` calls `random.Get(0, 1)` three times), a value that is no mutable variable is passed as a copy.
- A mutable object is not passed (as receiver or argument, itself, as a member list, in a list, or through a call that gives it back) in a call, operator or list in which another argument changes it: `Show(tal, tal.Note(5))` and `tal.Show(tal.Note(5))` are `ArgumentMustNotBeChangedInItsCall`, also when the change happens in a method it is handed to. Call `noted = tal.Note(5)` first, or keep `copy = tal` to pass it as it was. Numbers, texts and other values without changing methods may be read next to a change (`tal.note + tal.Note(5)`, left to right), so may two different objects. A call counts as a change only when its method is proven to change: it assigns a `mutable` member or an element of one, adds to one in a statement, or calls a method proven to do so on a member, itself or by handing it on, of any depth; reading (`queue.Length`) is none. A variable handed to a parameter counts the same way (the method changes that parameter). What can not be known counts as a change: a trait method it is handed to, a member of an unknown type. An object of an unknown type counts as passed.
- A changing method called on a value of a trait type (a variable, member, parameter, list element or result) would change nothing and is `ChangingCallNeedsConcreteType`: declare the type that implements the trait, or let the method return a new instance. A trait method counts as changing when one of the known types implementing the trait is proven to change in it, a method no type changes in is a reading one and allowed.
- A type name is its default instance (members with their defaults), a new one every time: `Bag.Count` called from another type calls Count on a new `Bag`, `Ticker.Next` gives 1 each time (keep a `mutable ticker = Ticker` to continue), constants and methods using no members need no instance. A member without a default takes the caller's variable, parameter or member of the same name, never a member of the caller's members, and stays unset without one. A test reading a member without a default directly, or calling a method bare that reads such an instance member outside a branch, has no instance and is `MemberNeedsInstance` (inside a branch it runs on a new instance with the defaults of its members, a Text or list without an instance is then the Error `MemberNeedsInstance` on the VM). A member of an instance type without a default that stays unset (`Unchained("a")` leaves its `next`) is `Error("MemberNeedsInstance")` when it is read through, passed, stored or returned, on the VM and natively (`Examples/Values/Unchained`). `logger` is the console `Logger` in every method. A different logger is passed into `from`, and you can define that logger yourself.
- A custom `from` keeps the constructor of the members when their counts differ: `ColorValue(random)` and `ColorValue(0.5, 0, 0)`.
- Values never change: `list + element` gives a new list. The runtime reuses the old memory in place since the old version is not used anymore (using it again forces a copy, that is bad code).

## How it is built (from low to high level)
| Package | Responsibility |
|---------|----------------|
| root types | `Number`, `Text`, `List`, `Dictionary`, `Error`, `File`, ... define the language and are its documentation, `Strict` is the `strict` command |
| `Expressions` | Tokenizer, syntax tree, statements, type shapes, known types and type inference over all packages |
| `Validators` | Unused and never changed variables, constant folding, limits (`strict check`) |
| `Bytecode` | Compiles a type into register based instructions, inlines constants, removes tests, links used types, the `.strictbinary` cache |
| `Runtime` | The Strict VM running those instructions (`strict test` and the VS Code extension) |
| `Compiler` | Instructions to MLIR, the runtime in `NativeRuntime*.mlir`, GPU kernels, mlir-opt, mlir-translate and clang |

A native build runs in stages, each with its own cache: the frontend (parse, chunks, inlining, struct lanes) keeps `obj/Name.strictbinary`; emission keeps `obj/Name.emitted`, the MLIR of each function keyed by its source, the hash of the codegen sources and every type layout it touches; lowering (mlir-opt, mlir-translate, clang) reuses a part's object in `obj/*.parts` while its MLIR text is unchanged, and the runtime and base-type parts every program shares are kept once in `Tools/PartCache`; a plain build links without ThinLTO, a release build with it; `obj/Name.nativecache` skips the whole build while every input, the compiler stamp and `STRICT_GPU` are the same. `STRICT_BUILD_PROFILE=1` prints the time of every stage, `STRICT_EMISSION_CHECK=1` compares the cached MLIR with a fresh emission. `STRICT_SYMBOLS=1` links a Windows program with its function names in a `.pdb` next to it (`Name.pdb`, `Name.new.pdb` when it replaced a running one) for sampling profilers, the code is the same. A loop is emitted in several variants (CPU body, GPU kernel, parallel fork, lane specializations) that all have to exist, a `Gpu.Require` loop has no CPU path and a parallel loop no serial meaning.

Details are in the README of each package. Open bugs and speed work go into `bugs.md` and `performance.md` while there are any, larger ideas are in [ideas.md](ideas.md).

Design decisions: an immutable expression tree (static analysis only), validation before execution, tests that live with the code and disappear from the bytecode, strict rules first and then hardware speed. Only code that is actually called is parsed, validated, tested and executed. Unit tests are fast enough that millions of mutations finish in seconds. Millions of lines of code and tests per second is the goal of Ben and Solver, the higher level system on top, which is not released yet.

## Examples (from Number.strict, Text.strict and List.strict)
```
	3 + 4 is 7
	2 is not 3
	5 to Text is "5"
	2.4.Floor is 2
	"Hey" + " " + "you" is "Hey you"
	"Your age is " + 18 is "Your age is 18"
	"5" to Number is 5
	"lo" is in "hello there"
	"hello".StartsWith("hel")
	(1, 2) to Text is "(1, 2)"
	(1, 2, 3) + (4, 5) is (1, 2, 3, 4, 5)
	("1", "2") to Numbers + (3, 4) is (1, 2, 3, 4)
	(1, 2, 3) - 3 is (1, 2)
	(2, 4, 6) / 2 is (1, 2, 3)
	(1, 2) * (3, 5) is (3, 10)
	(1, 2, 3).Sum is 6
	3 is in (1, 2, 3)
	(1, 2, 3).Index(9) is -1
	("Hi", "Hello", "Hi").Count("Hi") is 2
```

## Members, variables, constants
Members are defined at the top of a type file, before the first method (`MembersMustComeBeforeMethods`). A type is composed of its members and can be passed as any of them, but an operator the type does not have is not taken from a member when the type has several: arithmetic or a comparison with a Number or with the same type is refused (`OperatorNeedsOneMember`: read a member or call a method like `Rod(prices, length).Result`, a type with one member is that member; a Number member lends only Number's own methods, its iterator lends nothing, so a Character has no Length), if a member type is a trait (methods without implementation) the type implements its methods. Members are `has` (the default), `constant` (precomputed, anything built only from constants is a constant too) or `mutable` (rare, only for optimizations). A member or parameter can have a default like `has activation = Activation.Sigmoid`. A copy with some members replaced names them: `Unit(unit, health = unit.health - damage)`, a positional argument after the copied instance is `CopyChangesMustBeNamed`.

A member of type `Generic` makes a type generic, one type argument per `Generic` member: `Couple("a", 2)` with `has first Generic` and `has second Generic` is a `Couple(Text, Number)`. Methods are compiled per instance, so a call on a `Generic` member reaches the concrete type (`Examples/Couple.strict`, `Examples/Holder.strict`).

Any is the basis of every type and gives each one `from`, `to Type`, `to Text`, `to HashCode`, `is(other)` and `Members`. An options type (members with defaults) gets `Parsed(arguments)` and `Usage` generated: `MossOptions.Parsed(arguments)` reads `--json_output` for `jsonOutput`, numbers, texts, repeated `Texts`, flags and the constant names of an enum member in lower case (`CommandLine.strict`), `Usage` lists every option with its default and the `Help` constant. Some base types are tiny:
```
has number
from(text)
	Character("b") is "b"
	Character(7) is Tab
	Character("ab") is Error
	text.Characters(0)
```
A Text is a list of characters (`has characters`): `Length`, `text(index)`, `Substring`, `IndexOf` and a `for` over it count characters (code points, `Character(8364) to Text` is one character of three bytes), `Bytes` gives its UTF-8 bytes and `Text.Utf8(bytes)` the text of such bytes; a Name is a Text with constraints (`has text with Length > 1 and " " is not in value`). A type with one member is that member: `Byte(5)` prints as `5`, calling it with a value of that member wraps the value unless the type has its own `from` taking it: `Float8(0.3)` is `0.3125` (E4M3: the nearest value, ties to even, at most 448, the same on the Strict VM, the CPU and the GPU).

Variables live in a method body: `constant` for constant values, a plain assignment (`fraction = value % 1`) for anything else that does not change, `mutable` only when it has to change:
```
TrimStart Text
	mutable startIndex = 0
	for characters
		if value is " "
			startIndex = startIndex + 1
		else
			return Substring(startIndex, characters.Length - startIndex)
	""
```

A computed name is one expression evaluated again on every use, only for very simple things (`Examples/ComputedRectangle.strict`), one no later line uses is `UnusedComputedNameMustBeRemoved` (often a misspelled assignment):
```
	mutable position = 3
	next(add = 1) = position + add
	next is 4
	next(2) is 5
```

## if expressions
`if` comes in block, single-line and selector form, all of them are expressions:
```
if value > 0
	value
```
```
value > 0 then value else 0
```
The selector works like switch or match elsewhere, without an `else` a value no case matches is an Error at runtime:
```
if operation is
	"add" then value
	"subtract" then 0 - value
	"multiply" then value * value
```

## for
`for` is the only loop. It iterates anything that implements Iterator (List, Number, Range, Enum, Dictionary, ...). `value` is the current element, `index` its position and `outer` the value outside the loop. Loops whose body only calculates run in parallel on the CPU cores or on the GPU automatically.
```
	for (1, 2, 3)
		logger.Log(index + ": " + value)
```
Numbers have 64 bits, and a loop over a list of them computes with 64 bits, one element after the other, on the VM and natively. A simple numeric loop becomes a vector loop when its list is declared with 32 bit numbers: `Float32s`, `numbers Numbers with value.Bits is 32`, or for a list of instances the number members constrained that way. `strict check` names the loops that could be one, as a speed hint after its issues: `Oracle.strict:line 6: Hint: Result loops over 64 bit numbers (numbers) one by one, a vector loop needs Float32s or value.Bits is 32`. A hint is no issue: it does not change the exit code and nothing refuses the loop (the hints of a folder are kept in `obj/Strict.hints` until one of its binaries is newer). Floating-point loops reassociate and contract operations (`fastmath`) for SIMD and GPU speed, so last digits may differ between machines; add `exact` at the end of a method header (e.g. `Step Number exact`) to opt out for lockstep code.
A single iterator is always `value`, two or more are named in one `for` instead of nesting loops: `for y, x in Height, Width` runs the loop of x for every y, `outer` and `outer.index` in its body are the value and index outside the whole `for` (each iterator can use the names before it: `for type, method in types, type.methods`), `for width, height in sizes` names the parts of each element. Two counts that are numbers (`for y, x in height, width`) run as one loop over `height * width` elements when the loop collects a list and its body only calculates, so it runs in parallel like any other calculating loop (counts are cut to whole numbers, a negative count is 0); a nest that sums, or whose body calls something, stays a nest.
```
	for y, x in Range(-Radius, Radius + 1), Range(-Radius, Radius + 1)
		if bitmap.IsInside(pixel, x, y)
			bitmap.Colors(pixel + x + y * bitmap.Size.Width)
```
`for 10` counts from 0 to 9, `for Range(2, 5)` gives 2, 3 and 4, iterating an enum (a type of only constants) gives its constants. `for as long as condition` repeats while the condition holds:
```
GCD Number
	GcdCalculator(48, 18).GCD is 6
	mutable current = first
	mutable modulo = second
	for as long as modulo is not 0
		remainder = current % modulo
		current = modulo
		modulo = remainder
	current
```

## Dictionaries
A Dictionary is a list of key and value pairs, `value.Key` and `value.Value` read them in a `for`. `prices("Apple")` reads a value (a missing key is the `KeyNotFound` Error), `prices("Apple") = 4` on a `mutable` dictionary sets it:
```
mutable counts = Dictionary(Text, Number)
for words
	counts(value) = (value is in counts then counts(value) else 0) + 1
```
There are no other collections: List and Dictionary pick their internal representation at runtime from how they are used.

## for as a value
The last line of a method is its result and a `for` is an expression: the values of its body are collected into a list, which becomes a Text, a Number or a Boolean when the method returns one. Every path gives a value of the declared type: an `if` without `else` or an assignment at the end (`MethodMustHaveAResult`), another type in a `return`, a branch or a `for` (`ReturnTypeMismatch`) and another type given to a mutable (`ReassignmentTypeMismatch`) do not compile.
```
in(key Generic) Boolean
	2 is in Dictionary((1, 1), (2, 2))
	for keysAndValues
		value.Key is key
```
Filter, map and reduce like a pipe in functional languages (the even numbers up to 9 times 10, summed), in C# `Enumerable.Range(0, 10).Where(n => n % 2 == 0).Select(n => n * 10).Sum()`:
```
for Range(0, 10)
	if value % 2 is 0
		value * 10
```More in `Examples/RemoveParentheses.strict` and the other examples.

## History
The idea (Benjamin Nitschke, Delta Engine) goes back to the 1990s and my favorite book "Gödel, Escher, Bach" by Douglas R. Hofstadter. This repository started 2020-06-16 based on the [old Strict sdk](https://github.com/strict-lang/sdk), since mid 2025 it works towards the original goal: a base layer language computers can actually understand and build on, the way DNA and proteins are the building blocks of life. On top the [Ben](https://strict-lang.org/docs/EverythingNeededForKata#ben) AI system is build, which can solve problems generally without LLMs.
