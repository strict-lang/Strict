# Ideas
Large, difficult or far fetched things, kept until someone wants them, no to do list. Bugs go into `bugs.md`, speed work for soon into `performance.md`. An idea says in two or three sentences what it brings and its first step.

## Language and builds
- Report a member that nothing ever sets: it reads 0 in a built program and is `Error("MemberNeedsInstance")` on the VM. First step: collect which members the `from` calls of the whole program give.
- Content paths in a sibling repository's code resolve against that repository, for the first program of Ben that needs content of a DeltaEngine game (`Fonts/Font.strict` reads Content/Verdana12 from the working folder).
- Loops whose body only reads files run in parallel, for example `Ben/Asking/Lookup.strict` Topics. With network calls the waits overlap and the gain is seconds. First step: accept File.Exists, File.Read and Json.Read as calculating.
- Key stored test results by the frontend stamp, so about 20 % of new compilers test nothing again. Needs the owner's OK: the VM that runs the tests is itself output of the code generator.
- Other repositories stay warm after an install that changed only the VM (most of 90 s for Ben). First step: move what shapes the stored data (`Execute.Store`, `AnswerCache`, `NativeChunks`) into Bytecode, then key on its file closure. Tests are skipped wrongly if the passed mark uses this key.
- Two packages with a type of the same name in one project, refused today with TypeNamesMustBeUnique. First step: `TypeInference` and `KnownTypes` keyed by package.
- Forget the project used longest ago when `known` of the resident server grows over many games.
- `strict build <file> windows` into a named folder, so a release does not replace the file a live server runs (BenServer).
- Named iterators over counts (`for row, column in rows, width`) as one flat loop, then NeuralNetworks, Math/Matrix and the image decoders can name theirs without losing their kernels.
- Mutants for methods that use files, clock or sockets when their tests only write to their own obj folder. New kinds that found real gaps in BenServer: swap a sibling member of the same type, shift a clock argument, drop an unused statement, force a condition, replace a text that names a folder or kind.
- Judge the expensive tests with `Runtime/Cost/TestValue.strict`. First step for native tests: a list of the runtime functions each one reaches.
- `<`, Minimum and Maximum of rows with a text and a list, `("b", (2, 1))`, in a build, which refuses them today: two kinds of references can not be told apart when the program runs. First step: compare the two values of a pair by their own types instead of calling List.<.
- The same strict on Linux from a new folder and from an update: only two FILE names in the symbol table differ, the parts of the seed are renamed by LinkStamp.AdoptParts. First step: give clang the name of the part, not of the program.

## Runtime and libraries
- `strict run` takes a member added to a type while the program holds values of it: today it says that a new start is needed. First step: in `StepCode.c` rebuild the held values of the type at the point where changed methods are taken, the new member with its default, and only when it has one.
- Faster VM loops: a step costs about 340 ns, nearly all of it dispatch. First step: a profile per instruction kind, then dispatch load, operator, loop end and jump first and fuse the most common pairs. DeltaEngine's sound tests would no longer be slow.
- One global per distinct text literal, so `kind is "Number"` compares pointers (memcmp is 2.6 % of a VM step). First step: name them by content hash like the `@dp` defaults.
- A child process ends with its parent on macOS too. First step: a kqueue NOTE_EXIT watcher on the parent, checked by `Runtime/CheckTests.strict` on a Mac.
- Web frame time: with safe places and without code for the card the sweep of dead pages (`strict_gc_sweep_page`, about 0.6 of 5.9 ms) is the largest single function in a usual frame of level 10 of Torins Defense (benchmarks.md, 2027-01-01). First step: which lists of a frame can keep their storage.
- Precise roots on the web: Asyncify keeps dead locals, so old values can stay in memory. Mirroring live locals onto the shadow stack without Asyncify grew Torins Defense from 7.63 to 9.18 MB (+20 %, gz 2.23 to 2.43 MB) and Rocket Commander from 4.64 to 5.34 MB (+15 %, gz 1.35 to 1.41 MB) without faster frames (3.5 to 3.7 against 4.1 ms). ASYNCIFY_IGNORE_INDIRECT saved 3.0 to 5.1 % with no gain in frames and gives 0 without an error on a missed indirect wait. Since collections wait for safe places only bodies of shared loops can wait behind a pointer, a safe place behind such a call would replace the list of names: 4 % less `.wasm`, no faster frames (2027-01-01).
- A short piece cut out of a long text keeps the whole text in memory (`strict_text_part`). First step: when a full collection finds only small pieces of a large text, copy them and free it.
- Method names in stack traces on macOS (same calls, untested) and on the web (no frames yet).
- Profile lines and stage times drawn live in the app, only with `STRICT_BUILD_PROFILE` or a new `STRICT_RUNTIME_PROFILE`.
- An .ogg (Vorbis) encoder beside `ImageCodec`, DeltaEngine's synthesizer calls ffmpeg today.
- SHA-256 and base64 of a text (BenServer, Content-Security-Policy). Today only Hmac and the digest of a file exist.
- `Socket.Send` that gives up after a time, so one client cannot hold a single threaded server (BenServer).
- Start a program beside the loop, like `Http.Start` and `Http.Receive`: `Process.Launch` waits until Windows has opened the program, 22 s once while it searched the map of the drive, and a server with one loop answers nobody meanwhile (strict-blocking-repro of LukeRobotArm holds a file on purpose, `Launch` 5 s and `File.ReadText` 3 s). Yes for programs: a start that returns a number at once and a question whether it runs, ended or failed, the first step is the thread of Http.c for `Process.Launch`. No for files: every read would need a second form, a server keeps its files in memory or lets such a started program read them.
- `Http` answers a test address with status and body from the address itself, so code after a request is tested without a network (DeltaEngine).
- Rebalancing uses `Http.Send` and `Hmac.Sha256` instead of its own (with the user, it trades live). Client certificates and TLS sockets when a program needs them.
- CPU load, affinity and priority of a process, benchmark waits need PowerShell today (DeltaEngine).
- A memory limit for each process of `RunToolBatch` (Ben). First step: `ToolOptions.most` with `JOB_OBJECT_LIMIT_PROCESS_MEMORY` on Windows and `RLIMIT_AS` on Linux.
- FormulaBatch: loops that grow a list (settle with Ben what a failed body adds) and a GPU kernel, which needs an evaluator without recursion.
- Packed `List(Byte)` (`strict_format 9`) and `List(Float32)` (`strict_format 32`) instead of erasing `Bytes` to `List(Number)` (`f64[]`): hand-kernel 10-pair benchmarks cut `Crc.Value` (`4 MiB`) by `3.95x` (`0.560 s` to `0.142 s` via `@strict_crc32` slice-by-8) and `Inflate` (`256 KiB`) by `28.8x` (`0.232 s` to `0.0081 s`, `1.36x` from 8-to-1 compaction plus `21.2x` from unboxing bit/match loops), while L1 byte-to-`Number` math slows `3.7 %` (`1.38x` if vectorized); full list of affected methods and safe steps is in `obj/patches/packed_lists_table.md`. First step: add growable `format 9` buffers, format-aware `write`/`clone`/`find`/`count`, and explicit `Byte` bounds checks before packing, keeping `List(Byte)` out of `Layout.Plural` until native/VM/network callers (`Socket.c`, `StepCode.c`) handle `strict_data`.

## Edited builds without the module as one text
Five steps of an edit still read the whole module as one text, about 0.45 of 1.65 s in Arena Wars.
- Carry the module as parts from emission to clang and stamp only the part that owns the changed function, a new design across `EmitModule`, `NativeBuild`, `LinkStamp` and `MlirParts`.
- A new function, call or signature takes the full way of today. First step: compare each kind of edit with a `STRICT_FRESH` build function by function.
- Avoid re-verifying unaffected intermediate callers in `ReleaseFolder.Verify` (`Menu`, `Store` taking `1.21 s` in ArenaWars on `MenuView` edits) when added or edited methods are not called by them, and avoid testing the edited file twice between `ReleaseFolder.Verify` and `ParallelTests`. First step: verify why `VerdictLog.IsKept` invalidated callers on an unused method edit and skip `ParallelTests` re-runs for files `ReleaseFolder.Verify` just passed in the same build.
- Skip rescanning `1647` functions in `EmitModule` (`reachability` `0.07 s`, `safety` `0.09 s`, `function bodies` key check `0.24 s`, and `GPU preparation` `0.12 s` in ArenaWars) when `1647/1647` bodies hit cache. First step: key `Emission` reachability and safety passes on changed function symbols inside `NotesParts` so unchanged functions reuse prior pass results directly.

## Strict on small chips
Wishes from the Luke robot arm, the most useful first. Its planner already runs unchanged on riscv32 in QEMU (ESP32-P4, not on a board yet) through the bitcode of the web build and a script.
- `strict build ArmPlan.strict library Solve Plan` writes a static archive with only what these methods need, without main and console.
- Target riscv32 (ilp32f, no operating system) as an archive, the firmware links it.
- Memory from the caller, free between the rounds of a loop: 64 points of a trajectory need 194 KB today, one Solve 640 bytes.
- Stable exported names and a C header for lists, types and errors, today `ArmPlan_Plan_5` changes with the signature.
- No traces and test times in a release library, they pull in clock, console and text.
- No 64 bit atomics and thread memory when there is one task.
- Single precision as a choice, 84 % of the instructions of a Solve are doubles in software.

## Waiting for the GPU
- `Math/Size` as one GPU loop. The better way: a constructor made only of numbers (`Vector2(x, y)`) writes its members into the lanes of the result, so `for size` becomes one kernel over all pixels. First step: `MlirGpuCheck.IsDevice` accepts such a `from`. On the CPU the flat form took 20 instead of 470 ms.
- Run `Compiler/Checks/CheckGpuMemory.strict` and `CheckGpuResidency.strict` once, and `strict test NeuralNetworks nightly` with the GPU on.
- A program whose `ptx/sm_80` folder is missing stops with the missing line: start exe, `.ptx` and `.runtime.ptx` alone in an empty folder.
- A stand-in `nvcuda.dll` under obj proves a clean exit when the GPU is lost.
- 32 bit members of types in memory, and f32 kernels for rows on WebGPU as CUDA has them.
- Qwen3.5-9B: fuse about 760 small kernels a token (1 of 6.9 ms), tree drafts.
- Ternary Bonsai 27B: 5 to 8 tokens in one kernel for `LookupDecoding`, fewer small kernels (3.2 of 11 ms a token), fewer new CUDA graphs with 10 GB (22 to 24 instead of 12 to 14 ms), CPU loops that unpack 3 bit rows.
- Qwen3.8-Flash-Next: draft acceptance on longer answers (12 of 24, llama.cpp reports 89 %), cheaper 3 token `Steps`, the QSA indexer past 2051 tokens.
- Match the remaining nine neural kernels in `TensorEmission` by loop and operator shape instead of method name, so external neural packages get the same GPU and SIMD kernels as `NeuralNetworks`. First step: extract structural matchers beside `MatrixExpr` for `Softmax`, `RmsNorm` and `RopeRotated` with leading refusal tests for mismatched bounds or side effects.
- Match `TokenRows`, `GatedRows` and `BiasedDot` by their expression DAG rather than fixed register order, so reordered operands, hoisted constants or inlined helpers still fuse into one device launch. First step: normalize associative sum and product trees over row loads into a canonical term list before `KernelShape` checks them.
- Later: Qwen3-Coder-Next 80B-A3B, Qwen3-Coder-30B with all experts, image blur on the GPU, Apple Silicon, AMD GPUs.
- `Http.Start` on the web shall not stop the page: Networking/native/Http.c sends a synchronous request there and the limit in seconds is ignored, with a silent server the page stands still. Take `fetch` with an AbortController, `Poll` answers "0" and an empty line until it ended, for GET and POST. DeltaEngine has the GET part in Frameworks/native/PhoneRequest.c (`web_request_asked`).
- The cleaning of old build files (`strict sweep`) takes a program for a stage of Strict when it is built from a Compiler/Strict.strict with `STRICT_STAGE` set, also in a project of somebody else. Decide it by what was built, for example by the base types of the root, and not by the folder name.
- Run the second half of `Compiler/Checks/CheckGpuMemory.strict` (Spill: 24 lists of 128 million numbers, more than the 24 GB of the card) once when the card is on normal clocks and at least 65 GB of RAM are free. It fills the card completely on purpose, the first half passed on 2026-12-31.
- The firmware experiment `Luke/Firmware` of LukeRobotArm no longer compiles from the output of strict (fd426e8c): `strict_versions` is read through `llvm.threadlocal.address`, and `__atomic_compare_exchange_8` is missing on that chip.
