# Build speed analysis

Where `strict build` spends its time, what is cached, and what is left to make an incremental build fast. First measured 2026-11-24 (sections below keep those numbers as the baseline), refreshed 2026-12-01 with `STRICT_BUILD_PROFILE=1`, `STRICT_GPU=0`, served and warm unless stated. Other sessions keep the machine busy, so single-digit percentages are noise.

## The short version

| Case | 2026-11-24 | 2026-12-01 | What is left |
| --- | --- | --- | --- |
| Warm VM (`run -c`, `test <file> unit`, `check <file>`) | 60–220 ms | same | nothing |
| Cached unit run of a file with linked homes (ValidateCheck) | re-ran | 233–395 ms | per-home summaries kept in the server (0ae49b6b), cross-project homes fixed (c671ef28) |
| Small program, one-line edit, build and run | 1.45–1.58 s (build only) | FizzBuzz 0.69–0.80 s, Interpreting 0.98–1.2 s | link 115–124 ms (lld-link direct, b359e890), one 12–20 KB part lowered in process 0.13 s |
| Small program, cold (Sum) | 2.7 s | 1.65 s, 0.72 s with the shared part cache | runtime parts (option 4) |
| Self-build function bodies | 48.4 s cold | fresh 9.6 s, a rebuild with 42 new functions 3.2–4.8 s; 5,280 of 5,322 functions reused | callers keyed by the whole caller (option 8) |
| Medium folder cold (`test Math native`) | 31–37 s, emission 22–27 s | 5.2 s, bodies 2.1 s | re-measure, mostly GC parking (option 5) |
| Medium folder, all cached | 4.6–7.1 s | 2.2 s second served compile | reachability walk when calls change (1.5 s) |
| Big module, every part unchanged (85 MB) | lowering 13.1 s cold | host lowering 0.99 s | keep the module as lines through lowering (about 0.4 s) |

Done since the first version: options 1 (content hash of the codegen sources instead of the executable stamp), 2 (the server keeps the parsed table, closure, safety flags and GPU table), 6 (`.res` reuse), 7 (no ThinLTO for dev builds), 9 steps 1–4 (in-process lowering of small parts, lld-link direct), per-method parts (32c6d9f8, 4af8c832), an appended emission cache (5c9ffb05), publishing only new parts (2d62229e), intermediates found by one folder listing (2ddf8d2f), and the loop emission fixes of option 5. Option 3 is moot: the text compare only runs after every stamp matched and is a length check first.

Left, in this order: option 8 (key a callee by what its callers change about it), the rest of option 5 (cold numeric builds), option 4 (a shared prebuilt cache for runtime parts beyond today's `Tools/PartCache`).

## Stages and what is cached

`NativeBuild.Compile` → `Rebuilt` → `IsUnchanged` → `Link`. Per stage, today:

| Stage | Cache | Cost when nothing changed | Cost when one body changes |
| --- | --- | --- | --- |
| Frontend (discovery, parse, chunks, inlining, struct lanes) | `obj/Name.strictbinary`, type inference `InferenceCache` in the server | skipped | skipped for a `build` (stamp hit); redone for a folder test |
| Emission (MLIR text per function) | `obj/Name.emitted`, keyed per function by source text + compiler stamp + every type layout it touches | re-read and re-parsed every request (96 MB `Strict.emitted`, 429 MB `Tests.test.emitted`) | one function re-emitted (8 ms), rest reused |
| Reachability / safety / GPU kernel selection / globals | none, redone every request | 1.3 + 0.6 + 0.5 + 0.2 s on Math; 1.3 + 2.1 s on the big program | redone |
| Lowering (`mlir-opt`, `mlir-translate` per part) | `obj/*.parts/*.o` reused when the part's `.owned` text is byte-identical | 0 s, whole stage skipped | one part re-lowered (0.24 s) |
| Host runtime assembly, `llvm-rc` | `.res` rebuilt each link | 0.05–0.06 s | 0.05–0.06 s |
| `clang` per part | part `.o` reuse as above | 0 s | 1 job, 0.045 s |
| Link (ThinLTO over all parts, LTO cache 64 MB) | ThinLTO cache | 0.16–0.37 s warm | 0.90 s Sum, 0.37 s big-warm |
| Whole pipeline | `.nativecache` inputs snapshot | 0.1–0.2 s | n/a |

Emission cache behaviour is correct: same source re-runs reuse (1/1 reused, 0.10–0.13 s, no link), a body change re-emits fresh and relinks (~1.16 s). Earlier "fresh build" anomalies in this session were another agent rebuilding `strict.exe`; `CodegenStamp.Current` returns `executable|mtime`, so every key in `obj/` became stale at once. A `strict.exe` rebuild therefore costs every package a full re-emit.

## Concrete options

Ordered by gain per effort. Each is independent.

### 1. Stop keying emission on the compiler executable's mtime (small, high gain; done)

Done: `CodegenStamp.Built` hashes the codegen sources, the runtime MLIR and the native C files.

`Compiler/MlirBase/CodegenStamp.strict` puts `executable|mtime` into every emission key, so rebuilding `strict` invalidates 4832 cached functions for `Strict.strict` and everything else. What actually changes codegen is the MLIR text and the runtime header (`Compiler/NativeRuntime*.mlir`), both of which can be hashed directly.

- Change: key on a content hash of the codegen sources and the runtime MLIR, not on the executable stamp.
- Gain: after a compiler rebuild, `build Strict.strict` goes from a full re-emit (minutes) to the cached path (the observed 32 s rebuild window suggests ~30 s instead of several minutes); every other package keeps its cache too. This is the difference between "rebuild the compiler and wait" and "rebuild and keep working".
- Effort: small, one file plus a hash source. Validate with `STRICT_EMISSION_CHECK=1` (re-emit and compare text) on one package before trusting it.
- Risk: a codegen change that does not touch the hashed inputs silently keeps stale MLIR. Mitigate by hashing the whole `Compiler/` + `Runtime/*.mlir` set that feeds emission, and by keeping the check mode runnable in CI.

### 2. Keep the parsed emission cache and the analysis results in the server (medium, high gain; done)

Done: the resident server keeps the parsed table, the closure, the safety flags and the GPU table (see the Math table at the end).

Today each request re-reads and re-parses `obj/Name.emitted` (429 MB for the big test binary), then redoes reachability, safety and GPU kernel selection even when every body was reused. That is the whole 4.6–7.1 s of an all-cached Math run, and 2.1 s of the big one, spent to learn that nothing changed.

- Change: keep the parsed function table and the reachability/safety/GPU selection keyed by the emission file's mtime+size in the resident server (`Runtime/Resident.strict` already holds type inference this way).
- Gain: all-cached folder build from 4.6–7.1 s to under 1 s; the big program's 3.4 s of analysis to near zero. Repeated `check` and folder `test` runs benefit as well.
- Effort: medium. The parse is already centralised, so this is a cache in front of it plus invalidation on file stamp.
- Risk: memory (a 429 MB file's parsed form is not small) and staleness. Bound it by keeping only the most recent package's table, and drop it on stamp change.

### 3. Compare keys instead of the MLIR text in `IsUnchanged` (small, medium gain; moot)

The text compare runs only when every input stamp matched and compares lengths first; host parts are already skipped by their `.owned` keys.

`NativeBuild.IsUnchanged` decides whether to skip lowering/link by comparing the freshly written `.mlir` against the previous one. For the big program that is 27–38 MB of text per build, and it runs even when every part was reused from cache.

- Change: skip the text compare when every part already matched its `.owned` key, and compare part keys rather than concatenated MLIR otherwise.
- Gain: removes a 27–38 MB read/compare from the big incremental path; small on Sum, noticeable on `Strict.strict` and the test binaries.
- Effort: small, localised to the skip decision.

### 4. Shared prebuilt part cache for runtime and base-type parts (medium, high gain on cold builds; partly done)

Partly done: `Compiler/PartCache.strict` keeps compiled parts in `Tools/PartCache`, keyed by the codegen stamp and the part text, and cleared when the stamp changes. A second program reuses the runtime parts (Sum cold 1.65 -> 0.72 s). Left: every compiler change clears it, so the first build after a self-build pays for every runtime part again.

Tried 2026-12-01: keying the shared cache on the lowering tools (clang, mlir-opt, mlir-translate paths and times, like `PtxCache.Fingerprint`) instead of the codegen stamp, with a 400-object bound. The key already holds the flags and the whole part text, yet `strict build strict` stopped reaching a fixpoint: stage 1 and 3 emit an error check after the Character to Text conversion in `Scripted.Pack`, stage 2 does not, while HEAD reaches it at stage 2. Not committed (patch kept in `obj/partcache.patch`); the part key misses something the stages share.

Looked into 2026-12-01: not the part key. The same executable emits `Scripted.Pack` with 11 or 9 failure checks depending on the linked homes it reads, while `Scripted.strictbinary`'s bytecode stays byte-identical. `obj/Character.strictbinary` was rewritten as a 2,235, 2,460 or 22,499 byte file (partial homes with only the methods one linking file asked for, or the full file) by whichever run wrote it last, and the failure analysis (`MlirFailures.IsFailing`, `MlirTextConversions`) sees the type's methods through that home. A different source hash makes every stage recompile and rewrite homes, which is why a source change to the compiler sometimes needs a third stage or never converges. Linking only collects `Invoke` targets (`MethodEntry.Invoked`), so a method that an inlined body or a text conversion needs is not asked for. Fixed in 4349c5a5: a `to Text` emitted through a native text helper is judged by that helper, not by the body a home may or may not hold. Done in 94b87a02: with that, the tool-stamped part cache settles at stage 2. A program built again from scratch after a compiler change takes 0.75 s instead of 2.8 s (Sum copy, `STRICT_SERVER=0`, 0 instead of 17 clang jobs); a different program shares the runtime parts (12 of 17 jobs).

Every program links the same runtime and base-type parts. A fresh build lowers and compiles them again. `Tools/PtxCache.strict` already does exactly this pattern for GPU kernels, so the shape exists in the codebase.

- Change: a shared on-disk part cache keyed by part text hash, outside `obj/`, for parts that come from the runtime and base types.
- Gain: most of the 1.29 s lowering + 0.34 s clang of a cold Sum build, and a large share of the 13.1 s lowering + 2.5 s clang of the big one, for every program after the first.
- Effort: medium. Needs a bounded, versioned store and eviction, and the same key discipline as the emission cache.
- Risk: a stale shared cache is a wrong binary. Version the store by the same codegen hash as option 1 and delete on mismatch.

### 5. Fix the loop emission blowup (medium, highest ceiling)

Each raw loop is emitted as several variants, and each variant regenerates the whole loop text: `MlirLoops.Begin` alone calls `MlirGpu.Launched`, `MlirKernel.Versioned`, `MlirParallel.Forked` and `MlirWholeLoop.Versioned`, and per copy `MlirDefaults.ParameterName` rebuilds the parameter list and does a linear `ParameterTexts.Index`. That is 0.36 s per loop-heavy function against 0.005 s for straight-line code, 22–27 s of emission for 275 Math functions and 8.3 s of bodies for the big program.

The variants are not optimizations with an off switch, they are different programs that all have to exist:

| Variant | Droppable? |
| --- | --- |
| CPU loop body | no, that is the program |
| GPU kernel version | no, `Gpu.Require` loops have no CPU path and error out |
| parallel fork / chunked version | no, a `parallel` loop has no serial meaning |
| fast-loop and lane specializations | only with a guard plus fallback, i.e. new code |

So the fix is to generate the text once and compose the variants from those strings, not to drop variants and not to add a second, faster-to-build emission mode. A debug emitter would double the check, mutation and test surface (against "exactly one way to solve each problem") and would make the dev binary behave differently from the released one.

- Change: name parameters once per function instead of per variant, and emit the loop body once as a template the variants reuse.
- Gain: Math emission plausibly from ~25 s to single-digit seconds; the same ratio on every numeric package. This is the only option that makes a *cold* build of numeric code fast.
- Effort: medium, but it touches the hottest and most intricate emitter, so it needs the emission check mode on a real package (Math) before and after.
- Risk: emitted text drift. Compare `STRICT_EMISSION_CHECK=1` output and Math's tests before accepting.
- Done 2026-11-28 (nsys on a symbolized compiler, then A/B against the previous exe, emitted MLIR of Math, Examples and NeuralNetworks byte-identical): `MlirFlats.IsSupported` ran the forward `IsConsumed` scan for every register load of every method of the type on each kind query (cc6b4f74, Matrix bodies 12.9-18.3 -> 1.9 s); kind inference followed every reassignment of a variable back through its stores, `MlirKindTable` now learns each store's kind once per emitted function (bf5f0443, Mandelbrot bodies 5.5-7.4 -> 0.13 s); source discovery in Strict widened to every sibling repository (6bfb0284, Math 4.0 -> 0.04 s). Cold `strict test Math native`: 26 s with bodies 14.9 s -> 5.2 s with bodies 2.1 s. Left in Math: the remaining samples are mostly threads parked in `strict_gc_park` during collections.
- Measured 2026-12-01: cold `strict test Math native` 6.0 s, function bodies 1.7 s for 269 functions; cold NeuralNetworks bodies 5.8 s for 2102 functions, GPU kernel emission 5.5 s, GPU preparation 13.7 s (the PTX cache is content keyed and survives compiler changes). No loop blowup left. Adding a method to any type re-emitted every function because the shared key summed every type's method headers and the whole safe-call table; 2a11806d folds both into the call-graph hashes (NeuralNetworks: 2101 of 2103 reused, emission 19 -> 3.9 s, test build 40 -> 17 s, `STRICT_EMISSION_CHECK=1` clean).
- Done 2026-11-28 (e3e714f9): the self-build's "New executable checks" (20-50 s with the machine busy) waited on `check Expressions` under the new exe, whose folder test verified its 48 files one after another (15-17 s). `TestChunks` now estimates a folder test's work by source lines and cuts the pending files into balanced chunks, each at least `ChildLines` (600 lines, about the 2 s a child needs to start and load its sources), at most a quarter of the threads as children; each child tests its chunk (`test <folder> ... files:<list>`), `Process.RunTools` gives every child its share of the threads (one child per file with full pools was 15 s, oversubscribed). Cold `check Expressions` 16.4-17.0 -> 10.8-11.2 s (7 children), the gate 19.6-50 -> 10-11 s, `strict check .` right after a rebuild 151 -> 101 s, a whole self-build 69-94 -> 46-53 s. What is left of the gate is the folder validation (5.6 s cold): inference and the input/output analyses over the folder's whole dependency closure, which does not split by file.

### 6. Small wins

- Done (790d9a8c): the `.res` resource object is reused while it is newer than the icon, `llvm-rc` runs only when the icon changes.
- Gate VM tests per chunk rather than per file in folder tests.
- Cache hygiene: `Networking/native/Socket.<random>.o` ×25, `NeuralNetworks/native/**/*.old*.o` and `quants.*.o` accumulate; they cost disk and confuse "what is current".
- Warm VM is already at the target (60–220 ms). Keep `run -c`, `test <file> unit`, `check <file>` and the VS Code path on the server; do not move work into the build path.

### 7. A dev build that skips ThinLTO (small, high gain on small edits; done 2026-11-26)

Done: plain Windows builds compile each part to a native -O3 object and link without ThinLTO, release builds (`windows`, `linux`, `web`) and `strict` keep it. Measured: a one-line edit of Sum 0.74 -> 0.65 s (link 0.28 -> 0.16 s); a program linking the whole compiler (a copy of Seed) 26.7 -> 20.2 s after a one-line edit (link 6.6 -> 0.22 s) and 55 -> 40 s cold (link 8.2 -> 1.0 s, part compiles 1.6 -> 3.4 s).

The 0.90 s one-line-change link is ThinLTO, not a linker limit. Parts are compiled to bitcode (`clang -c -flto=thin -x ir`) and all optimization happens at link (`--lto-O3` on Linux, `-Wl,/opt:lldltojobs=all` on Windows), so one changed function invalidates its ThinLTO work and the parts that import it are re-optimized; a build where nothing changed links in 0.16 s. A dev link that compiles parts to objects and skips ThinLTO is about 0.045 s per part plus ~0.05 s of lld: Sum's one-line edit goes from 1.45 s to ~0.6 s, the big program's 15.6 s link to ~1 s.

- Change: one flag in `Toolchain` / `LinuxBuild` (`strict build --fast`, `STRICT_FAST_BUILD=1`), not a new emitter and not a second pipeline.
- Gain: the largest single number on a small edit, and it stacks with options 1–3 (which remove the rest of the 0.6 s).
- Effort: small, one flag through the existing toolchain objects. Semantics unchanged: `-O0`/no-LTO preserves behavior, only speed and size differ.
- Do not make it the default for folder builds: every dev run of a DeltaEngine game or a NeuralNetworks model would be 2–10x slower and people would turn it off. Default stays optimized, release builds keep ThinLTO, and benchmarks keep using `Release/<Platform>`.
- Risk: someone benchmarks a `--fast` build. Keep the flag out of `Release/` and say so in the build line it prints.

### 8. Key a function by what its callers change about it (incremental builds, item 70; done)

Done in 04782388 (2026-11-27): only a whole-body function keeps the callers' hash, because the only thing emission reads from callers is `MlirArguments.Constant`, the constant argument a whole body folds into a parameter. Measured 2026-12-01: a test edit of `Rectangle.Intersects`, which calls the whole `Left`, `Right`, `Top` and `Bottom`, re-emits 1 of 269 Math functions (bodies 0.13 s), and `STRICT_EMISSION_CHECK=1` finds no mismatch. Keying a whole body by the constants themselves would save a few milliseconds per edit, below the 3 % rule.

Measured 2026-11-26 on `strict test RealTimeStrategy native` (DeltaEngine copy) after a one-line test edit: the emission cache reuses 2321 of 2427 functions, the other 106 are emitted again (about 0.1 s each, 28 s for the whole test build). Diffing the keys in `obj/Tests.test.emitted` before and after: not line shifts (instruction hashes ignore `line`, and since c32c9963 trace lines are relative to a per-function `@l<Symbol>` base global, so a moved method reuses its body), but field 13 of `EmissionCache.Keys`, `CallGraph.Calling`, the sum of the instruction hashes of every caller. The edited `$Tests` calls `Unit.Jeep`, `Unit.WithDamage`, ... so each of those gets a new key, and `Closure` (callee hashes) carries the change further.

- Lead: replace the whole-caller hash with a hash of only what a caller changes about the callee: the call sites themselves (argument registers kinds, constant arguments, named arguments) and whatever else emission reads from callers.
- Soundness question to settle first: what does emitting a function read from its callers? Candidates are parameter kinds inferred from call sites (`MlirKinds`), `safeCalls` and the whole-number guards, inlining decisions and `recursive`. Each of those must be part of the new caller key, or a reused body is wrong. `STRICT_EMISSION_CHECK=1` compares every reused body with a fresh emission and logs `EmissionCacheMismatch`, the test for any narrower key.
- Gain: a test edit would re-emit the edited method, its callers and the test runner only, instead of everything the edited tests call.

### 9. Lower changed parts in process through the MLIR and LLVM C APIs (planned 2026-11-29, steps 1 and 2 done 2026-11-30)

Measured on a one-line edit of a Sum copy (served, warm): 0.58-0.67 s inside the build, of which about 0.40 s is the startup of external tools for one changed 2 KB part. mlir-opt takes 77 ms, mlir-translate 54 ms and clang 57 ms. The link takes 150 ms: the clang driver starts lld-link. The part cache already lowers only changed parts, so the work itself is a few milliseconds. The program then starts in about 15 ms.

- **Replaces:** for host parts, mlir-opt (the pass list in `MlirSplit.Passes`), mlir-translate (`--mlir-to-llvmir`) and clang compiling the part to an `-O3` object. The C APIs cover every step:
  - parsing: `mlirModuleCreateParse`
  - the six passes: `mlirCreateTransformsSymbolDCEPass`, `mlirCreateConversionSCFToControlFlowPass`, `...ArithToLLVMConversionPass`, `...ConvertFuncToLLVMPass`, `...ConvertControlFlowToLLVMPass` and `...ReconcileUnrealizedCastsPass` on an `MlirPassManager`
  - translation: `mlirTranslateModuleToLLVMIR` to an `LLVMModuleRef`
  - optimizing: `LLVMRunPasses(module, "default<O3>", machine, options)`
  - writing the object: `LLVMTargetMachineEmitToFile`, with the same `-march` CPU as `Toolchain.Bitcode`

  lld has no C API. Linking stays external at first; calling `lld-link` directly instead of through the clang driver is a separate small step. The driver's MSVC and SDK library paths have to be resolved once and cached for that. GPU parts (NVPTX through mlir-translate and ptxas) stay as they are.
- **Libraries:**
  - Windows: msys64 ucrt64 ships the MLIR C API headers (`include/mlir-c`), 57 `libMLIRCAPI*.a` and 438 MB of static MLIR archives; its `libMLIR-C.dll` exports nothing usable (step 1 result below), so the C API has to be linked from the archives. Its LLVM is `libLLVM-23.dll`, 153 MB, version 23.1.3, the same version as `C:/Program Files/LLVM` clang.
  - Dynamic linking: load the DLLs at runtime through a C shim, so strict.exe keeps working where they are missing.
  - Static linking: would make strict.exe self-contained, but adds an estimated 60-100 MB and minutes to every self-build link. So dynamic first.
  - Linux and macOS use the same C API from the LLVM release in `Tools/LLVM-22.1.0-Linux-X64` (version pinned with the tools).
  - Licensing: LLVM and MLIR are Apache 2.0 with the LLVM exception. Linking them is allowed. Shipping strict.exe with the DLLs (or linked statically) needs the Apache license text and LLVM's NOTICE next to it. The programs strict builds need nothing, which is what the exception is for.
- **Shape:**
  - Built (step 2): one C++ file, `Compiler/NativeLower.cpp`, linked statically against msys2's MLIR and LLVM archives into `Tools/StrictLower.<hash of the source>.dll` by `Lowering.Build` (g++ with lld, 15 s to compile and 2 s to link, 62 MB, no msys2 DLL needed at run time). It exports `strict_lower_part(base, index, cpu) -> error text` with the `strict.h` convention, so `Lowering.Lower` calls it through the `Library` base type: no native code in strict.exe, nothing new in the bootstrap. A C file compiled into strict.exe was dropped: the bootstrap would have to compile it too, and `Library` already loads a DLL.
  - `MlirParts.Lower` asks `Lowering.IsUsed` with the bytes of the changed parts and falls back to `MlirParts.Translate` (the tools).
- **Fallback:**
  - The external tool path stays, unchanged and tested.
  - It is used when the library is missing, when its version differs from the tools, for GPU parts, and when `STRICT_LOWER=tools` is set.
  - A failure of the in-process path reports its error the way the tools do; it never silently retries with the tools. A crash inside MLIR would take the server down, which is the main reason to keep the switch.
- **Expected time:**
  - The three tool startups (about 0.19 s) become about 10-20 ms for a small part in the warm server, plus one-time context setup of an estimated 30-80 ms when a process starts. Loading a 153 MB DLL is the main unknown and the first thing to measure.
  - A one-line edit would go from about 0.63 s to about 0.45 s inside the build. With lld-link called directly, about 0.35 s.
  - Cold folder builds gain the same per part. About 50 parts are lowered in parallel today, each paying three process startups.
- **Risks:**
  - DLL load time and memory in every strict.exe process, not just the server. Only load it when a build lowers something.
  - Output differences: the C API must produce the same object as the tools (same passes, same options, same `-O3` pipeline as clang `-x ir`). The parity check is to build `Examples/Sum`, Math's native tests and the self-build both ways and compare test results and fixpoint MLIR, plus object bytes where the build is reproducible (`-Brepro`).
  - Thread safety: one MLIR context per worker thread for parallel parts.
  - Version drift between the C API library and the external tools.
  - Error messages must keep naming the failing part and pass.
- **Steps:**
  1. A standalone C probe, outside the build, that lowers one saved part through the C APIs. Measure the DLL load, the context setup and the per-part time, and compare its object with the tool chain's. Stop here if the load time eats the gain.
  2. `Compiler/native/Lower.c` with the two functions, loaded at runtime, and the switch in `MlirParts.Lower` plus the clang part compile. Test-first on one part, with parity against the tool path.
  3. Measure the one-line edit, a cold Math build and the self-build; keep only with a clear gain and identical test results and fixpoint.
  4. Call `lld-link` directly for dev links, with the driver's library paths cached.
  5. Linux through WSL, then macOS.
- **Step 1 result (2026-11-30, probe `obj/Lower/probe.c` with `obj/Lower/measure.ps1`, medians of 9, other sessions kept the CPU at about 40 %):** three real parts of `Examples/Sum` (laid out with `MlirParts.Piece`): part 46 is `Run` (8 KB of MLIR, 6 KB of LLVM IR), part 22 is `List(Number).Sum` (21 KB, 16 KB), part 2 is a runtime part (298 KB, 206 KB).

  | Part | mlir-opt | mlir-translate | clang | LLVM half in process, warm |
  | --- | --- | --- | --- | --- |
  | 46 | 73 ms | 61 ms | 57 ms | 6.9 ms |
  | 22 | 74 ms | 57 ms | 88 ms | 78 ms |
  | 2 | 220 ms | 150 ms | 585 ms | 702 ms |

  - The load does not eat the gain. `LoadLibrary` of `libLLVM-23.dll` (153 MB, in the file cache) takes 18.7 ms, target, context and target machine setup 1.1 ms, the first part of a process 17 ms (code not touched before), then a small part 6.9 ms. Loading adds 8 MB of working set, 27 MB after the three parts. A fresh process that lowers only part 46 in process takes 59 ms in all, the same as one clang start, so the gain is in a process that stays (the server) or lowers several parts.
  - Only the LLVM half could be measured: parsing the IR, `default<O3>` and the object, the work of the clang step. A small part saves the clang start (57 -> 7 ms). A big part gains nothing: the msys2 `libLLVM` is about 20 % slower at the same work than the release `clang.exe` (702 against 585 ms), so parts over about 250 ms of clang time should stay with clang, or the library has to come from the LLVM release.
  - The object code is the same: the disassembly of all three parts is byte identical with the tool chain's. The file differs by the empty `.llvm_addrsig` section clang adds (1155 against 1065 bytes for part 46); the C API has no switch for it (`TargetOptions::EmitAddrsig`), a C++ shim has.
  - The MLIR half (134 of the 191 ms for a small part) is not measurable with what is installed: msys2's `libMLIR-C.dll` and `libMLIR.dll` are empty shells (1 and 6 exports), the C API only exists as the 57 static `libMLIRCAPI*.a` (C++, mingw ABI), and this machine has no mingw compiler or CRT (`cc-libs`, `gcc-libs`, `llvm`, `mlir` and `lld` only). mlir-opt (136 MB) and mlir-translate (47 MB) link those archives statically and each load `libLLVM-23.dll` too.
  - Before step 2, one of these has to be decided: (a) install `mingw-w64-ucrt-x86_64-gcc` (or clang with the mingw CRT) with pacman like the other tools and build one shim DLL from the C API archives next to `strict` (a guess of 15-40 MB, built once per machine, loaded at runtime), (b) the same shim prebuilt and downloaded into `Tools/`, (c) only the LLVM half in process (50 ms of 191 for a small part, the pure C probe is that code already) and mlir-opt and mlir-translate stay tools. With (a) or (b) a small part should go from about 191 ms to 10-15 ms in the warm server, which is the 0.63 -> 0.45 s of the one-line edit estimated above; with (c) 0.63 -> 0.58 s.
- **Step 2 result (2026-11-30, option a: msys2's `mingw-w64-ucrt-x86_64-gcc` installed with pacman, 25 s, no prompt):**
  - Identical output: all 12 parts of a Sum copy (8 runtime parts of 200-300 KB, 4 program parts) give the same LLVM IR text as mlir-opt plus mlir-translate and the same object as clang apart from the 4 timestamp bytes of the COFF header (clang writes the time, the library 0); the linked executable has the same hash both ways. Two things were needed for that: the library prints the lowered MLIR and parses it again before translating, like the two tools do (otherwise phi inputs come out in another order), and it sets `EmitAddrsig` like clang.
  - One-line edit of a Sum copy, served and warm, 6 edits each in the same session: 0.60-0.65 s wall and 0.52-0.57 s inside the build with a server started with `STRICT_LOWER=tools`, 0.38-0.54 s wall and 0.32-0.37 s inside in process. Lowering plus clang went from 0.18 s to 0.05 s (what is left is laying out the parts), the link is 0.14 s. A fresh process (`STRICT_SERVER=0`): 0.64 s -> 0.52 s inside the build, lowering 0.19 + 0.045 s -> 0.09 s including the load of the library.
  - Per part in a warm process: 8 KB of MLIR 21-39 ms (tools 191 ms), 21 KB 108 ms (219 ms), 298 KB 0.86-0.99 s (0.96 s). The tools lower all changed parts in parallel, the library one after the other, so `Lowering.Budget` sends only edits of up to 40 KB of changed MLIR through it; cold builds and the self-build (2 MB per part) are unchanged.
  - gcc and lld are in the pinned `WindowsTools` installer, a fresh machine builds the library (an older one: the pacman line in the README).
  - Not done: old `Tools/StrictLower.*.dll` of earlier source versions are not removed, Linux and macOS (step 5).

### 10. Keep type inference in obj between builds (measured 2026-12-01, skipped)

A chunk job that a dependency edit makes stale infers its package again before compiling. NeuralNetworks after an edit of `Sylvester.strict`: the 16 chunks linking it rerun in parallel (2.8-3.4 s), one such job takes 0.99 s of which inference and source discovery are about 0.5 s. A stored inference would save about 0.5 s of a 10-12 s rebuild (about 4 %, less its load time) and needs a disk format for TypeInference with stamps; skipped at the 3 % line. Kept chunks no longer start a job at all (b84c4c81).

### Deferred

- **A slower, smaller debug executable from a reduced emitter.** Tempting because emission dominates a cold numeric build, but the variants are not optional (table under option 5) and the cost is regenerating text per variant, so option 5 gets the same build speed with the fast executable and one code path. Only the toolchain side of the idea survives, and that is option 7.
- **Per-method object files with per-method relocatable linking.** The parts already give incremental linking: warm ThinLTO link is 0.37 s for an 11.9 MB exe, fixed overhead 0.15–0.2 s. Going finer would trade that for a custom linker or many small objects, with a large effort and a small gain over options 1–5.
- **Skipping the link when only bodies change.** The warm LTO cache already makes this 0.16–0.37 s; not worth a second code path.

## Suggested order

1. Option 1 (compiler stamp) — smallest change, removes the worst cliff (every rebuild invalidates everything).
2. Option 7 (dev link without ThinLTO) — smallest change on the biggest number of a small edit.
3. Option 3 (key compare) — small, makes the big incremental path clean.
4. Option 2 (server-side parse + analysis cache) — turns the 4.6–7.1 s all-cached folder build into sub-second.
5. Option 5 (loop emission) — the ceiling for cold builds; do it with Math as the reference package.
6. Option 4 (shared prebuilt parts) — cold-build win that stacks on 5.
7. Option 6 (small wins) whenever a file is already open.

Options 1–3 and 7 are all "do not redo unchanged work" and together should bring a one-line change in a small program to well under 0.5 s and an all-cached folder build under a second. Options 4–5 are what make a *cold* build of numeric code stop being minutes.

## Risks to watch

- Every cache here is keyed on something that can silently go stale. Each option needs its own invalidation story and, where possible, the `STRICT_EMISSION_CHECK=1` comparison as the safety net.
- Speed rule applies to the fix as much as to the build: a cached path that takes 10 s where it took 1 s is a regression even if it skips work.
- Do not measure on a machine that is building for another session; the numbers above were taken under contention and are a lower bound on the real gain.

## Build time (2026-11-27, `STRICT_BUILD_PROFILE=1`, `STRICT_GPU=0`)

One table per build kind. A step is listed when it is large enough to skip, cache or make incremental. Nested lines sit inside the phase above them.

### Self-build of `Compiler/Strict.strict`

Profiled run, emission cold, link warm: 89.5 s. An earlier run the same morning with a cold link and a compiler file newer than `strict.exe` was 118 s.

| Step | Time | Skip when |
| --- | --- | --- |
| Function bodies, 5030 functions, nothing cached | 48.4 s (5-8 s since cf191723) | The emission cache hits. A codegen-stamp miss emits all of them. The 8× over the 2026-11-26 seed came from the mutable `MlirModule` member, see the end of this section. |
| MLIR emission, including the bodies | 58.0 s | Same cache. Reachability 3.9 s, safety 1.7 s and GPU kernels 2.1 s are inside this and are skipped by a served compile (`STRICT_SERVER=0` on this run). |
| Verified, the test gate | 14.2 s | Dependency linking 6.8 s and saving homes 4.5 s rerun every self-build. Homes can wait until a linked source changes. |
| Frontend inlining | 2.9 s | |
| Host lowering (`mlir-opt` and `mlir-translate` were under 1 s here) | 0.9 s | |
| Linking, warm ThinLTO cache | 0.6 s | The cold link the same morning was 21.3 s. The cache already skips it. |
| New executable checks | 0.05 s | 23.3 s when a compiler file is newer than `strict.exe` (that file's check, plus `Runtime/Hosted.strict` and `Runtime/Core/GpuMemory.strict`). Already skipped when nothing is newer. |
| Not in a phase line | ~12 s | The 126 MB `.mlir` and the emitted table. |

### `Examples/Sum.strict`

| Build | Total | Where it went | Skip when |
| --- | --- | --- | --- |
| Fresh program | 2.25 s | Lowering 0.93 s (`mlir-opt` 0.26, `mlir-translate` 0.18), host clang 12 jobs 0.63 s, link 0.15 s | The 12 clang jobs are the runtime parts. A repeat compiles the one changed part. |
| One-line edit (`Sum + 0`) | 0.54 s | Lowering 0.14 s, clang 1 job 0.03 s, link 0.14 s, 1 of 2 functions re-emitted | Unchanged parts already stay. The link is the floor. |
| Web | 12.1 s | `emcc` 8.1 s, `wasm-opt` 2.2 s, clang 0.9 s | `wasm-opt` is the optional dev-build cut. |
| Fresh again, `Examples/obj` deleted, `Tools/PartCache` kept | 0.72 s | Lowering 0.12 s (`mlir-opt` 0.07, `mlir-translate` 0.05), host clang 3 jobs 0.05 s, link 0.14 s | The other objects are the runtime and base-type parts. Ten of them were copied from the shared cache. The cold run just before this was 1.65 s (clang 12 jobs, 0.59 s). |

### Native test, `strict test Math native`

Served compiles, same flags. The published 2026-11-26 one-line edit was 7.0 s.

| Build | Total | Reachability | Safety | Bodies | GPU kernels |
| --- | --- | --- | --- | --- | --- |
| First served compile, unchanged Math | 5.73 s | 1.96 s | 0.78 s | 0.24 s | 0.26 s |
| Second served compile, same source | 2.21 s | 0.017 s | 0.025 s | 0.09 s | 0.12 s |
| One-line edit that adds a call (`4 + 1`) | 5.17 s | 1.51 s | 0.039 s | 0.28 s | 0.14 s |
| One-line edit with the same calls (`6, 8` / `10`) | 4.15 s | 0.032 s | 0.043 s | 0.36 s | 0.15 s |

The resident server keeps the parsed table, the closure, the safety flags and the GPU table. An edit that changes calls still walks reachability (1.5 s); that walk is the result, not a stale edge list.

Fresh self-build function bodies (2026-11-27 evening, `STRICT_SERVER=0`): 4.6 s before the resident tables, 40.6 s after them (each per-function `module.Emission` went through `MlirModule`, which got a mutable `memory` member), 5.2-8.1 s since `MlirEmission` holds that call (cf191723); the stages vary by 3 s with the machine busy.

