# Plan: Background Native Hot-Method Acceleration for VM

## Measured Baseline (2026-12-20)
- **2a. Unchanged & hot share (`strict test ... sampled`, `STRICT_SERVER=0 STRICT_GPU=0 STRICT_GATE=1`)**:
  - `DeltaEngine` (`RealTimeStrategy/Combat/CaptureTheFlagProcessor.strict`): `121/121` (`100%`) samples in unchanged files (`0` dirty files); `120/121` (`99.2%`) in top 20 methods (`NavigationMap.Grass` `77`, `NavigationMap.Fill` `22`).
  - `Ben` (`Search/Balance.strict`): `61/61` (`100%`) samples in unchanged files (`Patterns.strict`/`World/RecordFault.strict` had `0` samples); `55/61` (`90.2%`) in top 20 methods (`Calculation.Apply` `9`, `Term.IsVariable` `7`, `Evaluator.Evaluate` `6`, `Datum.Smalls` `6`).
  - `Solver` (`Checks/Checking.strict`): `81/81` (`100%`) samples in unchanged files (`LocalWhole.strict`/`WholeSmall.strict` had `0` samples); `81/81` (`100%`, 15 methods) in top 20 (`Checking.Find` `21`, `Checking.ScanFirst` `14`, `Strict/Text.in` `11`).
- **2b. Native run vs VM (same `VmCompare` calls, build excluded)**:
  - `DeltaEngine` `Advance(309, 3)`: `52.87 ms` native vs `1254.25 ms` VM (`23.7x`).
  - `Ben` `500 x Balance.Sample.Body("word")`: `2.79 ms` native vs `32.40 ms` VM (`11.6x`).
  - `Solver` `50 x Checking.Answer(...)`: `3.59 ms` native vs `22.03 ms` VM (`6.1x`).
- **2c. Small library build (`STRICT_BUILD_PROFILE=1`, stored caches)**:
  - `DeltaEngine` `NavigationMap.strict` (`52` fns): clang `0.484 s` + link `0.072 s` (`Total: 1.5 s`, `MLIR: 0.279 s`).
  - `Ben` `Search/Balance.strict` (`323` fns): clang `1.974 s` + link `0.079 s` (`Total: 3.9 s`, `MLIR: 0.479 s`).
  - `Solver` `Checks/Checking.strict` (`134` fns, `133` cached): clang `0.236 s` + link `0.079 s` (`Total: 1.3 s`, `MLIR: 0.212 s`).
- **2d. VM -> native -> VM call cost (`strict -c`, 10k-100k loops)**:
  - `Routes.Direct` (`Number.Floor` `398.9 ns/call`, `Text.Upper` `431.8 ns/call`).
  - `Foreign` / `Library.Call` (`Adder.Add` -> `Adder.dll`): `183,321.8 ns/call` (`183.3 us`, per-call DLL/symbol lookup + marshaling).
  - Record/nested-list gap: `VmValue` records and nested lists (`List(Unit)`, `List(Datum)`) cannot cross `Foreign` today (`NativeArgumentNotPassed`).

**Verdict**: Pays `6-24x` on coarse entrypoints (`NavigationMap.Grass`, `Balance.Body`, `Checking.Answer`) with `1.3-3.9 s` background compile, provided we (1) cache loaded `.dll` handles/fn pointers instead of `183 us` `Foreign` lookup, and (2) dispatch at coarse hot methods rather than tiny leaf ops, with `VmValue` <-> native record/list marshaling.

## Design
- **What exists**: `NativeCache` / `.strictbinary` (stored emission & test stamps), `LinkCache` (stored dependency types), `Routes.Direct` (fast native dispatch in `Machine.Route`), `SiblingRerun` (keyed invalidation & rerun), `LibraryBuilder` / `Library` (`.dll` load/call).
- **Flow**: `Sampler` / `ProfileReport` identifies hot unchanged methods; a background worker compiles the top-N hot unchanged subgraphs into a small `.dll` under `obj/` keyed by `(source hashes of method + transitive callees, CodegenStamp, settings)` and atomically renames it into place. On `Machine.Execute`/`Invoke`, if the `.dll` for that key is ready, VM calls the cached function pointer; edited methods and unbuilt keys run on the VM immediately with zero wait.
- **VM/native parity**:
  - *Errors & traces*: native `Error` (name + text + line) marshals back to `VmValue.OfError` and feeds `Frame.Trace`.
  - *Timeouts & `TestBudget`*: pass remaining `deadline` into native `TestBudget` and return `"Timeout"`/`Expired` cleanly.
  - *`Random` & `Mutable` lists*: pass/return `Random` state explicitly or keep `Random`-using methods VM-only at first; copy-on-write / no shared mutable list aliasing across the VM-native boundary.
  - *Tracing & memory*: disable native bypass when `isTracing` or `isSampling` is true; free marshaled `VmValue` temporaries on return and keep `strict_gc` roots scoped to the call.
- **Failure modes & tests**:
  1. *Stale `.dll` after callee edit* -> test editing a callee invalidates key and falls back to VM.
  2. *Marshaling mismatch on `Error`, `Text`, `List(Record)`* -> parity test comparing VM vs `.dll` outputs and error texts.
  3. *`deadline` / `TestBudget` / `Random` divergence* -> test timeout and seeded `Random` parity.
  4. *Memory leak across boundary* -> 100k-call boundary loop with flat memory check.
  5. *Background build race* -> test atomic `.dll` rename and immediate VM execution while build runs.
- **First 1-day step & stop criterion**: Cache the loaded DLL symbol pointer (eliminating the `183 us` `Foreign` overhead) and background-compile one coarse `Numbers`/`Number`/`Text` hot subgraph (e.g. `NavigationMap.Grass` or `Checking.Find`), measuring 10-pair `VmCompare` on `DeltaEngine`, `Ben`, `Solver`. Stop if `DeltaEngine` gain is `< 10%` or marshaling eats `> 50%` of native savings.
