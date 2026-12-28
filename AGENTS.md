# Shared rules

Read these rules in every checkout. Follow the local rules too. The last section applies only to Strict.

## Protect work

- Work in the assigned checkout. Never copy, clone, junction or create another worktree, even in obj or temp. A junction once caused the original checkout to be deleted.
- Other sessions share the tree. Never discard their edits. Use git for recovery.
- Sibling repositories are read-only. Compare status before and after tests. Report any rewrites to the coordinator. Restore nothing, even tracked game content.
- Report upstream faults with the file, line and exact reproduction.
- Never expose secrets or user data. Preserve line endings. Check the diff. Stage files by name.
- Never force push or rewrite pushed commits. Verify reported hashes in git log.
- Push your own green commits after each commit or finished piece. Only Strict waits for an install through the whole gate.
- Never commit Release, obj, artifacts, logs, binaries (including exe, wasm, ptx, fatbin and model weights), model or kata results and replies, saves, keys or user data.
- Release or install only when all tests and checks pass. Never drop a test, weaken an assertion or raise a limit to pass.
- When a task ends, look at and remove the pictures, frames, trial programs, copies and browser profiles you made. Keep the report, its few pictures and what the next step needs.
- Never remove paid model answers, ledgers, saves, models, anything in git or files of others.
- Put scratch in obj. Never clear it. Older full tests can delete unrelated work.
- Remove your own pictures, trial programs, test folders and copied build files when a task ends, after a look at them. Keep the report and what the next step needs. Never remove files of others, paid answers, saves or models.
- Exclude obj, artifacts, Release and Tools from recursive searches, builds and tests unless investigating that tree.
- Stop only processes you started, by ID. Never kill processes by name.
- Clean up your own files when a task ends: pictures, trial programs, copies of build files, browser profiles. Keep the report and what the next step needs. Never touch paid model answers, ledgers, saves, models, tracked files or files of others.

## Machine limits

- Keep 20 GB of RAM free. Check nvidia-smi and leave at least 0.5 GB of VRAM free.
- AiServer has a 24 GB card. The owner's PC has an RTX 3080 with 10 GB. Record the actual hardware.
- Check for MossImage and H3Video before starting either. Run only one at a time.
- On AiServer use all cores day and night. Set no thread limits of your own.
- Run Strict backend work and every strict build at normal priority.
- Run Ben and Solver workloads, long tests, validators and mutations below normal.

## Scope and time

- Use short replies. Estimate from the actual change. Give the user PowerShell 5.1 commands.
- Reproduce the exact failure first. Keep fixes focused. Stop and explain if the change spreads beyond the request.
- After 20 unsuccessful edits in one prompt, stop. Give the failing test, error, likely cause and up to three fixes.
- State the expected duration before a command. Start with the smallest case when unsure.
- Get owner or coordinator approval for tests over a few minutes or other long runs. Run approved jobs in the background. Write results as they arrive and report progress.
- Limit tool calls to five minutes. Split long suites by folder into 4.5 minute slices. Clean up your own leftover processes. Do not poll with sleep.
- Limit workers and workflows to ten minutes. No Workflow tool or more than three parallel workers unless requested in this prompt.
- Only the main session runs all folders and games, at most once daily.
- Stop near ten times normal, at a stalled budget or on unrelated work. Report command, elapsed time and likely cause. Diagnose before retrying.
- Repeat sub-100 ms measurements briefly. Time seconds once unless separating cold and warm caches. Take the first long result.
- Keep README to an overview. Put commands, setup and tests in Development.md and rules in AGENTS.md.
- Keep bugs.md and performance.md to open issues, one per line. Verify fixes before removing items. Omit empty lists.
- Keep results in that project's benchmarks.md, future ideas in ideas.md and milestones in plan.md.

## Code Style

- Read [Common mistakes](Language.md#common-mistakes) before writing Strict. Check Language.md and base type tests before explaining semantics.
- Write new logic in Strict. Reuse existing code. Avoid unnecessary dependencies, abstractions and special-case kernels.
- Use tabs, descriptive names and no comments or blank lines in methods. Avoid duplicate tests and production code.
- At most 4 parameters. Names have 2 to 50 characters. Keep methods and types within their limits. strict check enforces these rules. Never loosen a validator.
- Ask before adding methods to root base types. Keep one solution per problem.
- Keep fixtures tiny and files below about 1 MB. Keep application data in its own repository.

## Strict Semantics

- Preserve value semantics. Reuse storage internally when the old value is dead. Never add mutable features for speed.
- Compare compatible types by all member values. Preserve Any text conversion for every type, including Color.
- Use Error for exceptions. Keep Path compatible with Text without redundant conversions.
- Respect package-qualified names even in cached files. Never silently substitute another type. See Language.md for lookup order.

## Scripting

Prefer `strict -c '<code>' [args...]` or `strict run <file>`. Write one statement per line. Use another tool only for a missing capability.
For stdin use `"hello" | .\strict.exe -c 'logger.Log(Process.Input)'`. More in [Development](Development.md#scripting).

```powershell
.\strict.exe -c @'
path = "Compiler/Foo.strict"
text = File(path).ReadText
if text.Split("old").Length is not 2
	return Error("ExpectedOneMatch in " + path)
File(path).Write(text.Replace("old", "new"))
'@
```

## Verification

- Tests lead each method. For new behavior see a focused test fail for the right reason and pass with the implementation. Keep both together.
- Reuse coverage for refactors. Add at most one regression test per bug.
- Run `strict test <file> unit` for both passes. Expect milliseconds warm or about a second after a heavy edit.
- Exercise slow tests by method or natively. A plain file test includes mutation. Never mutate IO or model loading.
- Require zero issues from `strict check <changed folder>` in seconds. Avoid casual root sweeps.
- Test changed files, their package on VM and native, and one direct consumer. Reserve expensive runs for the agreed gate.
- Times a command prints add up: one line per step in the order they end, each with the time since the line before, work side by side is one step, only the last line has the total (Expressions/Phases.strict, both bootstrap scripts). Name a single program only when it fails or is far too slow, never by an internal name alone.
- Keep exit codes visible. Report missing tools, linker and platform failures. Record second-pass-only successes as faults with test and line.
- Measure Release builds without competing builds. Report time, allocations and size. Below 5% is noise. Prefer speed from 5%. Record the cost of semantic fixes.
- Keep diagnostics costing over about 1% out of release. Surface errors in every mode.

## Strict repository only

- Commit green changes on master about every 1 to 2 hours. Branch only if the owner requests it for long work. Leave release artifacts to the owner.
- Keep root strict.exe working. Maintain obj/Strict.hold from the first compiler edit through install. Put your live PID and process start time on line one. Renew after install and tie its lifetime to your process.
- Use strict stop only for the intended executable. Compare stages with STRICT_SERVER=0.
- After Compiler, Bytecode or Expressions changes build and test stage 8. Reserve stage 0 for experiments. Never install a stage manually.
- For a crashed or badly stalled self-build use Compiler/Bootstrap.cmd under install controls. Keep older compilers compatible with live runtime sources.
- Before requesting install follow [the gate](Development.md#install). Require the 8 to 9 to 8 module match, stage 9 native package tests, all GateChecks programs and a green Compiler/Neighbors.ps1.
- No strict command ever builds, checks or reads a repository beside the current one. Only Compiler/Neighbors.ps1, started by hand, tries a candidate on them. Freeze Strict source edits meanwhile.
- `strict build` after a pull stays fast: it builds, runs no test and no check program, and replaces strict.exe. CheckPulled guards it.
- The owner allows one second checkout, obj/output/ForTest/Strict, only for the agent who installs and only to test a candidate before an install. Never push from it and never make another one.
- Require a clean tree and coordinator approval for `strict build full`. Report commit, first eight SHA-256 digits and time or refusal immediately.
- Regenerate the seed at most daily after significant build-path work, only if bootstrap fails or a push needs it. Verify by bootstrapping.
- Split out types instead of growing TypeInference, KnownTypes, ResolveCheck, FileCheck, TypeShape, Machine or Frame.
- Keep bytecode self-contained and limited to used methods. Preserve package paths. Include every build input in cache keys. Compare emissions against the prior compiler.
- Read [compiler notes](Compiler/Development.md) before changing shipped files or precision. Keep explicit precision, exact indices and sensitive accumulators. Require reference quality and paired full-model timing.
- A required GPU loop falling back on a supported device is fatal. Log absence once for optional GPU work. Respect GpuRequirement.Require.
- Use only Compiler/NsysProfile.ps1 for nsys. Measure one image or video at up to 480p or a 256 or 512 crop. Exclude loading and merging. Use asynchronous timestamps.
- Compare text logits against STRICT_GPU=cpu. A near tie can change tokens. STRICT_GPU=0 stops programs that require a GPU.
