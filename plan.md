# Handoff (2026-11-30, after the in process lowering step)
State: master is committed, nothing pushed, no `obj/Strict.hold`. The last fixpoint (stage 2 = stage 3) was at 4b56274a. The GPU is back since the reboot, check `nvidia-smi` before GPU work.

Done since the reboot: a project's own tree skips what git ignores (22e27703, answers kept in `obj/Strict.folders`), small edits are lowered in process through `Tools/StrictLower.<hash>.dll` (4b56274a, option 9 step 2 in BuildSpeedAnalysis.md, a one-line edit 0.54 -> 0.36 s inside the build, identical objects).

Open, in the coordinator's order:
1. bugs.md, silent wrong result (Solver): a parameter named like a member reads the member. Test-first on the VM and natively, tell Solver's agent (dispatch ctx_28ad7cbcbafe).
2. bugs.md (Ben): `VectorLoopMustUse32BitNumbers` on a plain sum of squares, `C:\code\GitHub\strict-lang\Ben\Tasks\Oracles\SquareSumOracle.strict` (read only). Test-first, tell Ben's agent (dispatch ctx_e094504d76bb).
3. performance.md (Solver): a bounded memo of parsed Regex patterns keyed by the pattern text. Test-first, measure before and after, tell Solver's agent (dispatch ctx_7568ad685d9f).
4. Named iterators over counts: design and draft in `obj/FlatLoops.draft.strict` (collapse a perfect nest of two count loops in `LoopCodegen.Loop` where the types are known, exact through Floor, `Math/Size.for` is the real user; measure a serial nest too, the flat form pays a division per step).
5. The mutation backlog in bugs.md: 542 survivors in 60 files, lists in `obj/MutationSweep.results` and `obj/mutationlogs/` (rerun with `strict test <file>` per file when obj was cleaned). Validators and Expressions first, small commits, one self-build per commit, a fixpoint every 3-4.
6. Older: a fully cached `strict test <file> unit` of a file with many linked homes (Solver's `Language/Assignment.strict` 5.3 s before its first line, `Validators/ValidateCheck.strict` 1.1 s here; opening the 277 homes takes 425-661 ms, `Execute.Stale` may only need `IsCurrent` and `IsTested`; a shelved attempt is `obj/shelved-linkedhomes.patch`), the other bugs.md lines (the nine Slow tests first, the nightly program without native tests, CheckFrames, the two outputs of the self-build) and StrictComfy's `Defaults` member flagged by `DefaultCheck`.

Not to touch for now (the owner edits them): the file-row code of `Compiler/WebRuntime.js` and StrictComfy.

Orca: a worker_done closes the dispatch at once; earlier reports of one task go out with `--type status`. Hold `obj/Strict.hold` again before the next compiler or runtime edit, a strict command rebuilds strict.exe from the working tree otherwise.
