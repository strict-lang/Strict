# Bugs
- `-Infinity.SquareRoot` is Infinity where `-4.SquareRoot` is NaN (VM and native, the power function of C does the same, low priority).
- `strict test Compiler/WebBuild.strict shown` (`STRICT_SERVER=0`, strict.exe of 084bc6c4) ended once with an access violation (exit code 3221225477) on 2026-12-18 and passed in at least 20 runs after it, maybe the piece of a long text read as a pointer (fixed with Examples/Values/CutText). Keep the dump when it happens again.
- `pairs(0)(0)` with `pairs = (("a", 4), ("b", 3))` passes `strict check` and runs on the VM, only the native build refuses it (`unsupported: text of Text, Number`); the same over a variable (`pair = pairs(0)`, `pair(0)`) is reported as `ListMustHaveOneType`, the direct one should be too.
- `.First` and `.Last` of a `Dictionary` pass `strict check`, the VM answers IndexOutOfRange also for a filled one, the native build stops with `NoProgramEmitted`: both should give the first pair, or the check should refuse it.
