# Bugs
- `-Infinity.SquareRoot` is Infinity where `-4.SquareRoot` is NaN (VM and native, the power function of C does the same, low priority).
- A default value of a parameter that uses an own constant in an expression, like `IsNew(since = Process.Variable(begun))` or `since = begun + "a"`, gives `UnresolvedLink` when the default is used, the plain constant works.
- `strict test Compiler/WebBuild.strict shown` (`STRICT_SERVER=0`, strict.exe of 084bc6c4) ended once with an access violation (exit code 3221225477) on 2026-12-18 and passed in at least 20 runs after it, maybe the piece of a long text read as a pointer (fixed with Examples/Values/CutText). Keep the dump when it happens again.
