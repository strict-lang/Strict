# Bugs
- `Dictionary(Numbers, Number)`, `Dictionary(Texts, Number)` and every other dictionary with a list type as key start with 2 entries that are no pairs (VM and native: `.Length` is 2 when empty), a native lookup in one ends in an AccessViolation.
- `Infinity.Ceiling` and `-Infinity.Ceiling` are NaN while `Floor` and `Round` keep the infinity, and `-Infinity.SquareRoot` is Infinity where `-4.SquareRoot` is NaN (VM and native, low priority).
- `strict test Compiler/WebBuild.strict shown` (`STRICT_SERVER=0`, strict.exe of 084bc6c4) ended once with an access violation (exit code 3221225477) on 2026-12-18 and passed in at least 20 runs after it, maybe the piece of a long text read as a pointer (fixed with Examples/Values/CutText). Keep the dump when it happens again.
