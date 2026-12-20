# Bugs
- `strict test Compiler/WebBuild.strict shown` (`STRICT_SERVER=0`, strict.exe of 084bc6c4) ended once with an access violation (exit code 3221225477) on 2026-12-18 and passed in at least 20 runs after it, maybe the piece of a long text read as a pointer (fixed with Examples/Values/CutText). Keep the dump when it happens again.
- A `Dictionary(Text, Number)` passed where a method takes another type, like `Take(point Range)`, is not reported (`ArgumentTypeMismatch` is missing), the method then reads members the value does not have. The crash of `LinkSeed.Pick` fixed on 2026-12-20 was such a call.
- `BrokenMethods.Recover` links a second time when linking a file failed. When that works the first error is never shown: `strict test <file>` ends with exit code 1 and no message.
