# Bugs
- `strict check Compiler` reports FolderMustNotExceedFiftyFiles: Compiler/MlirFacts has 51 .strict files since b3fbe0b1 (ReductionChoice.strict)
- `strict check .` reports 8 PackageDependenciesMustNotCycle between Expressions and Bytecode since 2026-12-08: `Expressions/ArgumentTypes.strict` and `FileCheck.strict` use `Bytecode/DefaultInstance`, six Expressions files use `Bytecode/Optimize/Mentions`
- Native release builds fail with `MemberNeedsInstance` when a `constant` calls a type method that calls another type's `From`/`Read` method without an instance (`HopRun.Cleared = HopRun(Play("E#|##"), mode = 3, bank = 5)` -> `Scan.Read("E#|##")` -> `Grid.From("E#|##")` in `Games/Quillhop/Scan.strict:17`, which also caused release `Quillhop.exe 3` to hang instead of quitting)
