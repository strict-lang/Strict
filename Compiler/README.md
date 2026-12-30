# Strict.Compiler

**Developer guide**: [Compiler/Development.md](Development.md)

Builds native executables from Strict code. `NativeBuild` behind `strict build` turns all used types into MLIR (`MlirModule`, `MlirFunction`, `MlirKernel`, `MlirFastLoop`), appends the MLIR runtime (`NativeRuntime.mlir` and platform-specific runtimes embedded in `strict.exe`), and runs `mlir-opt`, `mlir-translate`, and `clang` (`Toolchain`, `ToolRunner`).

The emitters are organized into non-cyclic layers (`PackageDependenciesMustNotCycle`, at most 50 files per folder): `MlirFacts` -> `MlirKernels` -> `MlirBase` -> `MlirValues` -> `MlirMatrix` -> `MlirLoops` -> `MlirWhole` -> `MlirCache` -> `Mlir`, with `Translation` lowering host functions to LLVM IR.

See [Compiler/Development.md](Development.md) for building, linking, the native memory/GPU model, parallel loops, mobile/web targets, tests, and shipped files.
