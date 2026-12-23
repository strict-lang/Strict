# Strict.Bytecode

Bytecode turns typed expressions into instructions for the VM and native compiler.
Optimization inlines calls and combines operations. The linker packages used methods under their original package paths.
A linked program runs without Strict source files.

Cached bytecode checks source stamps and method fingerprints.
See Binary/TypeEntry.FormatVersion for the format and VerdictLog.Of for reuse policy.
Verdict logging is on by default. Full verification and gate runs bypass cached decisions.
