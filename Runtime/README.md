# Strict.Runtime

The Strict VM runs bytecode for tests and scripts. Resolver assigns slots to locals and registers, resolves jumps and decodes constants.
Optimized runs combine steps and join appended text once after a loop. Tracing keeps individual instructions.
Each Machine caches its own constants.

See [test selection](../Development.md#unit-and-functional-tests) and [runtime notes](../Development.md#runtime-notes).
