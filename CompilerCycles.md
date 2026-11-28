# Compiler folder cycles
Owner decision (2026-11-28): a cycle between folders is an error, no exception and no sub-folder counted as one package; the Compiler gets redesigned. Delete this file when `strict check Compiler` reports no `PackageDependenciesMustNotCycle` and the check is an error.

Done: the check programs live in `Compiler/Checks` (c7a0012b, 44 -> 42 edges), the emission helpers that lived in `Compiler` moved into `Compiler/Mlir` (76bad378, -> 38), the part and GPU build types moved up and `CodegenStamp` down (83a4f559, -> 30). `Compiler` and `Compiler/Checks` are now acyclic layers on top.

Left (measured with `AcyclicDependencies.Used` per file, production lines only): 153 types of `Gpu`, `Mlir`, `MlirDevice`, `MlirLoops`, `MlirStructs` and `MlirValues` form one strongly connected component. The best order of today's folders still has 343 back references, and cutting the type graph acyclic needs about 300 of its 1285 references. A folder holds at most 50 files, so the component can not be one folder. The back references are the recursion of the emitter: a statement emits a call, loop or device part, which emits statements again (most targeted: `MlirCalls`, `MlirDevice`, `MlirGpu`, `MlirStatements`, `MlirGpuCheck`, `MlirLoops`, `MlirKernel`).

Steps, smallest first, each committed with check 0 and a fixpoint:
1. Fixtures: `GpuChoiceSamples`, `GpuLayerSamples`, `GpuNumberSamples` and other sample types are used by constants of lower folders; move them into the lowest folder that uses them, or the constants into the sample types (about 40 references).
2. A bottom layer of facts about a function (`MlirFunction`, `MlirKinds`, `MlirLayout`, `MlirCost`, `MlirGpuCheck`, `MlirGpu` queries, `MlirTexts`, `MlirEquality`): split each query type from the code that emits, so the facts depend on nothing above them.
3. Emitters only call down: the dispatch that picks how a statement, call, loop or device part is emitted moves into one hub per layer, and a lower emitter that needs a nested body gets it through a trait the hub implements (Strict traits: a type of body-less methods, see `CheckBuild`'s `TraitCheck`), instead of calling the upper emitter.
4. Regroup the folders by layer (facts, values and structs, loops, device and GPU, module) at most 50 files each, then make `PackageDependenciesMustNotCycle` count as an issue for every folder cycle.
