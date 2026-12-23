# Open performance work

- Repeat the Starfall span comparison for 3207f6bd below 10% load. Use the local obj/trial/abfix.ps1 with BalanceA and BalanceNoA if available. Require a gain beyond control noise.
- Check priority inversion. Time a normal Starfall build during a below-normal DeltaEngine check before and after the change. A low-priority thread must never hold up a build.
- Profile one cold SoulCraft child with Compiler/NsysProfile.ps1. Measure Defaults.Of, Inferring.RawParameters, ShapeTyping.InferTypes, Inferring.Plain and CrossChanges.RefreshAll. Compare first-file CPU and wall time.
- For a cold Compiler check measure closure traversal, SourceDisk.Write, Source.scans reloads per child and repeated FoldedNames.Head parsing. Verify each file's own dependency closure.
- After one file edit measure ResolveCheck for dependents and shared link writes after the answer. Compare served and direct time and memory separately.
- For an incremental Compiler native test measure serial inlining, global passes and repeated link-cache reads. Compare one changed chunk with the same edit.
- For a clean Compiler native test prove every register is written before reading it before removing zero stores. Compare cold frontend, lowering and clang time separately.
- Profile a full install with a sibling rerun. Measure peak RAM and wall time in SiblingRerun.Width, sibling validation and linking, Compiler native tests, Layered, CheckPaths, CheckStale, CheckTurns and CheckReplace. Keep 20 GB free.
- Measure warm Solver Checks/Checking.strict requests. Try reusing SourceFiles.Of on unstored failing files. Count CodeTree.Folders traversals and time NamedFiles.IsPassed.
- Test moving dead local lists in Frame.Build instead of strict_list_copy. Compare record updates and CaptureTheFlag speed. Keep slots inside Frame.
- Measure reads of small numeric lists on the web with local buffer reuse enabled.
- Use Runtime/Cost/TestValue.strict to find expensive tests with unique coverage. Compare native instruction coverage for native-only cases. Preserve every test and its limits.
- Avoid a third body parse in ResolveCheck. Try passing the receiver from FileCheck.MethodIssue to HiddenType and ArgumentTypes. Measure per-file validation time.
