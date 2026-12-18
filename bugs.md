# Bugs
- `AcyclicDependencies.ResolveTargets` ignores a package qualifier when one folder owns the name: `ImageProcessing/Image` in DeltaEngine's `Frameworks` counts as `Games/FractalZoomer/Image`, 18 false `PackageDependenciesMustNotCycle`.
- The native linker picks a same-named type of another package over the qualified one (not confirmed yet): DeltaEngine's SoulCraft `BackendChecks` and `ContentBuild` (`Ui/Account` linked as `Frameworks/Account`) and `SoulCraft.strict` (`Graphics3D/Level` as `Games/RocketCommander/Level`) fail with `UnresolvedLink`.
