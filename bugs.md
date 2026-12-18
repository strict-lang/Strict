# Bugs
- A script outside a game drops a plural type of that game when another folder has the singular (`SourcePool.IsIncluded`): in DeltaEngine `strict -c` with `Games/GhostWars/Match.Ready.elapsed` fails at `GhostWars/Scene.strict` line 27 with `Unsupported native call Strict/List(Level).Layout`, `Levels` is read as a list of another folder's `Level`.
- `Dictionary(Numbers, Number)`, `Dictionary(Texts, Number)` and every other dictionary with a list type as key start with 2 entries that are no pairs (VM and native: `.Length` is 2 when empty), a native lookup in one ends in an AccessViolation.
- `Infinity.Ceiling` and `-Infinity.Ceiling` are NaN while `Floor` and `Round` keep the infinity, and `-Infinity.SquareRoot` is Infinity where `-4.SquareRoot` is NaN (VM and native, low priority).
