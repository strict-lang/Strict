# Bugs
- A script outside a game drops a plural type of that game when another folder has the singular (`SourcePool.IsIncluded`): in DeltaEngine `strict -c` with `Games/GhostWars/Match.Ready.elapsed` fails at `GhostWars/Scene.strict` line 27 with `Unsupported native call Strict/List(Level).Layout`, `Levels` is read as a list of another folder's `Level`.
