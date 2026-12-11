- `check Expressions` hung once (2026-12-11): two `test "Expressions" "." unit --no-recursive files:...part` workers (KnownTypes to MutatingCheck, ShapeTyping to TypeChoice) spun over 4 minutes at 100 % of a core with 900 MB each, right after another strict executable's cold check of that folder. Each file passes alone in 2 to 14 s, a forced full retest takes 34 s; not reproduced in three tries

