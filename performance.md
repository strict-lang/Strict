# Performance
Open speed work, best first: gain, size, where. [bugs.md](bugs.md) first. A line goes once tried, kept from 3 % on, its measurement stays in the commit. Old texts and designs: `git show 52f45183:performance.md`.

- The test count of a stored result decodes the whole test method, 3 ms a file (`test Math unit` 155 to 176 ms): store the number; small; `Runtime/Core/SlowTests`.
- Call closure derived anew without the server: 0.7 s of about 2.7 s of an unchanged native Math test build; keep it on disk; small to medium; `Compiler/MlirBase/MlirReach`.
- Regex FindAll and Replace with groups on 48 KB: 245 to 258 ms natively, Python 76 ms; medium; `Regex/RegexMachine`, `Regex/RegexScan`.
- Cleared pages of small texts: 31.5 to 29 ns a text (8 %) when unscanned texts get size classes of their own; medium, risk for GPU blocks in the same classes; `strict_gc_small_page`.
- Writes into a list member are versioned: 3 million 72 to 727-1375 ms; time it on the current build, then the method-local proof or a 24 byte record; large; `obj/pending/cheaper-ownership.md`.
- Candidates in one request: about 11 ms to build each (20 take 395 to 440 ms), wanted 0.3 ms: no parsing and linking of what did not change; large; `Runtime/CandidateBatch`.
- Type inference kept in obj between builds: 1.4 s in each chunk job, 3 % of a Runtime native test build, 5 % with 2 file chunks; large; `Bytecode/Linking/KeptInference`.
