# Performance
Open speed work, best first: gain, size, where. [bugs.md](bugs.md) first. A line goes once tried, kept from 3 % on, its measurement stays in the commit. Old texts and designs: `git show 52f45183:performance.md`.

- The VM asks for the test deadline at every call (a Text compared with ""): 68 ns of the 5.1 us of a call (1.3 %, Fib(25)); a number instead of a Text; small; together with other VM work; `MutationCache.Stop`.
- Regex FindAll and Replace with groups on 48 KB: 245 to 258 ms natively, Python 76 ms; medium; `Regex/RegexMachine`, `Regex/RegexScan`.
- Cleared pages of small texts: 31.5 to 29 ns a text (8 %) when unscanned texts get size classes of their own; medium, risk for GPU blocks in the same classes; `strict_gc_small_page`.
- Writes into a list member are versioned: 3 million 72 to 727-1375 ms; time it on the current build, then the method-local proof or a 24 byte record; large; `obj/pending/cheaper-ownership.md`.
- Edit and unit test of a compiler file on a server: 3 s for a file many types mention (Runtime/Answer, 5.9 before 013c1284), 0.8 to 0.95 in a trial that links only the edited type anew; when only bodies change nothing else needs it, its inferred scopes say so; medium; `Runtime/Answer.Fresh`, `Runtime/Execute.Serve`, design in `obj/pending/handoff.md`.
- Candidates in one request: 20 take about 250 ms seen from a shell (75 of it the shell), 200 that only change their body 1070 (5.4 each, 3 tests; 1900 for 200 mixed ones before 5a3bd078): Inliner, Resolver and TailCalls of the tests 1 ms (without inlining the tests nothing was won), the tests run 0.5, their statements 0.25, test code 0.3, inference 0.27, parsing 0.23; wanted 0.3; medium; `Runtime/CandidateBatch`, `Runtime/TrialMachine`.
- Type inference kept in obj between builds: 1.4 s in each chunk job, 3 % of a Runtime native test build, 5 % with 2 file chunks; large; `Bytecode/Linking/KeptInference`.
