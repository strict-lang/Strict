# Performance
Open speed work, best first: gain, size, where. [bugs.md](bugs.md) first. A line goes once tried, kept from 3 % on, its measurement stays in the commit. Old texts and designs: `git show 52f45183:performance.md`.

- Result reuse on again (off since e0e98c0f): Ben's practice 408 to 374 s, Examples/Evaluation 2 to 3 times; measure Ben and Solver first, owner decides; `CheckReuseCases`, `obj/pending/reuse-plan.md`.
- Candidates in one request: about 11 ms to build each (20 take 395 to 440 ms), wanted 0.3 ms: no parsing and linking of what did not change; large; `Runtime/CandidateBatch`.
- Writes into a list member are versioned: 3 million 72 to 727-1375 ms; time it on the current build, then the method-local proof or a 24 byte record; large; `obj/pending/cheaper-ownership.md`.
- Call closure derived anew without the server: 0.7 s of about 2.7 s of an unchanged native Math test build; keep it on disk; small to medium; `Compiler/MlirBase/MlirReach`.
- The test count of a stored result decodes the whole test method, 3 ms a file (`test Math unit` 155 to 176 ms): store the number; small; `Runtime/Core/SlowTests`.
- Regex FindAll and Replace with groups on 48 KB: 245 to 258 ms natively, Python 76 ms; medium; `Regex/RegexMachine`, `Regex/RegexScan`.
- Cleared pages of small texts: 31.5 to 29 ns a text (8 %) when unscanned texts get size classes of their own; medium, risk for GPU blocks in the same classes; `strict_gc_small_page`.
- Type inference kept in obj between builds: 1.4 s in each chunk job, 3 % of a Runtime native test build, 5 % with 2 file chunks; large; `Bytecode/Linking/KeptInference`.
- In-process lowering of more than 40 KB changed MLIR: library from the LLVM release, a thread per part; gain not measured; large; `Compiler/Lowering`, [BuildSpeedAnalysis.md](BuildSpeedAnalysis.md).
- Dictionaries on the VM are searched pair by pair: 16000 keys 1.8 s, 0.1 s with an index on the native side table; medium; no workload above 64 pairs known.
- Text.Repeat and byte helpers (hex, little endian, `\HH`) for agents' scripts instead of Python: new methods of root types, owner decides; small.
- 32 bit members of number-only types as 4 byte words: not measured; weeks; every reader of member slots changes.
- Incremental marking for framed programs: the one full collection of ParticleStress 1M is 38 to 58 ms, slices of 1 ms at frame ends; weeks.

## GPU
- Qwen3.5-9B decoding, about 760 small kernels a token (about 1 of 6.9 ms): a fusing emitter; large. `HeadScales` in `Rotate` and `Normalize` with quantize were tried, under 3 %.
- Qwen3.5-9B MTP (5.5 ms a token): tree drafts, not measured; DeltaNet replay with one thread a state column saves up to 0.5 ms a step, needs a loop Strict can not express; large.
- f32 kernels (loops reading `value.Bits is 32` members) for rows on WebGPU, CUDA has them; gain not measured; medium.

## Model: Ternary Bonsai 27B (GPU, 12.7 to 18 ms a token on the RTX 4090, Prism's llama.cpp about 11)
- 5 to 8 tokens in one kernel for `LookupDecoding`: 8 tokens take 32.4 ms, 4 take 18.1; two 4 token chunks (37.8) and a whole block a lane were slower; medium.
- Small kernels are 3.2 of 11 ms a token: `Sylvester` 0.63, `DeltaBlock.Read` 0.46, `Normalize` 0.46, quantize 0.33, `Update` 0.26; one pass for both reads gave nothing on 9B; large.
- 10 GB budget: 22 to 24 instead of 12 to 14 ms a token: 3 to 4 of 12 CUDA graphs made anew, 3 to 4 allocations and frees a token; medium.
- CPU loops unpack 3 bit rows to doubles (`MlirWidths` decodes 4 and 6 bit blocks per use); gain not measured; medium; no GPU.

## Model: Qwen3.8-Flash-Next (GPU, about 280 ms a token, 325 with MTP drafts)
- Draft acceptance on a longer chat answer and with 3 drafts: 7 and 12 of 24, llama.cpp reports 89 %; medium.
- The 3 token `Steps` costs about 1.5 plain steps; medium.
- The QSA indexer past 2051 tokens; medium.
