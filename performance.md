# Performance
Open speed work, best first: gain, size, where. [bugs.md](bugs.md) first. A line goes once tried, kept from 3 % on, its measurement stays in the commit. Old texts and designs: `git show 52f45183:performance.md`.

- 61 % of a small native test's MLIR functions are unreachable (320 strict_gpu*), the link drops them but mlir-opt, mlir-translate and clang see them (Gemini's count, a RegexBench build 13.3 s); drop them before mlir-opt, keeping those called from C, by name, from kernels or callbacks; only a cold Tools/PartCache or a runtime change pays it (a warm HelloLogger build is 0.9 s in all); medium; `Compiler/Mlir/MlirReach`.
