# Strict

**Docs**: [Language Reference](Language.md) | [Development Guide](Development.md) | [Agent Rules](AGENTS.md) | [Benchmarks](benchmarks.md) | [Performance](performance.md) | [Ideas](ideas.md) | [Plan](plan.md)

<video src="https://strict-lang.org/img/SCrunchDemo.mp4" controls width="100%"></video>

[![Strict Programming Language](https://strict-lang.org/img/StrictBanner.png)](https://strict-lang.org/img/SCrunchDemo.mp4)

[Watch the SCrunch demo](https://strict-lang.org/img/SCrunchDemo.mp4): how `.strict` code is written, tested while typing and run.

## Overview

Strict is a self-hosted programming language and native runtime built for maximum speed and machine-verifiable code. Every type lives in one `.strict` file, values are immutable, and there is one way to write each construct so `strict check` and sub-millisecond inline tests accept or reject code automatically.

- **Self-hosted**: parser, type inference, validators, VM, and MLIR/LLVM native compiler are written in Strict (`strict` builds itself).
- **Sub-millisecond tests**: `strict test` runs inline tests on the Strict VM, followed by mutation testing.
- **Native speed**: SIMD/AVX, automatic multi-core CPU parallelization, NVIDIA CUDA (no toolkit required), AMD HIP, Apple Metal, and WebAssembly (`strict-lang.org` [benchmarks](https://strict-lang.org/#benchmarks)).
- **Platforms & workloads**: Windows, Linux, macOS, Android, iOS, and web; Qwen3 LLMs, Moss/H3 image and video generation, image processing, and DeltaEngine games.

```strict
has celsius Number
ToFahrenheit Number
	TemperatureConverter(100).ToFahrenheit is 212
	celsius * 1.8 + 32
```

An optional value uses `or None` (checkable, never assignable):

```strict
has Parent Context or None
if Parent is None
	logger.Log("This is the root")
```

## Standard Library

The root folder contains core types imported everywhere (`Boolean`, `Number`, `Text`, `Character`, `Byte`, `List`, `Dictionary`, `Range`, `Error`, `Logger`, `Time`, `Duration`, `PseudoRandom`, `Any`, `App`, `Generic`, `Mutable`, `File`, `Directory`, `Realtime`). A type name means the type of its own folder, else a base type, else the one in the nearest folder above it. Domain packages live in subfolders (`Math`, `ImageProcessing`, `NeuralNetworks`, `MachineLearning`, `Compression`, `Json`, `Xml`, `Regex`, `Examples`), each with a short `README.md`.

## Quick Start

Bootstrap from the checked-in seed if you do not have `strict` yet (`Compiler\Bootstrap.cmd` on Windows, `sh Compiler/bootstrap.sh` on Linux/macOS), then run or test any file:

```sh
strict Examples/Sum.strict 5 10 20
strict test Number.strict unit
strict check Examples
```

See [Language.md](Language.md) for syntax, rules, and examples, and [Development.md](Development.md) for the full CLI, testing, build pipeline, and history.
