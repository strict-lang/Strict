# Strict

Strict compiles itself. The VM runs tests embedded in methods. The native compiler uses MLIR and LLVM.
Strict can run loops across CPU cores or on a GPU. It targets desktop, mobile and web applications.

```strict
has celsius Number
ToFahrenheit Number
	TemperatureConverter(100).ToFahrenheit is 212
	celsius * 1.8 + 32
```

The comparison at the start of ToFahrenheit tests the calculation on the next line.

[Watch the SCrunch demo](https://strict-lang.org/img/SCrunchDemo.mp4)

## Standard library

Base types such as Number, Text, List, Dictionary, File and Error are available everywhere.
Packages cover math, images, neural networks, machine learning, compression, JSON, XML, networking and regular expressions.

See the [language reference](Language.md), [setup and commands](Development.md#command-line),
[agent rules](AGENTS.md), [results](benchmarks.md), [speed work](performance.md),
[ideas](ideas.md) and [plan](plan.md).
