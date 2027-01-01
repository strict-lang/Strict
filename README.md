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

## Get Strict

1. `git clone https://github.com/strict-lang/Strict` and `cd Strict`
2. Windows: `Compiler\Bootstrap.cmd`. Linux and macOS: `sh Compiler/bootstrap.sh`. It downloads the tools it needs and builds `strict` in a few minutes.
3. Add the Strict folder to your PATH and open a new terminal, `strict version` answers.

Debian and Ubuntu without compilers first need `sudo apt-get install build-essential curl ca-certificates xz-utils`, a Mac `xcode-select --install`.
Save this in a new folder as Hello.strict, `strict Hello.strict` builds and runs it:

```strict
Run
	logger.Log("Hello Strict")
```

`strict build` is finished before its tests are: they run in the background, `strict test --last` shows their result, and a release such as `strict build Hello.strict windows` is refused while one is red.

## Standard library

Base types such as Number, Text, List, Dictionary, File and Error are available everywhere.
Packages cover math, images, neural networks, machine learning, compression, JSON, XML, networking and regular expressions.

See the [language reference](Language.md), [setup and commands](Development.md#command-line),
[agent rules](AGENTS.md), [results](benchmarks.md), [speed work](performance.md),
[ideas](ideas.md) and [plan](plan.md).
