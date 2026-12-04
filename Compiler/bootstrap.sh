#!/bin/sh
# Builds a seed compiler from Bootstrap.mlir without any Strict binary, with it strict in the Strict folder and with that one itself
# Needs mlir-opt, mlir-translate and clang
# The seed has no GPU code, so its compiler runs on the CPU
set -e
cd "$(dirname "$0")"
# an old strict server would answer the new strict
[ -x ../strict ] && ../strict stop >/dev/null 2>&1 || true
platform=Linux
linked="-lm -lpthread"
[ "$(uname)" = Darwin ] && platform=MacOS && linked="$linked -Wl,-stack_size,0x4000000"
architecture=""
[ $platform = MacOS ] && architecture=X64 && [ "$(uname -m)" = arm64 ] && architecture=Arm64
PATH="$(cd .. && pwd)/Tools/LLVM-23.1.3-Linux-X64/bin:$(cd .. && pwd)/Tools/LLVM-23.1.3-MacOS/bin:$PATH"
# a fresh Linux gets the LLVM release of Toolchain.LinuxLines in Tools, clang links with the system C library (build-essential)
if [ $platform = Linux ] && ! command -v mlir-opt >/dev/null; then
	llvm=LLVM-23.1.3-Linux-X64
	bin=$llvm/bin
	mkdir -p ../Tools
	curl -fsSL https://github.com/llvm/llvm-project/releases/download/llvmorg-23.1.3/$llvm.tar.xz | tar -xJ --occurrence -C ../Tools $bin/clang $bin/clang-23 $bin/mlir-opt $bin/mlir-translate $bin/opt $bin/llc $bin/lld $bin/ld.lld $bin/clang-offload-bundler $bin/amdgpu-arch $llvm/lib/clang/23/include
fi
{ cat Bootstrap.mlir NativeRuntime.mlir; echo; [ "$platform" = Linux ] && cat NativeRuntimePosix.mlir && echo; [ "$platform" = MacOS ] && cat NativeRuntimeDarwin.mlir && echo; cat NativeRuntime$platform.mlir; echo; [ -n "$architecture" ] && cat NativeRuntime$architecture.mlir && echo; [ "$architecture" = Arm64 ] && cat NativeRuntimeDirectories.mlir && echo; [ "$architecture" = X64 ] && cat NativeRuntimeMacOSX64.mlir && echo; echo "}"; } > NativeCompiler.$platform.mlir
passes="--symbol-dce --convert-scf-to-cf --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts"
mlir-opt NativeCompiler.$platform.mlir $passes -o NativeCompiler.$platform.llvm.mlir
mlir-translate --mlir-to-llvmir NativeCompiler.$platform.llvm.mlir -o NativeCompiler.$platform.ll
clang NativeCompiler.$platform.ll ../Networking/native/Socket.c -I . -o NativeCompiler -O3 -march=native -Wno-override-module $linked
cd ..
# linux builds a release compiler: a long garbage collection warns instead of stopping
release=linux
if [ "$(uname)" = Darwin ]; then
	release=
fi
STRICT_GPU=0 ./Compiler/NativeCompiler build Compiler/Strict.strict . $release
# a seed older than Compiler/Strict.strict puts strict next to it
[ -f Compiler/strict ] && mv -f Compiler/strict strict
rm -f Compiler/NativeCompiler Compiler/NativeCompiler.$platform.ll Compiler/NativeCompiler.$platform.llvm.mlir Compiler/NativeCompiler.$platform.mlir
# the seed compiler is old and builds without GPU code, the new strict builds itself fully
./strict build strict
echo "Built $(pwd)/strict"
