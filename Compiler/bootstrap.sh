#!/bin/sh
# Builds a seed compiler from Bootstrap.mlir without any Strict binary, with it strict in the Strict folder and with that one itself
# Needs mlir-opt, mlir-translate and clang
# The seed has no GPU code, so its compiler runs on the CPU
set -e
cd "$(dirname "$0")"
# every step prints how long it took when it is done, like 12.0s: Step 1 of 5, and the total at the end
begun=$(date +%s)
running=
step() {
	[ -z "$running" ] || printf '%02d.0s: Step %s of 5\n' $(($(date +%s) - running_since)) "$running"
	running=$1
	running_since=$(date +%s)
	[ -z "$1" ] || echo "Step $1 of 5: $2"
}
# the install checks run strict by name, it is on the PATH (README)
PATH="$(cd .. && pwd):$PATH"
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
	curl -fsSL https://github.com/llvm/llvm-project/releases/download/llvmorg-23.1.3/$llvm.tar.xz | tar -xJ --occurrence -C ../Tools $bin/clang $bin/clang-23 $bin/mlir-opt $bin/mlir-translate $bin/llvm-split $bin/opt $bin/llc $bin/lld $bin/ld.lld $bin/clang-offload-bundler $bin/amdgpu-arch $llvm/lib/clang/23/include
fi
{ cat Bootstrap.mlir NativeRuntime.mlir; echo; [ "$platform" = Linux ] && cat NativeRuntimePosix.mlir && echo; [ "$platform" = MacOS ] && cat NativeRuntimeDarwin.mlir && echo; cat NativeRuntime$platform.mlir; echo; [ -n "$architecture" ] && cat NativeRuntime$architecture.mlir && echo; [ "$architecture" = Arm64 ] && cat NativeRuntimeDirectories.mlir && echo; [ "$architecture" = X64 ] && cat NativeRuntimeMacOSX64.mlir && echo; echo "}"; } > NativeCompiler.$platform.mlir
passes="--symbol-dce --convert-scf-to-cf --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts"
step 1 "lowering the seed's MLIR (about 15 s)"
mlir-opt NativeCompiler.$platform.mlir $passes -o NativeCompiler.$platform.llvm.mlir
step 2 "translating to LLVM IR (about 10 s)"
mlir-translate --mlir-to-llvmir NativeCompiler.$platform.llvm.mlir -o NativeCompiler.$platform.ll
step 3 "compiling the seed compiler in 8 parts side by side (about 10 s)"
# one clang on the whole module takes 100 s on one core, 8 parts 34 s one after another and 5 s side by side
llvm-split -j 8 -o NativeCompiler.$platform.part NativeCompiler.$platform.ll
compiling=
for part in 0 1 2 3 4 5 6 7; do
	clang -c -x ir NativeCompiler.$platform.part$part -o NativeCompiler.$platform.part$part.o -O1 -march=native -Wno-override-module &
	compiling="$compiling $!"
done
for process in $compiling; do wait $process; done
clang NativeCompiler.$platform.part?.o ../Networking/native/Socket.c -I . -o NativeCompiler -O1 -march=native -Wno-override-module $linked
rm -f NativeCompiler.$platform.part*
cd ..
# linux builds a release compiler: a long garbage collection warns instead of stopping
release=linux
if [ "$(uname)" = Darwin ]; then
	release=
fi
# a strict that is here stays until a new one is built: the seed builds a stage beside it.
# A first bootstrap has nothing to keep, its second stage is the proof and the install checks are skipped
stage=
bootstrap=1
[ -x strict ] && stage=seed && bootstrap=
seeded=strict${stage:+.stage$stage}
step 4 "the seed builds $seeded, each phase prints a line when it is done (2 to 4 minutes)"
STRICT_STAGE=$stage STRICT_GPU=0 ./Compiler/NativeCompiler build Compiler/Strict.strict . $release
rm -f Compiler/NativeCompiler Compiler/NativeCompiler.$platform.ll Compiler/NativeCompiler.$platform.llvm.mlir Compiler/NativeCompiler.$platform.mlir
# the seed compiler is old and builds without GPU code, the new strict builds itself fully
step 5 "$seeded builds strict with GPU code, then a second stage (3 to 6 minutes)"
STRICT_BOOTSTRAP=$bootstrap ./$seeded build strict
if [ -n "$stage" ]; then ./$seeded stop >/dev/null 2>&1 || true; rm -f $seeded; fi
step
printf '%02d.0s total: Built %s/strict\n' $(($(date +%s) - begun)) "$(pwd)"
