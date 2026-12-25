#!/bin/sh
# Builds a seed compiler from Bootstrap.mlir without any Strict binary, with it strict in the Strict folder and with that one itself
# Needs mlir-opt, mlir-translate and clang
# The seed has no GPU code, so its compiler runs on the CPU
set -e
cd "$(dirname "$0")"
# every finished step prints the time since the line before, like 12s: Lowered the seed's MLIR, together they are the total in the
# last line. STRICT_SPENT has the tenths of a second strict build has already told (SelfTarget.Seed)
begun=$(($(date +%s) - ${STRICT_SPENT:-0} / 10))
told=$((${STRICT_SPENT:-0} / 10))
# a strict that does not even answer its version is not worth keeping, the new one takes its place
if [ -e ../strict ] && ! ../strict version >/dev/null 2>&1; then
	mv -f ../strict ../strict.broken
	echo "strict does not start, it is now strict.broken"
fi
echo "Building strict from the seed Bootstrap.mlir in three steps: the seed compiler, with it a first strict, with that one strict. No tests run, it takes 2 to 15 minutes."
done_step() {
	passed=$(($(date +%s) - begun))
	[ -n "$STRICT_PART" ] || printf '%02ds: %s\n' $((passed - told)) "$1"
	told=$passed
}
# the two builds write into a log, only a failed one shows it
stopped() {
	cat obj/Seed.log
	echo "The bootstrap failed"
	exit 1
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
	curl -fsSL https://github.com/llvm/llvm-project/releases/download/llvmorg-23.1.3/$llvm.tar.xz | XZ_OPT=-T0 tar -xJ --occurrence -C ../Tools $bin/clang $bin/clang-23 $bin/mlir-opt $bin/mlir-translate $bin/llvm-split $bin/opt $bin/llc $bin/lld $bin/ld.lld $bin/clang-offload-bundler $bin/amdgpu-arch $llvm/lib/clang/23/include
fi
if [ $platform = MacOS ] && ! command -v mlir-opt >/dev/null; then
	mamba=../Tools/micromamba
	conda=64
	[ "$architecture" = Arm64 ] && conda=arm64
	mkdir -p "$mamba"
	curl -fsSL "https://micro.mamba.pm/api/micromamba/osx-$conda/latest" | tar -xj -C "$mamba" bin/micromamba
	MAMBA_ROOT_PREFIX="$mamba" "$mamba/bin/micromamba" create -y -q -p ../Tools/LLVM-23.1.3-MacOS -c conda-forge clang=23.1.3 mlir=23.1.3 llvm-tools=23.1.3
fi
{ cat Bootstrap.mlir NativeRuntime.mlir; echo; [ "$platform" = Linux ] && cat NativeRuntimePosix.mlir && echo; [ "$platform" = MacOS ] && cat NativeRuntimeDarwin.mlir && echo; cat NativeRuntime$platform.mlir; echo; [ -n "$architecture" ] && cat NativeRuntime$architecture.mlir && echo; [ "$architecture" = Arm64 ] && cat NativeRuntimeDirectories.mlir && echo; [ "$architecture" = X64 ] && cat NativeRuntimeMacOSX64.mlir && echo; echo "}"; } > NativeCompiler.$platform.mlir
passes="--symbol-dce --convert-scf-to-cf --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts"
# bytecode between the two tools is written and read 5 s faster than text
mlir-opt NativeCompiler.$platform.mlir --verify-each=false $passes --emit-bytecode -o NativeCompiler.$platform.mlirbc
done_step "Lowered the seed's MLIR"
mlir-translate --mlir-to-llvmir NativeCompiler.$platform.mlirbc -o NativeCompiler.$platform.ll
done_step "Translated to LLVM IR"
# one clang on the whole module takes 100 s on one core, 8 parts 34 s one after another and 5 s side by side
# the tools strict itself installs on Linux are without llvm-split, the module is one part then
if command -v llvm-split >/dev/null; then
	llvm-split -j 8 -o NativeCompiler.$platform.part NativeCompiler.$platform.ll
else
	cp NativeCompiler.$platform.ll NativeCompiler.$platform.part0
fi
cflags="-O1 -march=native -Wno-override-module"
[ "$architecture" = Arm64 ] && cflags="-O1 -Wno-override-module"
[ "$platform" = MacOS ] && cflags="$cflags -mmacosx-version-min=11.0"
compiling=
for part in NativeCompiler.$platform.part?; do
	clang -c -x ir "$part" -o "$part.o" $cflags &
	compiling="$compiling $!"
done
for process in $compiling; do wait $process; done
clang NativeCompiler.$platform.part?.o ../Networking/native/Socket.c Shipped/native/Included.c -I . -o NativeCompiler $cflags $linked
rm -f NativeCompiler.$platform.part* NativeCompiler.$platform.ll NativeCompiler.$platform.mlirbc NativeCompiler.$platform.mlir
done_step "Compiled the seed compiler"
cd ..
# an older compiler would keep the object of runtime files that have changed
rm -f Compiler/Shipped/native/*.o
# linux builds a release compiler: a long garbage collection warns instead of stopping
release=linux
if [ "$(uname)" = Darwin ]; then
	release=
fi
# a strict that is here stays until a new one starts and answers its version: the seed builds a stage beside it
seeded=strict.stageseed
mkdir -p obj
STRICT_STAGE=seed STRICT_GPU=0 ./Compiler/NativeCompiler build Compiler/Strict.strict . $release >obj/Seed.log 2>&1 || stopped
rm -f Compiler/NativeCompiler
# a seed from after the stages moved into obj writes its stage there, it runs from the root like an older seed's
if [ -x obj/$seeded ]; then mv -f obj/$seeded $seeded; fi
if [ ! -x $seeded ]; then echo "$seeded not found"; exit 1; fi
done_step "Built a first strict with the seed compiler"
# the seed compiler is old and builds without GPU code, the new strict builds itself fully
# every cache is cold after the seed, the build may take longer than the usual limit
STRICT_SERVER=0 STRICT_DEADLINE=0 ./$seeded build Compiler/Strict.strict >obj/Seed.log 2>&1 || stopped
./$seeded stop >/dev/null 2>&1 || true
rm -f $seeded
if [ -e strict.new ]; then echo "The sources are not as pushed, so strict stays. The new one is strict.new, strict build full checks and installs it."; fi
if [ ! -x strict ]; then echo "strict not found"; exit 1; fi
done_step "Built strict with the first strict"
[ -n "$STRICT_PART" ] || printf 'Total: %ds, strict built\n' $told
