#!/bin/sh
# Builds a seed compiler from the folder Bootstrap without any Strict binary, with it strict in the Strict folder and with that one itself
# Needs mlir-opt, mlir-translate and clang
# The seed has no GPU code, so its compiler runs on the CPU
set -e
cd "$(dirname "$0")"
# every finished step prints the time since the line before, like 12s: Lowered the runtime, together they are the total in the
# last line. STRICT_SPENT has the tenths of a second strict build has already told (SelfTarget.Seed)
begun=$(($(date +%s) - ${STRICT_SPENT:-0} / 10))
told=$((${STRICT_SPENT:-0} / 10))
# a strict that does not even answer its version is not worth keeping, the new one takes its place
if [ -e ../strict ] && ! ../strict version >/dev/null 2>&1; then
	mv -f ../strict ../strict.broken
	echo "strict does not start, it is now strict.broken"
fi
echo "Building strict from the seed in Compiler/Bootstrap in three steps: the seed compiler, with it a first strict, with that one strict. No tests run, it takes about 1 minute."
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
# a fresh Linux or Mac gets LLVM in Tools, every download is compared with its SHA-256 before anything of it is unpacked. On Linux
# clang links with the system C library (build-essential)
# a plain computer is told in one line what to install, before anything is downloaded
needs() {
	echo "Strict needs $1 first: $2"
	exit 1
}
# links <compiler>: whether it finds the C library and a linker
links() {
	probe=$(mktemp -d)
	printf '#include <stdio.h>\nint main(void) { return 0; }\n' >"$probe/probe.c"
	linking=1
	command -v "$1" >/dev/null && "$1" "$probe/probe.c" -o "$probe/probe" -lm -lpthread >/dev/null 2>&1 && linking=0
	rm -rf "$probe"
	return $linking
}
if [ $platform = MacOS ]; then
	xcode-select -p >/dev/null 2>&1 || needs "the command line tools of Apple" "xcode-select --install"
else
	lacking=
	command -v mlir-opt >/dev/null || { command -v curl >/dev/null && command -v xz >/dev/null; } || lacking=1
	links clang || links cc || links gcc || lacking=1
	if [ -n "$lacking" ]; then
		installing="apt-get install build-essential curl ca-certificates xz-utils"
		command -v dnf >/dev/null && installing="dnf install gcc glibc-devel curl tar xz"
		command -v pacman >/dev/null && installing="pacman -S base-devel curl xz"
		command -v zypper >/dev/null && installing="zypper install gcc glibc-devel curl tar xz"
		needs "a C library with a linker, curl and xz" "sudo $installing"
	fi
fi
command -v mlir-opt >/dev/null || sh Tools.sh "$(cd .. && pwd)"
# sh remembers where it found clang above, from now on the one in Tools comes first
hash -r
# the seed is LLVM code already, only the runtime of the current sources is lowered. Bootstrap.mlir declares for it what the seed
# has. The seed uses values of the runtime, they must be visible to its parts
{ cat Bootstrap.mlir NativeRuntime.mlir; echo; [ "$platform" = Linux ] && cat NativeRuntimePosix.mlir && echo; [ "$platform" = MacOS ] && cat NativeRuntimeDarwin.mlir && echo; cat NativeRuntime$platform.mlir; echo; [ -n "$architecture" ] && cat NativeRuntime$architecture.mlir && echo; [ "$architecture" = Arm64 ] && cat NativeRuntimeDirectories.mlir && echo; [ "$architecture" = X64 ] && cat NativeRuntimeMacOSX64.mlir && echo; echo "}"; } | sed "s/^  llvm.mlir.global internal /  llvm.mlir.global /" > NativeCompiler.$platform.mlir
passes="--convert-scf-to-cf --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts"
mlir-opt NativeCompiler.$platform.mlir --verify-each=false $passes --emit-bytecode -o NativeCompiler.$platform.mlirbc
mlir-translate --mlir-to-llvmir NativeCompiler.$platform.mlirbc -o NativeCompiler.$platform.part0
done_step "Lowered the runtime"
cflags="-O1 -march=native -Wno-override-module"
[ "$architecture" = Arm64 ] && cflags="-O1 -Wno-override-module"
[ "$platform" = MacOS ] && cflags="$cflags -mmacosx-version-min=11.0"
# part 0 is the runtime, 1 to 8 are the seed
compiling=
for part in 0 1 2 3 4 5 6 7 8; do
	source=Bootstrap/$part.ll
	[ $part = 0 ] && source=NativeCompiler.$platform.part0
	clang -c -x ir "$source" -o "NativeCompiler.$platform.part$part.o" $cflags &
	compiling="$compiling $!"
done
for process in $compiling; do wait $process; done
clang NativeCompiler.$platform.part?.o ../Networking/native/Socket.c Shipped/native/Included.c -I . -o NativeCompiler $cflags $linked
rm -f NativeCompiler.$platform.part* NativeCompiler.$platform.mlirbc NativeCompiler.$platform.mlir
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
# one that an earlier build left would be told below as the new one
rm -f strict.new
STRICT_SERVER=0 STRICT_DEADLINE=0 ./$seeded build Compiler/Strict.strict >obj/Seed.log 2>&1 || stopped
./$seeded stop >/dev/null 2>&1 || true
rm -f $seeded
if [ -e strict.new ]; then echo "The sources are not as pushed, so strict stays. The new one is strict.new, strict build full checks and installs it."; fi
if [ ! -x strict ]; then echo "strict not found"; exit 1; fi
done_step "Built strict with the first strict"
[ -n "$STRICT_PART" ] || printf 'Total: %ds, strict built\n' $told
