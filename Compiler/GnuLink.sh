#!/bin/sh
# Links the Windows GNU fallback on a Linux MinGW sysroot: the clang wrapper's rewrites,
# every external symbol the runtimes name, and (when mlir-opt is installed) the seed compiler.
set -e
cd "$(dirname "$0")/.."
root=$PWD
sysroot=${MINGW_SYSROOT:-/usr/x86_64-w64-mingw32}
gcc_lib=${MINGW_GCC_LIB:-}
if [ -z "$gcc_lib" ]; then
	for dir in /usr/lib/gcc/x86_64-w64-mingw32/*-posix /usr/lib/gcc/x86_64-w64-mingw32/*; do
		if [ -f "$dir/libgcc.a" ]; then
			gcc_lib=$dir
			break
		fi
	done
fi
work=${TMPDIR:-/tmp}/strict-gnu-link
mkdir -p "$work"
if ! [ -f "$sysroot/lib/libucrt.a" ]; then
	echo "MinGW sysroot is missing ($sysroot/lib/libucrt.a). Install g++-mingw-w64-x86-64." >&2
	exit 1
fi
if ! [ -x "$gcc_lib/libgcc.a" ] && ! [ -f "$gcc_lib/libgcc.a" ]; then
	echo "MinGW libgcc is missing ($gcc_lib)." >&2
	exit 1
fi
clang=${CLANG:-clang}
lld_flag="-fuse-ld=lld"
link_flags="--target=x86_64-w64-windows-gnu --sysroot=$sysroot -L$gcc_lib $lld_flag -Wl,--no-insert-timestamp -Wl,--stack,67108864 -static-libgcc -lws2_32 -Wno-override-module"

echo "Wrapper rewrites MSVC flags and drops linker metadata"
cat > "$work/echo-clang" << 'EOF'
#!/bin/sh
printf '%s\n' "$@" > "$STRICT_GNU_ARGS"
exit 0
EOF
chmod +x "$work/echo-clang"
cc -DREAL="\"$work/echo-clang\"" -o "$work/wrapper" Compiler/WindowsClang.c
cat > "$work/seed.ll" << 'EOF'
target triple = "x86_64-w64-windows-gnu"
declare i32 @snprintf(ptr, i64, ptr, ...)
define i32 @main() {
  %n = call i32 (ptr, i64, ptr, ...) @snprintf(ptr null, i64 0, ptr null)
  ret i32 %n
}
!llvm.linker.options = !{!0}
!llvm.dependent-libraries = !{!1}
!0 = !{!"/DEFAULTLIB:legacy_stdio_definitions.lib"}
!1 = !{!"oldnames"}
EOF
STRICT_GNU_ARGS="$work/args.txt" "$work/wrapper" "$work/seed.ll" -Wl,-Brepro -Wl,/STACK:67108864 -Wl,clang_rt.builtins-x86_64.lib -Wl,/DEFAULTLIB:legacy_stdio_definitions.lib --gcc-toolchain=C:/msys64/ucrt64 -o "$work/out.exe"
grep -q -- '--target=x86_64-w64-windows-gnu' "$work/args.txt"
grep -q -- '--sysroot=C:/msys64/ucrt64' "$work/args.txt"
grep -q -- '--no-insert-timestamp' "$work/args.txt"
grep -q -- '--stack,67108864' "$work/args.txt"
grep -q -- '-static-libgcc' "$work/args.txt"
if grep -E 'gcc-toolchain|legacy_stdio|clang_rt.builtins|DEFAULTLIB|-Brepro|/STACK' "$work/args.txt"; then
	echo "wrapper kept an MSVC flag" >&2
	exit 1
fi
filtered=$(grep '\.nolink\.ll$' "$work/args.txt")
if grep -E 'llvm\.linker\.options|llvm\.dependent-libraries' "$filtered"; then
	echo "wrapper left MSVC linker metadata in $filtered" >&2
	exit 1
fi
echo "  wrapper ok ($filtered)"

echo "External runtime symbols and Socket.c against the MinGW sysroot"
python3 - << PY
import re, pathlib
root = pathlib.Path("$root")
names = []
seen = set()
for path in (root/"Compiler/NativeRuntime.mlir", root/"Compiler/NativeRuntimeWindows.mlir", root/"Compiler/Bootstrap.mlir"):
    for line in path.read_text(errors="replace").splitlines():
        match = re.match(r'\s*llvm\.func @([A-Za-z_][A-Za-z0-9_]*)\b', line)
        if not match or line.rstrip().endswith("{"):
            continue
        name = match.group(1)
        if name not in seen:
            seen.add(name)
            names.append(name)
decls = "\n".join(f"void {name}(void);" for name in names)
uses = "\n".join(f"\tif ((void *){name} == 0) return 1;" for name in names)
path = pathlib.Path("$work/symbols.c")
path.write_text(decls + "\nint main(void) {\n" + uses + "\n\treturn 0;\n}\n")
print(f"  {len(names)} symbols")
PY
"$clang" -c --target=x86_64-w64-windows-gnu --sysroot="$sysroot" -O2 -I Compiler Networking/native/Socket.c -o "$work/Socket.o"
"$clang" -w $link_flags "$work/symbols.c" "$work/Socket.o" -o "$work/symbols.exe"
echo "  symbols linked"

echo "Metadata that the GNU link must not see"
cat > "$work/meta.ll" << 'EOF'
target triple = "x86_64-w64-windows-gnu"
declare i32 @snprintf(ptr, i64, ptr, ...)
define i32 @main() {
  %n = call i32 (ptr, i64, ptr, ...) @snprintf(ptr null, i64 0, ptr null)
  ret i32 %n
}
!llvm.linker.options = !{!0, !1, !2}
!0 = !{!"/DEFAULTLIB:legacy_stdio_definitions.lib"}
!1 = !{!"/DEFAULTLIB:oldnames.lib"}
!2 = !{!"/DEFAULTLIB:libcmt.lib"}
EOF
if "$clang" $link_flags "$work/meta.ll" -o "$work/meta.exe" >"$work/meta.log" 2>&1; then
	echo "unfiltered metadata linked, which means this sysroot grew the MSVC libs; the strip is still required on ucrt64" >&2
	cat "$work/meta.log" >&2
	exit 1
fi
grep -q 'liblegacy_stdio_definitions.a' "$work/meta.log"
grep -q 'liboldnames.a' "$work/meta.log"
grep -q 'liblibcmt.a' "$work/meta.log"
grep -v -E '!llvm.linker.options|!llvm.dependent-libraries' "$work/meta.ll" > "$work/meta-stripped.ll"
"$clang" $link_flags "$work/meta-stripped.ll" -o "$work/meta-stripped.exe"
echo "  stripped metadata linked; the unfiltered IR still asks for the three missing libs"

if ! command -v mlir-opt >/dev/null 2>&1 || ! command -v mlir-translate >/dev/null 2>&1; then
	echo "mlir-opt is not on PATH, so the seed itself was not lowered"
	exit 0
fi
passes="--symbol-dce --convert-scf-to-cf --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts"
real_clang=$(command -v "$clang")
cc -DREAL="\"$real_clang\"" -DSYSROOT="\"$sysroot\"" -o "$work/link-wrapper" Compiler/WindowsClang.c

# The runtime is not a closed module (it calls the compiler and the compiler calls it).
# These two programs are the link the seed's two self-builds do: the first still has the
# MSVC metadata line, the second has already dropped it. Both call snprintf.
body='  llvm.func @snprintf(!llvm.ptr, i64, !llvm.ptr, ...) -> i32
  func.func @main() -> i32 {
    %null = llvm.mlir.zero : !llvm.ptr
    %zero = arith.constant 0 : i64
    %n = llvm.call @snprintf(%null, %zero, %null) vararg(!llvm.func<i32 (ptr, i64, ptr, ...)>) : (!llvm.ptr, i64, !llvm.ptr) -> i32
    return %n : i32
  }'
echo "First strict.exe build: the seed still emits the MSVC metadata, the wrapper drops it"
{
	echo "module {"
	grep '^  llvm.linker_options' Compiler/NativeRuntimeWindows.mlir
	printf '%s\n' "$body"
	echo "}"
} > "$work/with-metadata.mlir"
mlir-opt "$work/with-metadata.mlir" $passes -o "$work/with-metadata.llvm.mlir"
mlir-translate --mlir-to-llvmir "$work/with-metadata.llvm.mlir" -o "$work/with-metadata.ll"
grep -q '^!llvm.linker.options' "$work/with-metadata.ll"
# the seed's clang line has the old MSVC spellings and no --target; the wrapper supplies the GNU ones
"$work/link-wrapper" "$work/with-metadata.ll" Networking/native/Socket.c -I Compiler -lws2_32 -o "$work/first.exe" -O3 -march=native -Wno-override-module -L"$gcc_lib" -Wl,-Brepro -Wl,/STACK:67108864 -Wl,clang_rt.builtins-x86_64.lib
test -f "$work/with-metadata.ll.nolink.ll"
if grep -E '^!llvm.linker.options|^!llvm.dependent-libraries' "$work/with-metadata.ll.nolink.ll"; then
	echo "wrapper left metadata in the first build" >&2
	exit 1
fi
echo "  first build linked through the wrapper"

echo "Second strict.exe build: the new compiler drops the line before lowering"
{
	echo "module {"
	printf '%s\n' "$body"
	echo "}"
} > "$work/without-metadata.mlir"
mlir-opt "$work/without-metadata.mlir" $passes -o "$work/without-metadata.llvm.mlir"
mlir-translate --mlir-to-llvmir "$work/without-metadata.llvm.mlir" -o "$work/without-metadata.ll"
if grep -n '^!llvm.linker.options\|^!llvm.dependent-libraries' "$work/without-metadata.ll"; then
	echo "stripped module still lowered to MSVC linker metadata" >&2
	exit 1
fi
# Toolchain.strict / WindowsLink on the GNU path: no wrapper, no MSVC flags
"$clang" $link_flags -O3 "$work/without-metadata.ll" "$work/Socket.o" -o "$work/second.exe"
echo "  second build linked with the GNU flags and no wrapper"

if [ "${GNU_FULL:-1}" != 1 ]; then
	echo "GNU_FULL=0, so the seed compiler itself was not lowered"
	exit 0
fi
echo "Lowering the seed the way Bootstrap.cmd does"
# Bootstrap.mlir opens the module and declares what the seed has. The GNU concat drops the one MSVC linker line, then closes it.
# The values of the runtime must be visible to the parts of the seed in Compiler/Bootstrap
{
	cat Compiler/Bootstrap.mlir
	echo
	cat Compiler/NativeRuntime.mlir
	echo
	grep -v '^  llvm.linker_options' Compiler/NativeRuntimeWindows.mlir
	echo
	echo "}"
} | sed 's/^  llvm.mlir.global internal /  llvm.mlir.global /' > "$work/NativeCompiler.mlir"
mlir-opt "$work/NativeCompiler.mlir" ${passes#--symbol-dce } -o "$work/NativeCompiler.llvm.mlir"
mlir-translate --mlir-to-llvmir "$work/NativeCompiler.llvm.mlir" -o "$work/NativeCompiler.ll"
if grep -n '^!llvm.linker.options\|^!llvm.dependent-libraries' "$work/NativeCompiler.ll"; then
	echo "lowered seed still has MSVC linker metadata" >&2
	exit 1
fi
echo "Linking the seed through the wrapper, with the GNU flags Bootstrap.cmd passes"
"$work/link-wrapper" "$work/NativeCompiler.ll" Compiler/Bootstrap/*.ll Networking/native/Socket.c Compiler/Shipped/native/Included.c -I Compiler -lws2_32 -o "$work/NativeCompiler.exe" -O1 -march=native -Wno-override-module -L"$gcc_lib" --target=x86_64-w64-windows-gnu --sysroot="$sysroot" -fuse-ld=lld -Wl,--no-insert-timestamp -Wl,--stack,67108864 -static-libgcc
if [ -f "$work/NativeCompiler.ll.nolink.ll" ]; then
	echo "wrapper rewrote a seed that should already have been clean" >&2
	exit 1
fi
echo "  GNU seed link succeeded: $work/NativeCompiler.exe"
