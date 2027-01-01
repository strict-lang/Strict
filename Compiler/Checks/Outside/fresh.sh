#!/bin/sh
# What a new user does, on a computer that has nothing of Strict: clone, bootstrap, a first program, a check, the bootstrap again.
# sh fresh.sh <new folder> [address to clone from] [branch]. The folder gets Strict and a folder Hello, it must not exist yet.
# .github/workflows/fresh.yml runs it every week. A failed step ends it with the name of the step and its last lines
home=$1
source=${2:-https://github.com/strict-lang/Strict}
branch=${3:-master}
[ -n "$home" ] && [ ! -e "$home" ] || { echo "sh fresh.sh <new folder> [address] [branch], the folder must not exist yet"; exit 1; }
mkdir -p "$home" || exit 1
home=$(cd "$home" && pwd)
log=$home/step.log
windows=
case "$(uname)" in MINGW* | MSYS*) windows=1 ;; esac
tell() {
	tail -n 15 "$log"
	echo "FAILED: $1"
	[ -z "$GITHUB_ACTIONS" ] || printf '::error title=%s::%s\n' "$1" "$(tail -n 15 "$log" | sed 's/%/%25/g' | tr -d '\r' | awk '{printf "%s%%0A", $0}')"
	exit 1
}
# step <name> <command...>: one line with the time, the output only of a failed one
step() {
	name=$1
	shift
	begun=$(date +%s)
	"$@" >"$log" 2>&1 </dev/null || tell "$name"
	echo "$(($(date +%s) - begun)) s: $name"
}
# says <text>: the step before must have printed it
says() {
	tr -d '\r' <"$log" | grep -qF -- "$1" || tell "$name, expected: $1"
}
# the way of the documentation: PowerShell on Windows, sh elsewhere
bootstrap() {
	if [ -n "$windows" ]; then
		powershell.exe -NoProfile -Command '& .\Compiler\Bootstrap.cmd; exit $LASTEXITCODE'
	else
		sh Compiler/bootstrap.sh
	fi
}
step "Clone Strict" git clone --quiet --depth 1 --branch "$branch" "$source" "$home/Strict"
cd "$home/Strict" || exit 1
# a plain Linux has no C library to link with: the bootstrap must say in one line what to install, that line is run here
if [ -n "$FRESH_BARE" ]; then
	bootstrap >"$log" 2>&1 </dev/null && { echo "expected to be told what is missing" >>"$log"; tell "Bootstrap without compilers"; }
	wanted=$(sed -n 's/.*: sudo \(apt-get install .*\)/\1/p' "$log")
	[ -n "$wanted" ] || tell "Bootstrap without compilers, no line that says what to install"
	echo "told: $wanted"
	step "Install what it told" sh -c "$wanted -y"
fi
step "Bootstrap" bootstrap
says "strict"
PATH="$home/Strict:$PATH"
export PATH
step "Version" strict version
step "Example of the documentation" strict Examples/Sum.strict 5 10 20
says "35"
mkdir "$home/Hello"
cd "$home/Hello" || exit 1
printf 'has logger\nconstant half = 21\nRun\n\tlogger.Log("Hello " + Twice(half))\nTwice(number Number) Number\n\tHello.Twice(2) is 4\n\tnumber * 2\n' >Hello.strict
step "Run a first program" strict run Hello.strict
says "Hello 42"
step "Build it" strict build Hello.strict
step "Start what was built" ./Hello
says "Hello 42"
step "Check its folder" strict check .
says "Validation issues: 0"
# a program with a C file and its own link flags: the library for the tests and the program are linked differently
mkdir -p "$home/Threads/native"
cd "$home/Threads" || exit 1
printf 'Count(wanted Number) Number\n' >Counter.strict
printf 'Counted Number slow\n\tThreads.Counted is 5\n\tCounter.Count(5)\nRun\n\tlogger.Log("A thread counted to " + Counted)\n' >Threads.strict
printf -- '-ffunction-sections -fdata-sections -Wl,/OPT:REF,/OPT:ICF -lbcrypt\n' >native/Windows.flags
cat >native/Counter.c <<'C'
#include "strict.h"

static void* count(void* wanted)
{
	static int counted;
	while (counted < *(int*)wanted)
		counted++;
	return &counted;
}

#if __has_include(<pthread.h>)
#include <pthread.h>
static void* counted_by_thread(int* wanted)
{
	pthread_t thread;
	void* counted = 0;
	return pthread_create(&thread, 0, count, wanted) == 0 && pthread_join(thread, &counted) == 0 ? counted : 0;
}
#else
#define counted_by_thread count
#endif

STRICT_EXPORT double Counter_Count(double self, double wanted)
{
	int number = (int)wanted;
	int* counted = counted_by_thread(&number);
	return counted ? *counted : strict_fail("NoThread");
}
C
step "Test a program with a C file" strict test Threads.strict
step "Run it" strict run Threads.strict
says "A thread counted to 5"
step "Build it" strict build Threads.strict
step "Start what was built" ./Threads
says "A thread counted to 5"
step "Build it for a release" strict build Threads.strict full
step "Check its folder" strict check .
says "Validation issues: 0"
strict stop >/dev/null 2>&1
cd "$home/Strict" || exit 1
step "Bootstrap again" bootstrap
step "Version after it" strict version
strict stop >/dev/null 2>&1
echo "A new user gets Strict, all steps passed"
