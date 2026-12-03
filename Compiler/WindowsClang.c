/* Puts msys2 ucrt64 clang in front of the seed compiler.
   Bootstrap.mlir still asks for the MSVC link spellings (-Wl,-Brepro, -Wl,/STACK,
   -Wl,clang_rt.builtins-x86_64.lib, -Wl,/mllvm:, -Wl,/opt:lldltojobs). The ucrt64 clang
   builds this wrapper; it rewrites those and execs C:\msys64\ucrt64\bin\clang.exe. A later strict.exe
   from Toolchain.strict already passes the GNU flags, which are left as they are. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define REAL "C:\\msys64\\ucrt64\\bin\\clang.exe"

static int begins(const char *text, const char *prefix)
{
	return strncmp(text, prefix, strlen(prefix)) == 0;
}

static char *joined(const char *prefix, const char *rest)
{
	size_t length = strlen(prefix) + strlen(rest) + 1;
	char *text = malloc(length);
	if (text)
		snprintf(text, length, "%s%s", prefix, rest);
	return text;
}

static char *rewritten(const char *arg, int *drop)
{
	*drop = 0;
	if (strcmp(arg, "-Wl,-Brepro") == 0)
		return strdup("-Wl,--no-insert-timestamp");
	if (strcmp(arg, "-Wl,clang_rt.builtins-x86_64.lib") == 0) {
		*drop = 1;
		return NULL;
	}
	if (begins(arg, "-Wl,/STACK:"))
		return joined("-Wl,--stack,", arg + strlen("-Wl,/STACK:"));
	if (strcmp(arg, "-Wl,/opt:lldltojobs=all") == 0)
		return strdup("-Wl,--thinlto-jobs=all");
	if (begins(arg, "-Wl,/mllvm:"))
		return joined("-Wl,-mllvm=", arg + strlen("-Wl,/mllvm:"));
	if (begins(arg, "-Wl,/lldltocachepolicy:"))
		return joined("-Wl,--thinlto-cache-policy=", arg + strlen("-Wl,/lldltocachepolicy:"));
	if (begins(arg, "-Wl,/lldltocache:"))
		return joined("-Wl,--thinlto-cache-dir=", arg + strlen("-Wl,/lldltocache:"));
	if (begins(arg, "/lldltocache:"))
		return joined("--thinlto-cache-dir=", arg + strlen("/lldltocache:"));
	return strdup(arg);
}

int main(int argc, char **argv)
{
	char **out = malloc((size_t)(argc + 8) * sizeof(char *));
	int count = 0;
	int index;
	int has_target = 0;
	int has_static = 0;
	if (!out)
		return 127;
	out[count++] = REAL;
	for (index = 1; index < argc; index++) {
		int drop = 0;
		char *arg = rewritten(argv[index], &drop);
		if (drop || !arg)
			continue;
		if (begins(arg, "--target="))
			has_target = 1;
		if (strcmp(arg, "-static-libgcc") == 0)
			has_static = 1;
		out[count++] = arg;
	}
	if (!has_target) {
		memmove(out + 3, out + 1, (size_t)(count - 1) * sizeof(char *));
		out[1] = "--target=x86_64-w64-windows-gnu";
		out[2] = "--sysroot=C:/msys64/ucrt64";
		count += 2;
		out[count++] = "--gcc-toolchain=C:/msys64/ucrt64";
	}
	if (!has_static) {
		out[count++] = "-static-libgcc";
		out[count++] = "-Wl,-Bstatic";
		out[count++] = "-lpthread";
		out[count++] = "-Wl,-Bdynamic";
	}
	out[count] = NULL;
	execv(REAL, out);
	fprintf(stderr, "cannot run %s\n", REAL);
	return 127;
}
