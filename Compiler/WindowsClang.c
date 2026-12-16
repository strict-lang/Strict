/* Puts msys2 ucrt64 clang in front of the seed compiler.
   Bootstrap.mlir still asks for the MSVC link spellings (-Wl,-Brepro, -Wl,/STACK,
   -Wl,clang_rt.builtins-x86_64.lib, -Wl,/mllvm:, -Wl,/opt:lldltojobs) and the runtime
   carries /DEFAULTLIB:legacy_stdio_definitions.lib. The ucrt64 clang builds this wrapper;
   it rewrites those, drops MSVC default-lib metadata from any LLVM IR it is given, and
   runs C:\msys64\ucrt64\bin\clang.exe. A later strict.exe from Toolchain.strict already
   passes the GNU flags and omits that metadata, which are left as they are. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif
#ifndef REAL
#define REAL "C:\\msys64\\ucrt64\\bin\\clang.exe"
#endif
#ifndef SYSROOT
#define SYSROOT "C:/msys64/ucrt64"
#endif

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

static int drop_argument(const char *arg)
{
	return strstr(arg, "legacy_stdio_definitions") != NULL
		|| strstr(arg, "oldnames.lib") != NULL
		|| strstr(arg, "libcmt") != NULL
		|| strstr(arg, "clang_rt.builtins") != NULL
		|| strstr(arg, "/DEFAULTLIB:") != NULL
		|| begins(arg, "--gcc-toolchain=");
}

static char *lto_jobs(const char *jobs)
{
	const char *env = strcmp(jobs, "all") == 0 ? getenv("STRICT_THREADS") : NULL;
	if (env && *env && atoi(env) > 0)
		return joined("-Wl,--thinlto-jobs=", env);
	return joined("-Wl,--thinlto-jobs=", jobs);
}

static char *lto_dir(const char *prefix, const char *dir)
{
	const char *stage = strstr(dir, "/Strict.stage");
	if (stage && strstr(stage, ".linux") == NULL) {
		size_t keep = (size_t)(stage - dir) + strlen("/Strict");
		size_t total = strlen(prefix) + keep + strlen(".lto") + 1;
		char *text = malloc(total);
		if (text)
			snprintf(text, total, "%s%.*s.lto", prefix, (int)keep, dir);
		return text;
	}
	return joined(prefix, dir);
}

static char *lto_policy(const char *prefix, const char *policy)
{
	if (strcmp(policy, "prune_interval=0s:cache_size_bytes=64m") == 0)
		return joined(prefix, "prune_interval=0s:cache_size_bytes=256m");
	return joined(prefix, policy);
}

static char *rewritten(const char *arg, int *drop)
{
	*drop = 0;
	if (drop_argument(arg)) {
		*drop = 1;
		return NULL;
	}
	if (strcmp(arg, "-Wl,-Brepro") == 0)
		return strdup("-Wl,--no-insert-timestamp");
	if (begins(arg, "-Wl,/STACK:"))
		return joined("-Wl,--stack,", arg + strlen("-Wl,/STACK:"));
	if (begins(arg, "-Wl,/opt:lldltojobs="))
		return lto_jobs(arg + strlen("-Wl,/opt:lldltojobs="));
	if (begins(arg, "-Wl,--thinlto-jobs="))
		return lto_jobs(arg + strlen("-Wl,--thinlto-jobs="));
	if (begins(arg, "-Wl,/mllvm:"))
		return joined("-Wl,-mllvm=", arg + strlen("-Wl,/mllvm:"));
	if (begins(arg, "-Wl,/lldltocachepolicy:"))
		return lto_policy("-Wl,--thinlto-cache-policy=", arg + strlen("-Wl,/lldltocachepolicy:"));
	if (begins(arg, "-Wl,--thinlto-cache-policy="))
		return lto_policy("-Wl,--thinlto-cache-policy=", arg + strlen("-Wl,--thinlto-cache-policy="));
	if (begins(arg, "-Wl,/lldltocache:"))
		return lto_dir("-Wl,--thinlto-cache-dir=", arg + strlen("-Wl,/lldltocache:"));
	if (begins(arg, "/lldltocache:"))
		return lto_dir("--thinlto-cache-dir=", arg + strlen("/lldltocache:"));
	if (begins(arg, "--thinlto-cache-dir="))
		return lto_dir("--thinlto-cache-dir=", arg + strlen("--thinlto-cache-dir="));
	return strdup(arg);
}

static int is_linker_metadata(const char *line)
{
	while (*line == ' ' || *line == '\t')
		line++;
	return begins(line, "!llvm.linker.options") || begins(line, "!llvm.dependent-libraries");
}

/* One text line, without its newline. 1 = a line, 0 = end, -1 = out of memory. */
static int read_line(FILE *in, char **line, size_t *capacity, size_t *length)
{
	int byte;
	*length = 0;
	if (!*line) {
		*capacity = 4096;
		*line = malloc(*capacity);
		if (!*line)
			return -1;
	}
	while ((byte = fgetc(in)) != EOF) {
		if (*length + 1 >= *capacity) {
			size_t grown = *capacity * 2;
			char *next = realloc(*line, grown);
			if (!next)
				return -1;
			*line = next;
			*capacity = grown;
		}
		if (byte == '\n') {
			(*line)[*length] = 0;
			if (*length > 0 && (*line)[*length - 1] == '\r')
				(*line)[*length - 1] = 0;
			return 1;
		}
		(*line)[(*length)++] = (char)byte;
	}
	if (*length == 0)
		return 0;
	(*line)[*length] = 0;
	return 1;
}

/* MSVC /DEFAULTLIB metadata makes GNU ld.lld search for a lib*.a that MinGW does not ship.
   IR that carries those named metadata lines is rewritten beside the original. IR without
   them, and anything that is not text, is left alone (a clean seed file is not copied). */
static char *without_msvc_libs(const char *path)
{
	FILE *in = fopen(path, "rb");
	unsigned char probe[512];
	size_t probed;
	size_t index;
	char *line = NULL;
	size_t capacity = 0;
	size_t length = 0;
	int changed = 0;
	int read;
	char *out_path;
	FILE *out;
	if (!in)
		return NULL;
	probed = fread(probe, 1, sizeof probe, in);
	for (index = 0; index < probed; index++) {
		if (probe[index] == 0) {
			fclose(in);
			return NULL;
		}
	}
	rewind(in);
	while ((read = read_line(in, &line, &capacity, &length)) == 1) {
		if (is_linker_metadata(line))
			changed = 1;
	}
	if (read < 0 || !changed) {
		free(line);
		fclose(in);
		return NULL;
	}
	rewind(in);
	/* clang treats *.ll as LLVM IR and does not know a .nolink suffix */
	out_path = joined(path, ".nolink.ll");
	out = out_path ? fopen(out_path, "wb") : NULL;
	if (!out) {
		free(line);
		free(out_path);
		fclose(in);
		return NULL;
	}
	while ((read = read_line(in, &line, &capacity, &length)) == 1) {
		if (!is_linker_metadata(line))
			fprintf(out, "%s\n", line);
	}
	free(line);
	fclose(in);
	fclose(out);
	if (read < 0) {
		remove(out_path);
		free(out_path);
		return NULL;
	}
	return out_path;
}

#ifdef _WIN32
/* Windows has no real exec: execv starts clang and returns at once, so the caller (cmd) would go on
   before the link finished. _spawnv waits, but joins argv with blanks and quotes nothing. */
static char *quoted(const char *arg)
{
	char *text;
	char *end;
	size_t slashes = 0;
	if (*arg && !strpbrk(arg, " \t\""))
		return strdup(arg);
	text = malloc(strlen(arg) * 2 + 3);
	if (!text)
		return NULL;
	end = text;
	*end++ = '"';
	for (;; arg++) {
		if (*arg == '\\') {
			slashes++;
			continue;
		}
		if (*arg == '"' || !*arg)
			slashes *= 2;
		for (; slashes; slashes--)
			*end++ = '\\';
		if (!*arg)
			break;
		if (*arg == '"')
			*end++ = '\\';
		*end++ = *arg;
	}
	*end++ = '"';
	*end = 0;
	return text;
}
#endif

static char *prepared(const char *arg)
{
	char *stripped;
	if (arg[0] == '-' || arg[0] == 0)
		return NULL;
	stripped = without_msvc_libs(arg);
	return stripped;
}

int main(int argc, char **argv)
{
	char **out = malloc((size_t)(argc + 10) * sizeof(char *));
	int count = 0;
	int index;
	int has_target = 0;
	int has_static = 0;
	int is_compile = 0;
	int is_thin = 0;
	int is_stage = 0;
	int has_import = 0;
	if (!out)
		return 127;
	out[count++] = REAL;
	for (index = 1; index < argc; index++) {
		int drop = 0;
		char *arg = rewritten(argv[index], &drop);
		char *ir;
		if (drop || !arg)
			continue;
		ir = prepared(arg);
		if (ir) {
			free(arg);
			arg = ir;
		}
		if (begins(arg, "--target="))
			has_target = 1;
		if (strcmp(arg, "-static-libgcc") == 0)
			has_static = 1;
		if (strcmp(arg, "-c") == 0)
			is_compile = 1;
		if (strcmp(arg, "-flto=thin") == 0)
			is_thin = 1;
		if (strstr(arg, "strict.stage") != NULL)
			is_stage = 1;
		if (strstr(arg, "import-instr-limit=") != NULL)
			has_import = 1;
		out[count++] = arg;
	}
	if (!is_compile && is_thin && is_stage && !has_import)
		out[count++] = "-Wl,-mllvm=-import-instr-limit=25";
	if (!has_target) {
		memmove(out + 3, out + 1, (size_t)(count - 1) * sizeof(char *));
		out[1] = "--target=x86_64-w64-windows-gnu";
		out[2] = "--sysroot=" SYSROOT;
		count += 2;
	}
	if (!has_static) {
		out[count++] = "-static-libgcc";
		out[count++] = "-Wl,-Bstatic";
		out[count++] = "-lpthread";
		out[count++] = "-Wl,-Bdynamic";
	}
	out[count] = NULL;
#ifdef _WIN32
	for (index = 0; index < count; index++) {
		out[index] = quoted(out[index]);
		if (!out[index])
			return 127;
	}
	{
		int code = (int)_spawnv(_P_WAIT, REAL, (const char *const *)out);
		if (code != -1)
			return code;
	}
	perror(REAL);
	return 127;
#else
	execv(REAL, out);
	fprintf(stderr, "cannot run %s\n", REAL);
	return 127;
#endif
}
