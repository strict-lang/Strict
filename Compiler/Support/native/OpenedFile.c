/* Removes a file only when it still is what strict wrote. On Windows size and time are read from the opened file and the
   same handle removes it, so a file somebody wrote anew in between stays. Elsewhere only a name can be removed: the file gets
   a name of our own in its folder, is looked at again there and gets its old name back when it is another one. A file left
   under our name by a crash gets its old name back at the next look at it. The limit of this way: who has our own file open
   and starts to write into it in these microseconds loses that. Links and what lies behind a linked folder stay too. */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <string.h>
#include "strict.h"
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#elif !defined(__wasm__)
#include <errno.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <fcntl.h>
#include <sys/syscall.h>
#endif
#endif

/* The runtime tells a time in seconds as a double, a text of it is exact to less than a microsecond */
static int is_same_time(double left, double right)
{
	double apart = left - right;
	return apart < 1e-6 && apart > -1e-6;
}

#if defined(_WIN32)
static int is_link(const char* path)
{
	DWORD attributes = GetFileAttributesA(path);
	return attributes == INVALID_FILE_ATTRIBUTES || attributes & FILE_ATTRIBUTE_REPARSE_POINT;
}
static HANDLE opened(const char* path, DWORD access)
{
	return CreateFileA(path, access | FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_DELETE, 0, OPEN_EXISTING,
		FILE_FLAG_OPEN_REPARSE_POINT, 0);
}
static int is_same(HANDLE file, double size, double time)
{
	BY_HANDLE_FILE_INFORMATION known;
	const DWORD others = FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_READONLY;
	if (!GetFileInformationByHandle(file, &known) || known.dwFileAttributes & others)
		return 0;
	int64_t ticks = (int64_t)known.ftLastWriteTime.dwHighDateTime << 32 | known.ftLastWriteTime.dwLowDateTime;
	double bytes = (double)known.nFileSizeHigh * 4294967296.0 + known.nFileSizeLow;
	return bytes == size && is_same_time((double)(ticks - 116444736000000000ll) / 1e7, time);
}
static int removed(const char* path, double size, double time, int isRemoving)
{
	HANDLE file = opened(path, isRemoving ? DELETE : 0);
	if (file == INVALID_HANDLE_VALUE)
		return 0;
	FILE_DISPOSITION_INFO gone = { TRUE };
	int isDone = is_same(file, size, time) &&
		(!isRemoving || SetFileInformationByHandle(file, FileDispositionInfo, &gone, sizeof(gone)));
	CloseHandle(file);
	return isDone;
}
static int is_folder_removed(const char* path) { return !is_link(path) && RemoveDirectoryA(path); }
static void bring_back(const char* path) { }
#elif !defined(__wasm__)
static int is_link(const char* path)
{
	struct stat known;
	return lstat(path, &known) != 0 || S_ISLNK(known.st_mode);
}
static int is_same(const char* path, double size, double time)
{
	struct stat known;
	if (lstat(path, &known) != 0 || !S_ISREG(known.st_mode) || !(known.st_mode & S_IWUSR))
		return 0;
#if defined(__APPLE__)
	double written = (double)known.st_mtimespec.tv_sec + (double)known.st_mtimespec.tv_nsec / 1e9;
#else
	double written = (double)known.st_mtim.tv_sec + (double)known.st_mtim.tv_nsec / 1e9;
#endif
	return (double)known.st_size == size && is_same_time(written, time);
}
static int has_held_name(char* held, size_t size, const char* path)
{
	int length = snprintf(held, size, "%s.strictgone", path);
	return length > 0 && (size_t)length < size;
}
/* Never replaces a file. A drive that cannot promise that ends with an errno other than EEXIST */
static int is_moved(const char* from, const char* to)
{
#if defined(__APPLE__)
	return renamex_np(from, to, RENAME_EXCL) == 0;
#elif defined(SYS_renameat2)
	return syscall(SYS_renameat2, AT_FDCWD, from, AT_FDCWD, to, 1) == 0;
#else
	errno = ENOSYS;
	return 0;
#endif
}
/* The held file is not ours. When a newer file lies there already or there is no sure way, it stays under our name */
static void put_back(const char* held, const char* path)
{
	if (!is_moved(held, path) && errno != EEXIST && link(held, path) == 0)
		unlink(held);
}
static void bring_back(const char* path)
{
	char held[4200];
	struct stat known;
	if (has_held_name(held, sizeof(held), path) && lstat(path, &known) != 0 && errno == ENOENT && lstat(held, &known) == 0 &&
		S_ISREG(known.st_mode))
		put_back(held, path);
}
static int is_held(const char* path, const char* held)
{
	if (is_moved(path, held))
		return 1;
	return errno != EEXIST && errno != ENOENT && access(held, F_OK) != 0 && rename(path, held) == 0;
}
static int removed(const char* path, double size, double time, int isRemoving)
{
	char held[4200];
	if (!is_same(path, size, time) || !isRemoving)
		return is_same(path, size, time);
	if (!has_held_name(held, sizeof(held), path) || !is_held(path, held))
		return 0;
	if (is_same(held, size, time))
		return unlink(held) == 0;
	put_back(held, path);
	return 0;
}
static int is_folder_removed(const char* path) { return !is_link(path) && rmdir(path) == 0; }
#else
static int is_link(const char* path) { return 1; }
static int removed(const char* path, double size, double time, int isRemoving) { return 0; }
static int is_folder_removed(const char* path) { return 0; }
static void bring_back(const char* path) { }
#endif

/* The folder of the file has to be a real one, only the last part of a path is opened without following it */
static int is_behind_link(const char* path)
{
	char folder[4096];
	const char* end = strrchr(path, '/');
	if (!end || end == path || (size_t)(end - path) >= sizeof(folder))
		return 1;
	memcpy(folder, path, end - path);
	folder[end - path] = 0;
	return is_link(folder);
}

/* The disk is used only when nobody else wants it while this is on. Linux: only by a scheduler that knows priorities */
static int is_quiet(int isOn)
{
#if defined(_WIN32)
	return SetPriorityClass(GetCurrentProcess(), isOn ? PROCESS_MODE_BACKGROUND_BEGIN : PROCESS_MODE_BACKGROUND_END) != 0;
#elif defined(__APPLE__)
	return setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_PROCESS, isOn ? IOPOL_THROTTLE : IOPOL_DEFAULT) == 0;
#elif defined(__linux__) && defined(SYS_ioprio_set)
	return syscall(SYS_ioprio_set, 1, 0, isOn ? 3 << 13 : 0) == 0;
#else
	return 0;
#endif
}

STRICT_EXPORT double OpenedFile_IsQuiet(double self, double isOn) { return is_quiet(isOn != 0); }
STRICT_EXPORT double OpenedFile_IsLink(double self, double path) { return is_link(strict_text(path)); }
STRICT_EXPORT double OpenedFile_IsSame(double self, double path, double size, double time)
{
	const char* name = strict_text(path);
	if (!is_behind_link(name))
		bring_back(name);
	return removed(name, size, time, 0);
}
STRICT_EXPORT double OpenedFile_IsRemoved(double self, double path, double size, double time)
{
	const char* name = strict_text(path);
	return !is_behind_link(name) && removed(name, size, time, 1);
}
STRICT_EXPORT double OpenedFile_IsFolderRemoved(double self, double path) { return is_folder_removed(strict_text(path)); }
