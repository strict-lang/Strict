/* Runs a method as the list of small steps the compiler writes for it, without making machine code. A step is one line of
   text: its name, then its operands. Every value has a cell of 8 bytes in the frame of its call, numbers of 32 bits and
   less are kept sign extended, a Boolean is 0 or 1. Operands: 5 is a cell, #1.5 a number, #0x7FF8000000000000 its bits,
   ~1.5 a number of 32 bits, $-3 an integer, @name a function or a value of the program, &d_iii@name the address compiled code calls a
   function at (its result and inputs as for calls), >12 the line a jump goes to. */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#if defined(_WIN32) && (!defined(_WIN32_WINNT) || _WIN32_WINNT < 0x0602)
/* GetCurrentThreadStackLimits came with Windows 8, the headers of an older msys2 hide it without this */
#undef _WIN32_WINNT
#define _WIN32_WINNT 0x0602
#endif
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "strict.h"
#if defined(_WIN32)
/* __builtin_setjmp of clang keeps another frame pointer here than the code behind it reads with. Without a frame the way
   back is a plain jump, nothing is unwound */
#include <setjmp.h>
typedef jmp_buf kept_place;
#if defined(__MINGW32__)
#define KEEP(place) _setjmp(place, 0)
#else
#define KEEP(place) (_setjmp(place) ? 1 : (((_JUMP_BUFFER*)(place))->Frame = 0, 0))
#endif
#define LEAVE(place) longjmp(place, 1)
#elif defined(__x86_64__)
typedef void* kept_place[5];
#define KEEP(place) __builtin_setjmp(place)
#define LEAVE(place) __builtin_longjmp(place, 1)
#elif !defined(__wasm__)
#include <setjmp.h>
typedef jmp_buf kept_place;
#define KEEP(place) _setjmp(place)
#define LEAVE(place) _longjmp(place, 1)
#else
typedef int kept_place;
#define KEEP(place) 0
#define LEAVE(place) (void)0
#endif
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <direct.h>
#define environ _environ
#define getcwd _getcwd
#define chdir _chdir
#define strdup _strdup
#elif !defined(__wasm__)
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <spawn.h>
#include <sys/stat.h>
#include <unistd.h>
extern char** environ;
#endif
#if !defined(STEP_LOOP) && defined(__clang__) && __has_attribute(musttail) && (defined(__x86_64__) || defined(__aarch64__))
#define STEP_TAIL 1
#endif
typedef union cell { double d; int64_t i; void* p; float f; int32_t w; } cell;
typedef const cell* step;
#ifdef STEP_TAIL
typedef double (*handler)(step at, cell* frame, const cell* pool);
#define GO(next) do { step to = (next); __attribute__((musttail)) return ((handler)to->p)(to, frame, pool); } while (0)
#define RETURN(result) return (result)
#define HANDLER(name) static double do_##name(step at, cell* frame, const cell* pool)
#else
typedef step (*handler)(step at, cell* frame, const cell* pool);
#define GO(next) return (next)
#define RETURN(result) do { frame[-1].d = (result); return 0; } while (0)
#define HANDLER(name) static step do_##name(step at, cell* frame, const cell* pool)
#endif
#ifdef STEP_TAIL
#define AS(name) do { __attribute__((musttail)) return do_##name(at, frame, pool); } while (0)
#else
#define AS(name) return do_##name(at, frame, pool)
#endif
#define PLACE(index) (((const uint16_t*)(at + 1))[index])
#define READ(index) (*((PLACE(index) & 0x8000 ? pool : frame) + (PLACE(index) & 0x7FFF)))
#define RESULT frame[PLACE(0)]
#define WORDS(places) (1 + ((places) + 3) / 4)
#define NEXT(places) GO(at + WORDS(places))
#define JUMP(places, isSecond) GO(at + ((const int32_t*)(at + WORDS(places)))[isSecond])
/* the words of a method are never changed: new steps for it are a new body, a call that runs keeps the one it began with */
typedef struct body { cell* code; const cell* pool; int64_t cells; const cell* start; int64_t low, high; } body;
typedef struct method { const char* name; const body* body; void* address; void* (*local)(void); void* entry; char* text; const char* held; int64_t part, own, linked; struct method* before; } method;

#define NOT_INLINE __attribute__((noinline))
#define ONE(name, field, value) HANDLER(name) { cell a = READ(1); RESULT.field = (value); NEXT(2); }
#define TWO(name, field, value) HANDLER(name) { cell a = READ(1), b = READ(2); RESULT.field = (value); NEXT(3); }
#define TEST(name, value) TWO(name, i, value) \
	HANDLER(name##_number) { cell a = READ(1), b = READ(2); int64_t is = (value); RESULT.i = is; frame[PLACE(8)].d = (double)is; GO(at + 4); } \
	HANDLER(if_##name) { cell a = READ(0), b = READ(1); if (value) JUMP(2, 0); JUMP(2, 1); }
#define LOAD(name, field, type) HANDLER(name) { RESULT.field = *(const type*)((const char*)READ(1).p + READ(2).i); NEXT(3); }
#define STORE(name, field, type) HANDLER(name) { *(type*)((char*)READ(0).p + READ(1).i) = (type)READ(2).field; NEXT(3); }

static inline double most(double a, double b) { return a != a ? a : b != b ? b : a > b ? a : a == b ? (signbit(a) ? b : a) : b; }
static inline double least(double a, double b) { return a != a ? a : b != b ? b : a < b ? a : a == b ? (signbit(a) ? a : b) : b; }

/* A number of 16 bits as one of 64 */
static double half(int64_t bits)
{
	int64_t sign = (bits >> 15 & 1) << 63, power = bits >> 10 & 31, digits = bits & 1023;
	cell value;
	value.d = ldexp((double)(power ? digits + 1024 : digits), (int)(power ? power - 25 : -24));
	if (power == 31)
		value.i = 0x7FF0000000000000 | (digits ? 0x8000000000000 : 0) | digits << 42;
	value.i |= sign;
	return value.d;
}
ONE(mov, i, a.i)
ONE(ptr, i, a.i & 0xFFFFFFFFFFFF)
ONE(negf, d, -a.d)
ONE(absf, d, fabs(a.d))
ONE(trunc, d, trunc(a.d))
ONE(floor, d, floor(a.d))
ONE(ceil, d, ceil(a.d))
ONE(sqrt, d, sqrt(a.d))
ONE(sitofp, d, (double)a.i)
HANDLER(single) { cell a = READ(1); a.f = (float)a.i; RESULT.i = a.w; NEXT(2); }
ONE(uitofp, d, (double)(uint64_t)a.i)
ONE(fptosi, i, (int64_t)a.d)
ONE(fptoui, i, (int64_t)(uint64_t)a.d)
ONE(extf, d, (double)a.f)
ONE(half, d, half(a.i))
HANDLER(truncf) { cell a = READ(1); a.f = (float)a.d; RESULT.i = a.w; NEXT(2); }
ONE(low1, i, a.i & 1)
ONE(low8, i, (int8_t)a.i)
ONE(low16, i, (int16_t)a.i)
ONE(low32, i, (int32_t)a.i)
ONE(wide8, i, (uint8_t)a.i)
ONE(wide16, i, (uint16_t)a.i)
ONE(wide32, i, (uint32_t)a.i)
TWO(addf, d, a.d + b.d)
TWO(subf, d, a.d - b.d)
TWO(mulf, d, a.d * b.d)
TWO(divf, d, a.d / b.d)
TWO(maximumf, d, most(a.d, b.d))
TWO(minimumf, d, least(a.d, b.d))
/* these two give the other value when one is none, and the first of two zeros */
TWO(maxnum, d, a.d != a.d || b.d > a.d ? b.d : a.d)
TWO(minnum, d, a.d != a.d || b.d < a.d ? b.d : a.d)
TWO(copysign, d, copysign(a.d, b.d))
TWO(addi, i, (int64_t)((uint64_t)a.i + (uint64_t)b.i))
TWO(subi, i, (int64_t)((uint64_t)a.i - (uint64_t)b.i))
TWO(muli, i, (int64_t)((uint64_t)a.i * (uint64_t)b.i))
TWO(divsi, i, a.i / b.i)
TWO(remsi, i, a.i % b.i)
TWO(floordivsi, i, a.i / b.i - (a.i % b.i && (a.i ^ b.i) < 0))
TWO(pow, d, pow(a.d, b.d))
TWO(remf, d, fmod(a.d, b.d))
TWO(divui, i, (int64_t)((uint64_t)a.i / (uint64_t)b.i))
TWO(remui, i, (int64_t)((uint64_t)a.i % (uint64_t)b.i))
TWO(andi, i, a.i & b.i)
TWO(ori, i, a.i | b.i)
TWO(xori, i, a.i ^ b.i)
TWO(shli, i, (int64_t)((uint64_t)a.i << b.i))
TWO(shrui, i, (int64_t)((uint64_t)a.i >> b.i))
TWO(shrsi, i, a.i >> b.i)
TWO(maxsi, i, a.i > b.i ? a.i : b.i)
TWO(minsi, i, a.i < b.i ? a.i : b.i)
TWO(maxui, i, (uint64_t)a.i > (uint64_t)b.i ? a.i : b.i)
TWO(minui, i, (uint64_t)a.i < (uint64_t)b.i ? a.i : b.i)
TEST(oeq, a.d == b.d)
TEST(une, a.d != b.d)
TEST(olt, a.d < b.d)
TEST(ole, a.d <= b.d)
TEST(ogt, a.d > b.d)
TEST(oge, a.d >= b.d)
TEST(one, a.d < b.d || a.d > b.d)
TEST(uno, a.d != a.d || b.d != b.d)
TEST(ord, a.d == a.d && b.d == b.d)
TEST(eq, a.i == b.i)
TEST(ne, a.i != b.i)
TEST(slt, a.i < b.i)
TEST(sle, a.i <= b.i)
TEST(sgt, a.i > b.i)
TEST(sge, a.i >= b.i)
TEST(ult, (uint64_t)a.i < (uint64_t)b.i)
TEST(ule, (uint64_t)a.i <= (uint64_t)b.i)
TEST(ugt, (uint64_t)a.i > (uint64_t)b.i)
TEST(uge, (uint64_t)a.i >= (uint64_t)b.i)
LOAD(load, i, int64_t)
/* a reference and the read of a member through it in one step, both cells are written as the two steps write them */
HANDLER(ptr_load)
{
	RESULT.i = READ(1).i & 0xFFFFFFFFFFFF;
	frame[PLACE(8)].i = *(const int64_t*)((const char*)RESULT.p + READ(10).i);
	GO(at + 4);
}
LOAD(load1, i, uint8_t)
LOAD(load8, i, int8_t)
LOAD(load16, i, int16_t)
LOAD(load32, i, int32_t)
STORE(store, i, int64_t)
STORE(store8, i, int8_t)
STORE(store16, i, int16_t)
STORE(store32, i, int32_t)
/* The address of an area of cells, their number is only for the size of the frame */
HANDLER(cell) { RESULT.p = frame + PLACE(1); NEXT(3); }
HANDLER(offset) { RESULT.p = (char*)READ(1).p + READ(2).i * READ(3).i; NEXT(4); }
HANDLER(select) { RESULT.i = READ(1).i ? READ(2).i : READ(3).i; NEXT(4); }
HANDLER(acquire) { RESULT.i = __atomic_load_n((const int64_t*)READ(1).p, __ATOMIC_ACQUIRE); NEXT(2); }
HANDLER(release) { __atomic_store_n((int64_t*)READ(0).p, READ(1).i, __ATOMIC_RELEASE); NEXT(2); }
HANDLER(claim)
{
	int64_t expected = READ(2).i;
	RESULT.i = __atomic_compare_exchange_n((int64_t*)READ(1).p, &expected, READ(3).i, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
	NEXT(4);
}
HANDLER(join) { RESULT.i = __atomic_fetch_or((int64_t*)READ(1).p, READ(2).i, __ATOMIC_ACQ_REL); NEXT(3); }
HANDLER(count) { RESULT.i = __atomic_fetch_add((int64_t*)READ(1).p, READ(2).i, __ATOMIC_ACQ_REL); NEXT(3); }
HANDLER(fence) { __atomic_thread_fence(__ATOMIC_SEQ_CST); NEXT(0); }
/* The place of a value each thread has for itself */
/* the values of the program every thread has for itself, all of them begin empty */
#define OWN_VALUES 256
static _Thread_local cell own_values[OWN_VALUES];
static int owned_values;
HANDLER(local)
{
	const method* named = (const method*)READ(1).p;
	RESULT.p = named->own ? own_values + named->own - 1 : named->local();
	NEXT(2);
}
HANDLER(jump) { JUMP(0, 0); }
HANDLER(if) { if (READ(0).i) JUMP(1, 0); JUMP(1, 1); }
HANDLER(return) { RETURN(READ(0).d); }

/* A call of another method in steps, the number of its inputs comes after the method: its cells are on the stack of
   the thread, where the collector finds the values. */
static const body* prepare(method* named);
static inline double run(step at, cell* frame, const cell* pool)
{
#ifdef STEP_TAIL
	return ((handler)at->p)(at, frame, pool);
#else
	while (at)
		at = ((handler)at->p)(at, frame, pool);
	return frame[-1].d;
#endif
}
static double __attribute__((noinline)) enter(const method* callee, const cell* values, int64_t count)
{
	const body* made = __atomic_load_n(&callee->body, __ATOMIC_ACQUIRE);
	if (__builtin_expect(!made, 0))
		made = prepare((method*)callee);
	/* a method that reads none of its inputs names no cells for them, they are still written */
	int64_t cells = made->cells > count ? made->cells : count;
	cell* frame = (cell*)__builtin_alloca((size_t)(cells + 2) * sizeof(cell)) + 1;
	for (int64_t index = 0; index < count; index++)
		frame[index] = values[index];
	/* told_places finds the methods a thread is in by these marks, none stays behind when a method ends */
	volatile cell* mark = frame + cells;
	mark->i = (int64_t)callee ^ (int64_t)mark;
	/* the cells a method empties first are emptied at once here, when none of them is an input */
	step first = made->code;
	if (made->low >= count)
	{
		memset(frame + made->low, 0, (size_t)(made->high - made->low) * sizeof(cell));
		first = made->start;
	}
	double result = run(first, frame, made->pool);
	mark->i = 0;
	return result;
}
HANDLER(own)
{
	cell values[64];
	int64_t count = PLACE(2);
	for (int64_t index = 0; index < count; index++)
		values[index] = READ(3 + index);
	RESULT.d = enter((const method*)READ(1).p, values, count);
	NEXT(3 + count);
}
/* One method runs all tests of a file and asks TestBudget.IsStopped at the start of each test, the answer is false. The
   watchdog marks a test that computes too long: at its next loop or call the steps of its methods are left and the
   runner goes on behind that question again, now the answer is true. Only a program with tests looks for the mark. A
   test stays when compiled code, a shared constant or a capture of the output is between the runner and the mark */
static int isWatching;
static const int64_t unmarked;
typedef struct { kept_place place; const int64_t* mark; cell* frame; const cell* pool; step at; int64_t outside, captures; } watch;
static _Thread_local watch guard = { .mark = &unmarked };
static method* find_method(const char* name, size_t size);
static int64_t own_number(const char* name)
{
	const method* found = find_method(name, strlen(name));
	return found->local ? *(const int64_t*)found->local() : 0;
}
static NOT_INLINE void leave(void)
{
	if (guard.frame && !guard.outside && !own_number("strict_test_constants") && own_number("strict_captured_depth") == guard.captures)
		LEAVE(guard.place);
}
#define LOOK() do { if (__builtin_expect(__atomic_load_n(guard.mark, __ATOMIC_RELAXED) == 1, 0)) leave(); } while (0)
HANDLER(look) { LOOK(); NEXT(0); }
HANDLER(own_look) { LOOK(); AS(own); }
/* no register has its value after the way back: the place of the thread's guard is asked for again in here */
static NOT_INLINE double answered(double isStopped)
{
	guard.frame[((const uint16_t*)(guard.at + 1))[0]].d = isStopped;
	return run(guard.at + WORDS(3), guard.frame, guard.pool);
}
static NOT_INLINE void end_guard(void)
{
	guard.frame = 0;
	guard.mark = &unmarked;
}
/* the way back needs the stack of this method with the registers of its caller, so the last call must not replace it */
static NOT_INLINE double guarded(cell* frame, const cell* pool)
{
	guard.frame = frame;
	guard.pool = pool;
	double result = KEEP(guard.place) ? answered(1) : answered(0);
	end_guard();
	return result;
}
static void look_at_mine(void)
{
	const int64_t* slot = ((const int64_t* (*)(_Bool))find_method("strict_test_mine", 16)->address)(0);
	guard.mark = slot ? slot + 5 : &unmarked;
	guard.captures = own_number("strict_captured_depth");
}
HANDLER(ask)
{
	RESULT.d = 0;
	guard.at = at;
	look_at_mine();
	if (guard.frame == frame)
		NEXT(3);
	RETURN(guarded(frame, pool));
}
/* TestBudget.Variant: all changes of a mutated method are in one body, each process runs one of them. STRICT_MUTANT is
   its number and the seconds of processor time it may use, a change that never ends is stopped by them on a busy machine
   as well as on an idle one */
static double variant = -1;
static volatile double variant_seconds = 0, variant_ends = 1e300;
#ifdef _WIN32
static double used_seconds(void)
{
	FILETIME made, ended, kernel, user;
	if (!GetProcessTimes(GetCurrentProcess(), &made, &ended, &kernel, &user))
		return 0;
	return ((((unsigned long long)kernel.dwHighDateTime + user.dwHighDateTime) << 32) + kernel.dwLowDateTime +
		user.dwLowDateTime) * 1e-7;
}
static double now_seconds(void) { return GetTickCount64() * 1e-3; }
static DWORD WINAPI watch_variant(void* unused)
{
	(void)unused;
	for (;; Sleep(20))
		if (used_seconds() > variant_seconds || now_seconds() > variant_ends)
			TerminateProcess(GetCurrentProcess(), 124);
}
#else
static double used_seconds(void)
{
	struct timespec used;
	return clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &used) == 0 ? used.tv_sec + used.tv_nsec * 1e-9 : 0;
}
static double now_seconds(void)
{
	struct timespec now;
	return clock_gettime(CLOCK_MONOTONIC, &now) == 0 ? now.tv_sec + now.tv_nsec * 1e-9 : 0;
}
static void* watch_variant(void* unused)
{
	struct timespec pause = { 0, 20000000 };
	(void)unused;
	for (;; nanosleep(&pause, 0))
		if (used_seconds() > variant_seconds || now_seconds() > variant_ends)
			_exit(124);
}
#endif
static void start_watch(void)
{
#ifdef _WIN32
	HANDLE thread = CreateThread(0, 0, watch_variant, 0, 0, 0);
	if (thread)
		CloseHandle(thread);
#else
	pthread_t thread;
	if (pthread_create(&thread, 0, watch_variant, 0) == 0)
		pthread_detach(thread);
#endif
}
static NOT_INLINE void read_variant(void)
{
	char setting[64] = "";
	char* rest = 0;
#ifdef _WIN32
	GetEnvironmentVariableA("STRICT_MUTANT", setting, sizeof setting);
#else
	strict_setting("STRICT_MUTANT", setting, sizeof setting);
#endif
	variant = strtod(setting, &rest);
	if (*rest == ':')
		variant_seconds = strtod(rest + 1, 0);
	if (variant_seconds > 0)
		start_watch();
}
HANDLER(variant)
{
	if (__builtin_expect(variant < 0, 0))
		read_variant();
	RESULT.d = variant;
	NEXT(3);
}
/* The part of a loop one thread of the pool runs is left with an Error, the loop ends early like with any other Error
   and the step after it leaves the test */
static NOT_INLINE double left_loop(void)
{
	static const struct { int64_t characters, bytes; char name[16]; } stopped = { 11, 11, "TestStopped" };
	return ((double (*)(const char*))find_method("strict_error_named", 18)->address)(stopped.name);
}
static NOT_INLINE void watch_again(const watch* before) { guard = *before; }
static NOT_INLINE void watch_loop(cell* frame)
{
	guard.frame = frame;
	guard.outside = 0;
	look_at_mine();
}
static double enter_loop(const method* callee, const cell* values, int64_t count)
{
	if (__builtin_expect(!isWatching, 1))
		return enter(callee, values, count);
	cell inside = { 0 };
	watch before = guard;
	watch_loop(&inside);
	double result = KEEP(guard.place) ? left_loop() : enter(callee, values, count);
	watch_again(&before);
	return result;
}
/* a method compiled code calls */
static double enter_outside(const method* callee, const cell* values, int64_t count)
{
	if (__builtin_expect(!isWatching, 1))
		return enter(callee, values, count);
	guard.outside++;
	double result = enter(callee, values, count);
	guard.outside--;
	return result;
}

/* Calls of compiled functions, one handler for each form of inputs (d a number, i an address, integer or Boolean) and
   result (b a Boolean, w 32 bits, v none), the function itself is the second operand */
#define TYPE_d double
#define TYPE_i int64_t
#define TYPE_b _Bool
#define TYPE_w int32_t
#define TYPE_v void
#define KEEP_d RESULT.d =
#define KEEP_i RESULT.i =
#define KEEP_b RESULT.i =
#define KEEP_w RESULT.i =
#define KEEP_v
#define CALL(result, form, places, types, values) HANDLER(call_##result##_##form) \
	{ KEEP_##result ((TYPE_##result (*)types)READ(1).p)values; NEXT(places); }
#define EACH(form, places, types, values) CALL(d, form, places, types, values) CALL(i, form, places, types, values) \
	CALL(b, form, places, types, values) CALL(w, form, places, types, values) CALL(v, form, places, types, values)
#define FORM1(a) EACH(a, 3, (TYPE_##a), (READ(2).a))
#define FORM2(a, b) EACH(a##b, 4, (TYPE_##a, TYPE_##b), (READ(2).a, READ(3).b))
#define FORM3(a, b, c) EACH(a##b##c, 5, (TYPE_##a, TYPE_##b, TYPE_##c), (READ(2).a, READ(3).b, READ(4).c))
#define FORM4(a, b, c, e) EACH(a##b##c##e, 6, (TYPE_##a, TYPE_##b, TYPE_##c, TYPE_##e), (READ(2).a, READ(3).b, READ(4).c, READ(5).e))
#define BOTH2(a) FORM2(a, d) FORM2(a, i)
#define BOTH3(a, b) FORM3(a, b, d) FORM3(a, b, i)
#define BOTH4(a, b, c) FORM4(a, b, c, d) FORM4(a, b, c, i)
EACH(, 2, (void), ())
FORM1(d) FORM1(i)
BOTH2(d) BOTH2(i)
BOTH3(d, d) BOTH3(d, i) BOTH3(i, d) BOTH3(i, i)
BOTH4(d, d, d) BOTH4(d, d, i) BOTH4(d, i, d) BOTH4(d, i, i) BOTH4(i, d, d) BOTH4(i, d, i) BOTH4(i, i, d) BOTH4(i, i, i)
/* Every longer call: the kind of its result, the number of its inputs and which of them are numbers come after the
   function. Registers are filled as the machine expects it, all other inputs are 8 bytes each on the stack */
#define LONGEST 24
typedef int64_t word;
#if defined(_WIN32)
#define FOUR(result, a, b, c, e) ((result (*)(TYPE_##a, TYPE_##b, TYPE_##c, TYPE_##e, word, word, word, word, word, word, \
	word, word, word, word, word, word, word, word, word, word, word, word, word, word))function)(v[0].a, v[1].b, v[2].c, v[3].e, w[4], w[5], \
	w[6], w[7], w[8], w[9], w[10], w[11], w[12], w[13], w[14], w[15], w[16], w[17], w[18], w[19], w[20], w[21], w[22], w[23])
#define EITHER(result, a, b, c) (numbers & 8 ? FOUR(result, a, b, c, d) : FOUR(result, a, b, c, i))
#define THIRD(result, a, b) (numbers & 4 ? EITHER(result, a, b, d) : EITHER(result, a, b, i))
#define SECOND(result, a) (numbers & 2 ? THIRD(result, a, d) : THIRD(result, a, i))
#define LONG(result) (numbers & 1 ? SECOND(result, d) : SECOND(result, i))
#else
#if defined(__aarch64__)
#define INTEGERS 8
#define INTEGER_VALUES n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7]
#define INTEGER_TYPES word, word, word, word, word, word, word, word
#else
#define INTEGERS 6
#define INTEGER_VALUES n[0], n[1], n[2], n[3], n[4], n[5]
#define INTEGER_TYPES word, word, word, word, word, word
#endif
#define LONG(result) ((result (*)(INTEGER_TYPES, double, double, double, double, double, double, double, double, word, word, \
	word, word, word, word, word, word, word, word, word, word, word, word, word, word, word, word))function)( \
	INTEGER_VALUES, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8], \
	w[9], w[10], w[11], w[12], w[13], w[14], w[15], w[16], w[17])
#endif
static NOT_INLINE cell call_long(const void* function, char result, int64_t numbers, int64_t count, const cell* v)
{
	word w[LONGEST] = { 0 };
	cell kept = { 0 };
#if defined(_WIN32)
	for (int64_t index = 0; index < count; index++)
		w[index] = v[index].i;
#else
	word n[8] = { 0 };
	double f[8] = { 0 };
	int integers = 0, doubles = 0, rest = 0;
	for (int64_t index = 0; index < count; index++)
		if (numbers >> index & 1 && doubles < 8)
			f[doubles++] = v[index].d;
		else if (!(numbers >> index & 1) && integers < INTEGERS)
			n[integers++] = v[index].i;
		else
			w[rest++] = v[index].i;
#endif
	if (result == 'd')
		kept.d = LONG(double);
	else
		kept.i = LONG(word);
	if (result == 'b')
		kept.i &= 1;
	if (result == 'w')
		kept.i = (int32_t)kept.i;
	return kept;
}
HANDLER(long)
{
	cell values[LONGEST] = { 0 };
	int64_t count = PLACE(3);
	for (int64_t index = 0; index < count; index++)
		values[index] = READ(6 + index);
	RESULT = call_long(READ(1).p, (char)PLACE(2), PLACE(4) | (int64_t)PLACE(5) << 16, count, values);
	NEXT(6 + count);
}

/* What compiled code has inside of it without a call is a step of its own here: the function is still the second
   operand. A failure is an Error or a value that carries one, a call that only names the place of a failure is left
   out for every other value, and a failure asked for a jump goes there at once */
static inline int is_failure(cell value) { return (uint64_t)value.i >> 48 == 32762 || (uint64_t)value.i >> 48 == 32763; }
HANDLER(failure) { RESULT.i = is_failure(READ(2)); NEXT(3); }
HANDLER(failure_if)
{
	int isFailure = is_failure(READ(2));
	RESULT.i = isFailure;
	at += WORDS(3);
	JUMP(1, !isFailure);
}
HANDLER(bits) { RESULT.i = READ(2).i; NEXT(3); }
HANDLER(rounded) { cell a = READ(2); RESULT.d = a.d != a.d ? a.d : (double)(float)a.d; NEXT(3); }
HANDLER(traced)
{
	cell value = READ(6);
	if (__builtin_expect(is_failure(value), 0))
		AS(long);
	RESULT = value;
	NEXT(6 + PLACE(3));
}

typedef struct { const char* name; handler run; int places; int jumps; } known;
#define STEP(name, places) { #name, do_##name, places, 0 },
#define BRANCH(name) STEP(name, 3) { "if_" #name, do_if_##name, 2, 2 },
#define LIST1(form, places) STEP(call_d_##form, places) STEP(call_i_##form, places) STEP(call_b_##form, places) \
	STEP(call_w_##form, places) STEP(call_v_##form, places)
#define LIST2(a) LIST1(a##d, 4) LIST1(a##i, 4)
#define LIST3(a) LIST1(a##d, 5) LIST1(a##i, 5)
#define LIST4(a) LIST1(a##d, 6) LIST1(a##i, 6)
static const known steps[] = {
	STEP(mov, 2) STEP(ptr, 2) STEP(negf, 2) STEP(absf, 2) STEP(trunc, 2) STEP(floor, 2) STEP(ceil, 2) STEP(sqrt, 2)
	STEP(sitofp, 2) STEP(uitofp, 2) STEP(single, 2) STEP(fptosi, 2) STEP(fptoui, 2) STEP(extf, 2) STEP(truncf, 2) STEP(half, 2) STEP(low1, 2) STEP(low8, 2)
	STEP(low16, 2) STEP(low32, 2) STEP(wide8, 2) STEP(wide16, 2) STEP(wide32, 2) STEP(addf, 3) STEP(subf, 3)
	STEP(mulf, 3) STEP(divf, 3) STEP(maximumf, 3) STEP(minimumf, 3) STEP(maxnum, 3) STEP(minnum, 3) STEP(copysign, 3) STEP(addi, 3) STEP(subi, 3)
	STEP(muli, 3) STEP(divsi, 3) STEP(remsi, 3) STEP(floordivsi, 3) STEP(pow, 3) STEP(remf, 3) STEP(divui, 3) STEP(remui, 3) STEP(andi, 3) STEP(ori, 3) STEP(xori, 3)
	STEP(shli, 3) STEP(shrui, 3) STEP(shrsi, 3) STEP(maxsi, 3) STEP(minsi, 3) STEP(maxui, 3) STEP(minui, 3) BRANCH(oeq) BRANCH(une) BRANCH(olt)
	BRANCH(ole) BRANCH(ogt) BRANCH(oge) BRANCH(one) BRANCH(uno) BRANCH(ord) BRANCH(eq) BRANCH(ne) BRANCH(slt) BRANCH(sle)
	BRANCH(sgt) BRANCH(sge) BRANCH(ult) BRANCH(ule) BRANCH(ugt) BRANCH(uge) STEP(load, 3) STEP(load1, 3) STEP(load8, 3)
	STEP(load16, 3) STEP(load32, 3) STEP(store, 3) STEP(store8, 3) STEP(store16, 3) STEP(store32, 3) STEP(cell, 3)
	STEP(offset, 4) STEP(select, 4) STEP(acquire, 2) STEP(release, 2) STEP(claim, 4) STEP(count, 3) STEP(join, 3) STEP(return, 1)
	STEP(fence, 0) STEP(local, 2) { "jump", do_jump, 0, 1 }, { "if", do_if, 1, 2 }, LIST1(, 2) LIST1(d, 3) LIST1(i, 3) LIST2(d) LIST2(i)
	LIST3(dd) LIST3(di) LIST3(id) LIST3(ii) LIST4(ddd) LIST4(ddi) LIST4(did) LIST4(dii) LIST4(idd) LIST4(idi) LIST4(iid)
	LIST4(iii)
};
static const known longer = { "long", do_long, -1, 0 };
static const known owning = { "own", do_own, -1, 0 };
static const known watching = { "own", do_own_look, -1, 0 };
static const struct { const char* function; const char* form; known step; } quick[] = {
	{ "strict_is_failure", "call_b_d", { "failure", do_failure, 3, 0 } },
	{ "strict_testbudget_isstopped", "call_d_d", { "ask", do_ask, 3, 0 } },
	{ "strict_testbudget_variant", "call_d_d", { "variant", do_variant, 3, 0 } },
	{ "strict_bits", "call_d_i", { "bits", do_bits, 3, 0 } },
	{ "strict_single", "call_d_d", { "rounded", do_rounded, 3, 0 } },
	{ "strict_traced", "call_d_diidddd", { "traced", do_traced, -1, 0 } },
	{ "strict_traced_checked", "call_d_diidddd", { "traced", do_traced, -1, 0 } } };
#define KNOWN ((int)(sizeof steps / sizeof *steps))

/* Names are found by their hash, methods stay for the whole run: a running call can still be in an older one */
typedef struct { uint32_t slots, used; method* methods[]; } catalog;
static catalog* methods;
static uint32_t hashed(const char* name, size_t size)
{
	uint32_t hash = 2166136261u;
	for (size_t index = 0; index < size; index++)
		hash = (hash ^ (unsigned char)name[index]) * 16777619u;
	return hash;
}
static const known* find_step(const char* name, size_t size)
{
	static int16_t places[1024];
	static int isReady;
	if (!isReady)
	{
		for (int index = 0; index < KNOWN; index++)
		{
			uint32_t slot = hashed(steps[index].name, strlen(steps[index].name)) & 1023;
			while (places[slot])
				slot = (slot + 1) & 1023;
			places[slot] = (int16_t)(index + 1);
		}
		isReady = 1;
	}
	for (uint32_t slot = hashed(name, size) & 1023; places[slot]; slot = (slot + 1) & 1023)
	{
		const known* one = steps + places[slot] - 1;
		if (!strncmp(one->name, name, size) && !one->name[size])
			return one;
	}
	return 0;
}
/* the index has room for twice the names of the program, one that is too small stays for the threads that read it */
static catalog* wider(const catalog* old)
{
	uint32_t slots = old ? old->slots * 2 : 65536;
	catalog* made = (catalog*)calloc(1, sizeof(catalog) + slots * sizeof(method*));
	made->slots = slots;
	for (uint32_t from = 0; old && from < old->slots; from++)
		if (old->methods[from])
		{
			uint32_t slot = hashed(old->methods[from]->name, strlen(old->methods[from]->name)) & (slots - 1);
			while (made->methods[slot])
				slot = (slot + 1) & (slots - 1);
			made->methods[slot] = old->methods[from];
			made->used++;
		}
	return made;
}
/* the method or value of a name, made empty when it is not known yet: a method can call one that is stored later */
static method* find_method(const char* name, size_t size)
{
	catalog* all = __atomic_load_n(&methods, __ATOMIC_ACQUIRE);
	if (!all || all->used >= all->slots / 2)
	{
		all = wider(all);
		__atomic_store_n(&methods, all, __ATOMIC_RELEASE);
	}
	uint32_t slot = hashed(name, size) & (all->slots - 1);
	for (; all->methods[slot]; slot = (slot + 1) & (all->slots - 1))
		if (!strncmp(all->methods[slot]->name, name, size) && !all->methods[slot]->name[size])
			return all->methods[slot];
	method* made = (method*)calloc(1, sizeof(method));
	char* copy = (char*)calloc(size + 1, 1);
	memcpy(copy, name, size);
	made->name = copy;
	all->used++;
	all->methods[slot] = made;
	return made;
}
#define LIBRARIES 64
static void* libraries[LIBRARIES];
/* whether the calls a library makes to the outside are seen, see watch_library */
static char watched[LIBRARIES];
static int opened;
/* a function neither the runtime nor the program has comes from a library of the program */
static void find_linked(method* named)
{
#if !defined(__wasm__)
	for (int index = 0; index < opened && !named->address; index++)
	{
#if defined(_WIN32)
		named->address = (void*)GetProcAddress((HMODULE)libraries[index], named->name);
#else
		named->address = dlsym(libraries[index], named->name);
#endif
		named->linked = named->address ? index + 1 : 0;
	}
#endif
}
static int is_end(char letter) { return letter == ' ' || letter == '\n' || !letter; }

/* Compiled code calls a method in steps at an address of its own: nothing is made while running, these small functions
   are part of the program and each is given to one method. Each type has some of its own for its lists and its copies:
   a game of 300 types names 1050 methods with one value and 750 with two */
#define ENTRIES 4096
enum { ENTRY_d_iii, ENTRY_d_d, ENTRY_d_dd, ENTRY_i_d, ENTRY_b_dd, ENTRY_FORMS };
static const method* entered[ENTRY_FORMS][ENTRIES];
static int given[ENTRY_FORMS];
static NOT_INLINE double run_d_iii(int64_t a, int64_t b, int64_t c, int index)
{
	cell values[3] = { { .i = a }, { .i = b }, { .i = c } };
	return enter_loop(entered[ENTRY_d_iii][index], values, 3);
}
static NOT_INLINE double run_d_d(double a, int index) { cell value = { a }; return enter_outside(entered[ENTRY_d_d][index], &value, 1); }
static NOT_INLINE double run_d_dd(double a, double b, int index)
{
	cell values[2] = { { a }, { b } };
	return enter_outside(entered[ENTRY_d_dd][index], values, 2);
}
static NOT_INLINE int64_t run_i_d(double a, int index)
{
	cell value = { a };
	value.d = enter_outside(entered[ENTRY_i_d][index], &value, 1);
	return value.i;
}
static NOT_INLINE _Bool run_b_dd(double a, double b, int index)
{
	cell values[2] = { { a }, { b } };
	values[0].d = enter_outside(entered[ENTRY_b_dd][index], values, 2);
	return values[0].i;
}
#define SIXTEEN(use, digits) use(digits##0) use(digits##1) use(digits##2) use(digits##3) use(digits##4) use(digits##5) \
	use(digits##6) use(digits##7) use(digits##8) use(digits##9) use(digits##A) use(digits##B) use(digits##C) \
	use(digits##D) use(digits##E) use(digits##F)
#define BLOCK(use, digits) SIXTEEN(use, digits##0) SIXTEEN(use, digits##1) SIXTEEN(use, digits##2) \
	SIXTEEN(use, digits##3) SIXTEEN(use, digits##4) SIXTEEN(use, digits##5) SIXTEEN(use, digits##6) \
	SIXTEEN(use, digits##7) SIXTEEN(use, digits##8) SIXTEEN(use, digits##9) SIXTEEN(use, digits##A) \
	SIXTEEN(use, digits##B) SIXTEEN(use, digits##C) SIXTEEN(use, digits##D) SIXTEEN(use, digits##E) SIXTEEN(use, digits##F)
#define MOST(use) BLOCK(use, 0x0) BLOCK(use, 0x1) BLOCK(use, 0x2) BLOCK(use, 0x3) BLOCK(use, 0x4) BLOCK(use, 0x5) \
	BLOCK(use, 0x6) BLOCK(use, 0x7)
#define ALL(use) MOST(use) BLOCK(use, 0x8) BLOCK(use, 0x9) BLOCK(use, 0xA) BLOCK(use, 0xB) BLOCK(use, 0xC) \
	BLOCK(use, 0xD) BLOCK(use, 0xE) BLOCK(use, 0xF)
#define SOME(use) BLOCK(use, 0x0)
#define LOOP(index) static double entry_d_iii_##index(int64_t a, int64_t b, int64_t c) { return run_d_iii(a, b, c, index); }
#define SINGLE(index) static double entry_d_d_##index(double a) { return run_d_d(a, index); }
#define PAIR(index) static double entry_d_dd_##index(double a, double b) { return run_d_dd(a, b, index); }
#define HASH(index) static int64_t entry_i_d_##index(double a) { return run_i_d(a, index); }
#define SAME(index) static _Bool entry_b_dd_##index(double a, double b) { return run_b_dd(a, b, index); }
MOST(LOOP)
ALL(SINGLE)
ALL(PAIR)
SOME(HASH)
SOME(SAME)
#define LOOP_PLACE(index) (void*)entry_d_iii_##index,
#define SINGLE_PLACE(index) (void*)entry_d_d_##index,
#define PAIR_PLACE(index) (void*)entry_d_dd_##index,
#define HASH_PLACE(index) (void*)entry_i_d_##index,
#define SAME_PLACE(index) (void*)entry_b_dd_##index,
static void* const loop_entries[] = { MOST(LOOP_PLACE) };
static void* const single_entries[] = { ALL(SINGLE_PLACE) };
static void* const pair_entries[] = { ALL(PAIR_PLACE) };
static void* const hash_entries[] = { SOME(HASH_PLACE) };
static void* const same_entries[] = { SOME(SAME_PLACE) };
static const struct { const char* form; void* const* places; int count; } entries[ENTRY_FORMS] = {
	{ "d_iii", loop_entries, 2048 }, { "d_d", single_entries, 4096 }, { "d_dd", pair_entries, 4096 },
	{ "i_d", hash_entries, 256 }, { "b_dd", same_entries, 256 }
};
/* the address of a method, none when the form is unknown or all its entries are given */
static void* entry_of(method* named, const char* form, size_t size)
{
	if (named->address || named->entry)
		return named->address ? named->address : named->entry;
	for (int kind = 0; kind < ENTRY_FORMS; kind++)
		if (strlen(entries[kind].form) == size && !strncmp(entries[kind].form, form, size) && given[kind] < entries[kind].count)
		{
			entered[kind][given[kind]] = named;
			named->entry = entries[kind].places[given[kind]++];
		}
	return named->entry;
}

/* What a test learns from outside of its program, each with the state it had when the test looked: a later start runs the
   test again only when one of them has changed (InputMark). A file the test wrote before it looked is no input. What has
   no state to compare, as the time, a random number, a tool or C code, leaves the test without such a list */
static int isNoting;
static const char* volatile unknown_input;
static char first_folder[4096];
static const struct { const char* name; char kind; } looks[] = {
	{ "file_exists", 'e' }, { "file_length", 'f' }, { "file_modified", 'm' }, { "file_readtext", 'f' },
	{ "file_readbytes", 'f' }, { "file_read_lines", 'f' }, { "file_append", 'f' }, { "file_writetext", 'w' },
	{ "file_writelines", 'w' }, { "file_writebytes", 'w' }, { "file_inmemory", 'w' }, { "file_delete", 'x' },
	{ "file_rename", 'r' }, { "directory_exists", 'd' }, { "directory_files", 'l' }, { "directory_directories", 'g' },
	{ "directory_create", 'k' }, { "directory_delete", 'z' }, { "directory_change", 'd' }, { "directory_current", 'c' },
	{ "process_variable", 'v' }, { "process_changevariable", 'h' }, { "system_locale", 's' },
	{ "process_operatingsystem", 0 }, { "process_isinterpreted", 0 }, { "process_istesting", 0 }, { "process_edits", 0 },
	{ "process_wait", 0 }, { "process_collect", 0 }, { "testbudget_start", 0 }, { "testbudget_finish", 0 },
	{ "testbudget_entered", 0 }, { "testbudget_left", 0 }, { "testbudget_expired", 0 }, { "testbudget_isredirected", 0 },
	{ "testbudget_isstopped", 0 }, { "testbudget_variant", 0 }, { "testbudget_watch", 0 }, { "testbudget_rest", 0 },
	{ "testbudget_hold", 0 }, { "testbudget_tells", 0 }, { "testbudget_repays", 0 }, { "testbudget_confine", 0 } };
static const char* const outsides[] = { "file_", "directory_", "process_", "system_", "time_", "library_", "socket_", "http_",
	"memo_", "number_random", "random_", "testbudget_", "phases_", "constantcache_", "sampler_", "frameslots_", "strict_",
	"gpu_hostavailable", "gpu_hosttotal", "gpu_freed" };
/* how a function looks outside: 0 not at all, ? in a way that can not be compared later */
static char look_of(const method* named)
{
	const char* name = named->name;
	if (named->linked)
		return watched[named->linked - 1] ? 0 : '?';
	if (strncmp(name, "strict_", 7))
		return 0;
	for (size_t index = 0; index < sizeof looks / sizeof *looks; index++)
		if (!strcmp(name + 7, looks[index].name))
			return looks[index].kind;
	for (size_t index = 0; index < sizeof outsides / sizeof *outsides; index++)
		if (!strncmp(name + 7, outsides[index], strlen(outsides[index])))
			return '?';
	return 0;
}
/* the names already noted, e and a path for its state, o and a path for one the test made itself */
static struct { char** names; uint32_t slots, used; char* lines; size_t size, room; } notes;
static int noting_now;
static void begin_note(void) { while (__atomic_exchange_n(&noting_now, 1, __ATOMIC_ACQUIRE)) while (__atomic_load_n(&noting_now, __ATOMIC_RELAXED)) ; }
static void end_note(void) { __atomic_store_n(&noting_now, 0, __ATOMIC_RELEASE); }
static char** note_place(const char* name)
{
	uint32_t slot = hashed(name, strlen(name)) & (notes.slots - 1);
	while (notes.names[slot] && strcmp(notes.names[slot], name))
		slot = (slot + 1) & (notes.slots - 1);
	return notes.names + slot;
}
/* false when it was noted before */
static int note_name(const char* name)
{
	if (notes.used >= notes.slots / 2)
	{
		char** old = notes.names;
		uint32_t slots = notes.slots;
		notes.slots = slots ? slots * 2 : 1024;
		notes.names = (char**)calloc(notes.slots, sizeof(char*));
		for (uint32_t index = 0; index < slots; index++)
			if (old[index])
				*note_place(old[index]) = old[index];
		free(old);
	}
	char** place = note_place(name);
	if (*place)
		return 0;
	*place = strdup(name);
	notes.used++;
	return 1;
}
static int note_once(char kind, const char* path)
{
	char name[4100];
	snprintf(name, sizeof name, "%c%s", kind, path);
	begin_note();
	int isNew = note_name(name);
	end_note();
	return isNew;
}
static int is_noted(char kind, const char* path)
{
	char name[4100];
	snprintf(name, sizeof name, "%c%s", kind, path);
	begin_note();
	int isKnown = notes.slots && *note_place(name) != 0;
	end_note();
	return isKnown;
}
static void note_line(const char* line, size_t size)
{
	begin_note();
	if (notes.size + size + 2 > notes.room)
	{
		notes.room = (notes.size + size) * 2 + 4096;
		notes.lines = (char*)realloc(notes.lines, notes.room);
	}
	memcpy(notes.lines + notes.size, line, size);
	notes.size += size;
	notes.lines[notes.size++] = '\n';
	notes.lines[notes.size] = 0;
	end_note();
}
#define NOTED(...) do { char line[8300]; int size = snprintf(line, sizeof line, __VA_ARGS__); \
	if (size < (int)sizeof line) note_line(line, (size_t)size); else unknown_input = "a path that is too long"; } while (0)
#define SUMMED(sum, letter) ((sum) * 65599u + (unsigned char)(letter))
static void* runtime_of(const char* name) { return find_method(name, strlen(name))->address; }
/* the bytes of a text or of a part of one, false when it does not fit or has a letter that ends a note */
static int note_text(double text, char* room, size_t limit)
{
	const char* (*data)(double) = (const char* (*)(double))runtime_of("strict_text_data");
	int64_t (*length)(double) = (int64_t (*)(double))runtime_of("strict_text_size");
	int64_t size = data && length ? length(text) : -1;
	if (size < 0 || (size_t)size >= limit)
		return 0;
	memcpy(room, data(text), (size_t)size);
	room[size] = 0;
	return strlen(room) == (size_t)size && !strpbrk(room, "\t\r\n");
}
/* the whole path with / between its folders, small letters where the system does not tell them apart */
static int whole_path(const char* path, char* room, size_t limit)
{
	char full[8300];
	int isWhole = *path == '/' || *path == '\\' || (*path && path[1] == ':');
	if (isWhole)
		snprintf(full, sizeof full, "%s", path);
	else
	{
		if (!getcwd(full, 4096))
			return 0;
		snprintf(full + strlen(full), sizeof full - strlen(full), "/%s", path);
		if (note_once('c', ""))
			NOTED("c\t%s", first_folder);
	}
	size_t used = 0;
	for (const char* at = full; *at && used + 2 < limit;)
	{
		size_t size = 0;
#if defined(_WIN32)
		while (at[size] && at[size] != '/' && at[size] != '\\')
#else
		while (at[size] && at[size] != '/')
#endif
			size++;
		if (size == 2 && at[0] == '.' && at[1] == '.' && used)
			while (used && room[--used] != '/') ;
		else if ((size && !(size == 1 && *at == '.')) || at == full)
		{
			if (at != full)
				room[used++] = '/';
			for (size_t index = 0; index < size && used + 2 < limit; index++)
#if defined(_WIN32)
				room[used++] = at[index] >= 'A' && at[index] <= 'Z' ? (char)(at[index] + 32) : at[index];
#else
				room[used++] = at[index];
#endif
		}
		at += size + (at[size] != 0);
	}
	room[used] = 0;
	return used + 2 < limit;
}
static int64_t micros(double seconds) { return (int64_t)floor(seconds * 1000000); }
static double state_of(const char* function, const char* path)
{
	double (*asked)(double) = (double (*)(double))runtime_of(function);
	double (*text)(const char*) = (double (*)(const char*))runtime_of("strict_text_from");
	return asked && text ? asked(text(path)) : 0;
}
static int is_there(const char* path) { return state_of("strict_file_exists", path) == 1; }
static int is_folder(const char* path)
{
	double (*asked)(double, double) = (double (*)(double, double))runtime_of("strict_directory_exists");
	double (*text)(const char*) = (double (*)(const char*))runtime_of("strict_text_from");
	return asked && text && asked(0, text(path)) == 1;
}
static int is_below_deleted(const char* path)
{
	char above[4100];
	snprintf(above, sizeof above, "%s", path);
	for (char* at = strrchr(above, '/'); at && at > above; at = strrchr(above, '/'))
	{
		*at = 0;
		if (is_noted('z', above))
			return 1;
	}
	return 0;
}
/* what the test made itself, or what is missing below a folder it deleted */
static int is_own_path(const char* path)
{
	return is_noted('o', path) || (is_below_deleted(path) && !is_there(path) && !is_folder(path));
}
/* files up to this size are compared by their bytes when only their time is another one, a test may write them again */
#define COMPARED 262144
static void note_file(char kind, const char* path)
{
	if (is_own_path(path) || !note_once(kind, path))
		return;
	int isThere = is_there(path);
	if (kind == 'e')
	{
		NOTED("e\t%s\t%d", path, isThere);
		return;
	}
	int64_t changed = isThere ? micros(state_of("strict_file_modified", path)) : 0;
	if (kind == 'm')
	{
		NOTED("m\t%s\t%lld", path, (long long)changed);
		return;
	}
	int64_t length = isThere ? (int64_t)state_of("strict_file_length", path) : 0, sum = -1;
	/* a file just written can change again within the same tick of the clock, its bytes are compared then */
	if (isThere && (double)time(0) - (double)changed / 1000000 < 2)
		changed = 1;
	FILE* file = isThere && length <= COMPARED ? strict_open(path, "rb") : 0;
	if (file)
	{
		uint32_t made = 5381;
		int64_t count = 0;
		for (int letter = fgetc(file); letter != EOF; letter = fgetc(file), count++)
			made = SUMMED(made, letter);
		fclose(file);
		sum = count == length ? (int64_t)made : -1;
	}
	NOTED("f\t%s\t%lld\t%lld\t%lld", path, (long long)changed, (long long)length, (long long)sum);
}
/* the files or folders of a folder without the ones the test made before, those are named behind the sum of the others */
static void note_list(char kind, const char* folder, const char* pattern)
{
	char name[8300];
	snprintf(name, sizeof name, "%s\t%s", folder, pattern);
	double (*text)(const char*) = (double (*)(const char*))runtime_of("strict_text_from");
	double (*files)(double, double, double) = (double (*)(double, double, double))runtime_of("strict_directory_files");
	double (*folders)(double, double) = (double (*)(double, double))runtime_of("strict_directory_directories");
	if (!note_once(kind, name))
		return;
	cell found = { kind == 'l' ? files(0, text(folder), text(pattern)) : folders(0, text(folder)) };
	uint64_t count = is_failure(found) ? 0 : strict_count(found.d);
	const double* items = count ? strict_items(found.d) : 0;
	if (is_failure(found) || (count && !items))
	{
		unknown_input = "a folder that can not be read";
		return;
	}
	uint32_t sum = 5381;
	size_t size = 0, room = 4096;
	char* own = (char*)malloc(room);
	*own = 0;
	for (uint64_t index = 0; index < count; index++)
	{
		char entry[4100], path[4100];
		if (!note_text(items[index], entry, sizeof entry) || !whole_path(entry, path, sizeof path))
		{
			unknown_input = "a name that can not be noted";
			break;
		}
		if (!is_noted('o', path))
		{
			for (const char* at = entry; *at; at++)
				sum = SUMMED(sum, *at);
			sum = SUMMED(sum, '\n');
			continue;
		}
		size_t length = strlen(path);
		if (size + length + 2 > room)
			own = (char*)realloc(own, room = (room + length) * 2);
		own[size++] = '\t';
		memcpy(own + size, path, length + 1);
		size += length;
	}
	char* line = (char*)malloc(size + sizeof name + 64);
	int start = snprintf(line, sizeof name + 64, "%c\t%s\t%u", kind, name, sum);
	memcpy(line + start, own, size);
	note_line(line, (size_t)start + size);
	free(line);
	free(own);
}
static void note_variable(const char* name)
{
	if (!note_once('v', name))
		return;
	const char* value = getenv(name);
	uint32_t sum = 5381;
	for (const char* at = value ? value : ""; *at; at++)
		sum = SUMMED(sum, *at);
	NOTED("v\t%s\t%u", name, sum);
}
static void note_locale(void)
{
	char text[4100];
	double (*asked)(double) = (double (*)(double))runtime_of("strict_system_locale");
	if (note_once('s', "") && note_text(asked(0), text, sizeof text))
		NOTED("s\t%s", text);
}
/* C code of a project comes to the outside only through the functions its library takes from the system. Those that
   compute, keep memory or let threads wait are inner ones, each other one gets a few bytes of code before it that set a
   mark: a test is without a list of inputs only when it really came to such a function */
static const char* const spoken[] = { "CompareStringEx", "CompareStringW", "GetLocaleInfoEx", "GetLocaleInfoW",
	"GetUserDefaultLCID", "GetUserDefaultLocaleName", "LCMapStringEx", "LCMapStringW" };
typedef struct { void* target; const char* name; int64_t isReached; } passage;
/* the last ones are for the functions C code asks for by their names */
static struct { passage* first; int64_t count; } passages[LIBRARIES + 1];
static int is_listed(const char* name, const char* const* names, size_t count)
{
	for (size_t index = 0; index < count; index++)
		if (!strcmp(name, names[index]))
			return 1;
	return 0;
}
#define LISTED(name, names) is_listed(name, names, sizeof names / sizeof *names)
#if defined(_WIN32) && defined(__x86_64__)
static const char* const inner[] = { "AcquireSRWLockExclusive", "AcquireSRWLockShared", "BCryptCloseAlgorithmProvider",
	"BCryptHash", "BCryptOpenAlgorithmProvider", "CloseHandle", "CreateEventA", "CreateEventW", "CreateSemaphoreA",
	"CreateSemaphoreW", "CreateThread", "CryptBinaryToStringA", "DecodePointer", "DeleteCriticalSection", "EncodePointer",
	"EnterCriticalSection", "ExitThread", "FlsAlloc", "FlsFree", "FlsGetValue", "FlsSetValue", "FreeEnvironmentStringsW",
	"GetACP", "GetCPInfo", "GetCurrentProcess", "GetCurrentThread", "GetCurrentThreadId", "GetLastError", "GetModuleHandleA",
	"GetModuleHandleExW", "GetModuleHandleW", "GetOEMCP",
	"GetProcessHeap", "GetStringTypeW", "GlobalAlloc", "GlobalFree", "GlobalLock", "GlobalUnlock", "HeapAlloc", "HeapFree",
	"HeapReAlloc", "HeapSize", "InitializeConditionVariable", "InitializeCriticalSection",
	"InitializeCriticalSectionAndSpinCount", "InitializeCriticalSectionEx", "InitializeSListHead", "InitializeSRWLock",
	"InterlockedFlushSList", "InterlockedPushEntrySList", "IsProcessorFeaturePresent", "IsValidCodePage",
	"LeaveCriticalSection", "MultiByteToWideChar", "OffsetRect", "PtInRect", "QueryPerformanceFrequency", "RaiseException",
	"ReleaseSRWLockExclusive", "ReleaseSRWLockShared", "ReleaseSemaphore", "ResetEvent", "RtlCaptureContext",
	"RtlLookupFunctionEntry", "RtlPcToFileHeader", "RtlUnwind", "RtlUnwindEx", "RtlVirtualUnwind", "SetEvent",
	"SetLastError", "SetRect", "SetThreadPriority", "Sleep", "SleepConditionVariableCS", "SleepConditionVariableSRW",
	"SwitchToThread", "TlsAlloc", "TlsFree", "TlsGetValue", "TlsSetValue", "TryEnterCriticalSection", "VerSetConditionMask",
	"VirtualAlloc", "VirtualFree", "VirtualProtect", "WaitForMultipleObjects", "WaitForSingleObject", "WaitOnAddress",
	"WakeAllConditionVariable", "WakeByAddressAll", "WakeByAddressSingle", "WakeConditionVariable", "WideCharToMultiByte",
	"wglGetCurrentContext", "wglGetProcAddress" };
static DWORD WINAPI seen_variable(const char* name, char* value, DWORD size)
{
	if (isNoting && name)
		note_variable(name);
	return GetEnvironmentVariableA(name, value, size);
}
static int is_code(const void* place)
{
	MEMORY_BASIC_INFORMATION found;
	return VirtualQuery(place, &found, sizeof found) && found.Protect & (PAGE_EXECUTE | PAGE_EXECUTE_READ |
		PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY);
}
#define PASSAGE 16
/* mov byte [rip + mark], 1 and jmp [rip + target], all registers stay as they are */
static void write_passage(unsigned char* code, const passage* to)
{
	int32_t mark = (int32_t)((const char*)&to->isReached - (const char*)(code + 7));
	int32_t target = (int32_t)((const char*)&to->target - (const char*)(code + 13));
	code[0] = 0xC6;
	code[1] = 0x05;
	memcpy(code + 2, &mark, 4);
	code[6] = 1;
	code[7] = 0xFF;
	code[8] = 0x25;
	memcpy(code + 9, &target, 4);
}
/* room for passages, their code is written at once and is not changed later. The code lies before them */
static passage* make_passages(size_t count, unsigned char** code)
{
	size_t coded = (count * PASSAGE + 4095) & ~(size_t)4095;
	*code = (unsigned char*)VirtualAlloc(0, coded + count * sizeof(passage), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
	if (!*code)
		return 0;
	passage* made = (passage*)(*code + coded);
	for (size_t index = 0; index < count; index++)
		write_passage(*code + index * PASSAGE, made + index);
	DWORD before;
	return VirtualProtect(*code, coded, PAGE_EXECUTE_READ, &before) ? made : 0;
}
#define FOUND 1024
static unsigned char* found_code;
/* a function C code asks for by its name counts when it is called */
static FARPROC WINAPI seen_address(HMODULE library, const char* name)
{
	FARPROC address = GetProcAddress(library, name);
	if (!isNoting || !address || ((uintptr_t)name >> 16 && LISTED(name, inner)))
		return address;
	if (!((uintptr_t)name >> 16) || !is_code((void*)address))
	{
		unknown_input = "GetProcAddress";
		return address;
	}
	begin_note();
	if (!passages[LIBRARIES].first)
		passages[LIBRARIES].first = make_passages(FOUND, &found_code);
	passage* first = passages[LIBRARIES].first;
	int64_t count = passages[LIBRARIES].count, at = 0;
	while (first && at < count && first[at].target != (void*)address)
		at++;
	if (first && at == count && count < FOUND)
	{
		first[at] = (passage){ (void*)address, strdup(name), 0 };
		passages[LIBRARIES].count++;
	}
	end_note();
	if (first && at < FOUND)
		return (FARPROC)(void*)(found_code + at * PASSAGE);
	unknown_input = "GetProcAddress";
	return address;
}
/* the parts of Windows are always there, whether another library is there is an input */
static const char* const parts_of_windows[] = { "api-ms-", "ext-ms-", "kernel", "ntdll", "opengl32.dll" };
static int is_windows(const char* name)
{
	for (size_t index = 0; index < sizeof parts_of_windows / sizeof *parts_of_windows; index++)
		if (!_strnicmp(name, parts_of_windows[index], strlen(parts_of_windows[index])))
			return 1;
	return 0;
}
static HMODULE WINAPI seen_module(const char* name)
{
	if (!is_windows(name))
		unknown_input = "LoadLibraryA";
	return LoadLibraryA(name);
}
static HMODULE WINAPI seen_library(const wchar_t* name, HANDLE file, DWORD flags)
{
	char narrow[260];
	if (!WideCharToMultiByte(CP_UTF8, 0, name, -1, narrow, sizeof narrow, 0, 0) || !is_windows(narrow))
		unknown_input = "LoadLibraryExW";
	return LoadLibraryExW(name, file, flags);
}
/* what is only shown is no input */
static BOOL WINAPI seen_write(HANDLE file, const void* bytes, DWORD size, DWORD* written, OVERLAPPED* later)
{
	if (file != GetStdHandle(STD_ERROR_HANDLE) && file != GetStdHandle(STD_OUTPUT_HANDLE))
		unknown_input = "WriteFile";
	return WriteFile(file, bytes, size, written, later);
}
/* whether a file or folder is there. This can come from any thread of the C code, so no function of the runtime is used.
   False for a state that says more, or when it is not told why nothing was found */
static int note_presence(const char* name, DWORD state)
{
	char path[4100];
	DWORD usual = FILE_ATTRIBUTE_ARCHIVE | FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_NORMAL |
		FILE_ATTRIBUTE_NOT_CONTENT_INDEXED, error = GetLastError();
	int isMissing = state == INVALID_FILE_ATTRIBUTES, isFolder = !isMissing && (state & FILE_ATTRIBUTE_DIRECTORY);
	if (isMissing ? error != ERROR_FILE_NOT_FOUND && error != ERROR_PATH_NOT_FOUND : (state & ~usual) != 0)
		return 0;
	if (!*name || strpbrk(name, "\t\r\n") || !whole_path(name, path, sizeof path))
		return 0;
	if (is_noted('o', path) || (isMissing && is_below_deleted(path)))
		return 1;
	if (note_once('e', path))
		NOTED("e\t%s\t%d", path, !isMissing && !isFolder);
	if (note_once('d', path))
		NOTED("d\t%s\t%d", path, isFolder);
	return 1;
}
static void note_wide(const wchar_t* name, DWORD state, const char* asked)
{
	char narrow[4100];
	DWORD error = GetLastError();
	int isShort = !isNoting || WideCharToMultiByte(CP_UTF8, 0, name, -1, narrow, sizeof narrow, 0, 0);
	SetLastError(error);
	if (isNoting && (!isShort || !note_presence(narrow, state)))
		unknown_input = asked;
	SetLastError(error);
}
static DWORD WINAPI seen_state(const wchar_t* name)
{
	DWORD state = GetFileAttributesW(name);
	note_wide(name, state, "GetFileAttributesW");
	return state;
}
/* the times and the size of a file that is there are more than its presence */
static BOOL WINAPI seen_details(const wchar_t* name, GET_FILEEX_INFO_LEVELS level, void* told)
{
	BOOL isFound = GetFileAttributesExW(name, level, told);
	if (isFound)
		unknown_input = "GetFileAttributesExW";
	else
		note_wide(name, INVALID_FILE_ATTRIBUTES, "GetFileAttributesExW");
	return isFound;
}
/* only that a file to be read is missing can be compared later, what is read from it or written is not followed */
static HANDLE WINAPI seen_wide_open(const wchar_t* name, DWORD access, DWORD share, SECURITY_ATTRIBUTES* security, DWORD way,
	DWORD flags, HANDLE like)
{
	HANDLE file = CreateFileW(name, access, share, security, way, flags, like);
	if (file == INVALID_HANDLE_VALUE && way == OPEN_EXISTING)
		note_wide(name, INVALID_FILE_ATTRIBUTES, "CreateFileW");
	else
		unknown_input = "CreateFileW";
	return file;
}
static HANDLE WINAPI seen_open(const char* name, DWORD access, DWORD share, SECURITY_ATTRIBUTES* security, DWORD way,
	DWORD flags, HANDLE like)
{
	HANDLE file = CreateFileA(name, access, share, security, way, flags, like);
	wchar_t wide[4100];
	DWORD error = GetLastError();
	int isShort = file == INVALID_HANDLE_VALUE && way == OPEN_EXISTING && MultiByteToWideChar(CP_ACP, 0, name, -1, wide, 4100);
	SetLastError(error);
	if (isShort)
		note_wide(wide, INVALID_FILE_ATTRIBUTES, "CreateFileA");
	else
		unknown_input = "CreateFileA";
	SetLastError(error);
	return file;
}
/* where the program is, the library of a project has another name in each build */
static DWORD WINAPI seen_program(HMODULE module, wchar_t* path, DWORD limit)
{
	char narrow[4100];
	DWORD size = GetModuleFileNameW(module, path, limit), error = GetLastError();
	if (module || !size || size >= limit || !WideCharToMultiByte(CP_UTF8, 0, path, -1, narrow, sizeof narrow, 0, 0))
		unknown_input = "GetModuleFileNameW";
	else if (isNoting && note_once('p', ""))
		NOTED("p\t%s", narrow);
	SetLastError(error);
	return size;
}
static const struct { const char* name; void* place; } seen[] = { { "CreateFileA", (void*)seen_open },
	{ "CreateFileW", (void*)seen_wide_open }, { "GetEnvironmentVariableA", (void*)seen_variable },
	{ "GetFileAttributesExW", (void*)seen_details }, { "GetFileAttributesW", (void*)seen_state },
	{ "GetModuleFileNameW", (void*)seen_program }, { "GetProcAddress", (void*)seen_address },
	{ "LoadLibraryA", (void*)seen_module }, { "LoadLibraryExW", (void*)seen_library }, { "WriteFile", (void*)seen_write } };
static void* seen_instead(const char* name, void* entry)
{
	for (size_t index = 0; index < sizeof seen / sizeof *seen; index++)
		if (!strcmp(name, seen[index].name))
			return seen[index].place;
	return entry;
}
static char watch_library(int at)
{
	char* base = (char*)libraries[at];
	const IMAGE_NT_HEADERS* head = (const IMAGE_NT_HEADERS*)(base + ((const IMAGE_DOS_HEADER*)base)->e_lfanew);
	const IMAGE_DATA_DIRECTORY* listed = head->OptionalHeader.DataDirectory + IMAGE_DIRECTORY_ENTRY_IMPORT;
	if (!listed->VirtualAddress)
		return 1;
	const IMAGE_IMPORT_DESCRIPTOR* first = (const IMAGE_IMPORT_DESCRIPTOR*)(base + listed->VirtualAddress);
	size_t count = 0;
	for (const IMAGE_IMPORT_DESCRIPTOR* from = first; from->Name; from++)
	{
		if (!from->OriginalFirstThunk)
			return 0;
		for (const IMAGE_THUNK_DATA* name = (const IMAGE_THUNK_DATA*)(base + from->OriginalFirstThunk); name->u1.AddressOfData;)
			name++, count++;
	}
	unsigned char* code;
	passage* made = make_passages(count, &code);
	if (!made)
		return 0;
	int64_t used = 0;
	for (const IMAGE_IMPORT_DESCRIPTOR* from = first; from->Name; from++)
	{
		const IMAGE_THUNK_DATA* named = (const IMAGE_THUNK_DATA*)(base + from->OriginalFirstThunk);
		void** place = (void**)(base + from->FirstThunk);
		for (; named->u1.AddressOfData; named++, place++)
		{
			const char* name = IMAGE_SNAP_BY_ORDINAL(named->u1.Ordinal) ? base + from->Name :
				((const IMAGE_IMPORT_BY_NAME*)(base + named->u1.AddressOfData))->Name;
			if (LISTED(name, inner))
				continue;
			DWORD before;
			made[used] = (passage){ *place, name, 1 };
			if (is_code(*place) && VirtualProtect(place, sizeof *place, PAGE_READWRITE, &before))
			{
				made[used].isReached = 0;
				*place = seen_instead(name, code + used * PASSAGE);
				VirtualProtect(place, sizeof *place, before, &before);
			}
			used++;
		}
	}
	passages[at].first = made;
	passages[at].count = used;
	return 1;
}
#else
static char watch_library(int at) { return 0; }
#endif
/* what the C code came to until now */
static void note_passages(void)
{
	static char reached[512];
	size_t size = 0;
	for (int at = 0; at <= LIBRARIES; at++)
		for (int64_t index = 0; index < passages[at].count; index++)
		{
			const passage* from = passages[at].first + index;
			if (from->isReached && LISTED(from->name, spoken))
				note_locale();
			else if (from->isReached && size + strlen(from->name) + 2 < sizeof reached)
				size += (size_t)sprintf(reached + size, size ? " %s" : "%s", from->name);
		}
	if (size && !unknown_input)
		unknown_input = reached;
}
static NOT_INLINE void note_look(const method* named, cell first, cell second)
{
	char kind = look_of(named), text[4100], path[4100], pattern[4100] = "";
	if (!isNoting || unknown_input)
		return;
	if (kind == '?')
	{
		unknown_input = named->name;
		return;
	}
	if (kind == 'c')
	{
		if (note_once('c', ""))
			NOTED("c\t%s", first_folder);
		return;
	}
	if (kind == 's')
	{
		note_locale();
		return;
	}
	int isFile = !strncmp(named->name, "strict_file_", 12);
	cell given = isFile ? first : second;
	if (is_failure(given))
		return;
	if (!note_text(given.d, text, sizeof text))
	{
		unknown_input = "a name that can not be noted";
		return;
	}
	if (kind == 'h')
		note_once('v', text);
	else if (kind == 'v')
		note_variable(text);
	if (kind == 'v' || kind == 'h')
		return;
	if (!whole_path(text, path, sizeof path))
	{
		unknown_input = "a path that is too long";
		return;
	}
	if (kind == 'e' || kind == 'f' || kind == 'm')
		note_file(kind, path);
	else if (kind == 'x')
		note_file('e', path);
	else if (kind == 'd' || kind == 'z')
	{
		if (!is_own_path(path) && note_once('d', path))
			NOTED("d\t%s\t%d", path, is_folder(path));
	}
	if (kind == 'w' || kind == 'x' || kind == 'k')
		note_once('o', path);
	else if (kind == 'z')
	{
		note_once('o', path);
		note_once('z', path);
	}
	else if (kind == 'r')
	{
		note_file('f', path);
		note_once('o', path);
		if (is_failure(second) || !note_text(second.d, text, sizeof text) || !whole_path(text, path, sizeof path))
			unknown_input = "a name that can not be noted";
		else
		{
			note_file('e', path);
			note_once('o', path);
		}
	}
	else if (kind == 'g')
		note_list(kind, path, pattern);
	else if (kind == 'l')
		note_list(kind, path, pattern);
}
HANDLER(note) { note_look((const method*)READ(0).p, READ(1), READ(2)); NEXT(3); }
/* From now on methods are made with a step before each call that looks outside */
STRICT_EXPORT double StepCode_Note(double self)
{
	if (!getcwd(first_folder, sizeof first_folder))
		unknown_input = "the folder of the program";
	isNoting = 1;
	return 1;
}
/* All a test has looked at, one a line, or why this is not known */
STRICT_EXPORT double StepCode_Noted(double self)
{
	static char* told;
	note_passages();
	const char* reason = unknown_input;
	free(told);
	told = (char*)malloc(notes.size + (reason ? strlen(reason) : 0) + 16);
	if (reason)
		sprintf(told, "unknown\t%s", reason);
	else
		sprintf(told, "inputs\n%s", notes.lines ? notes.lines : "");
	isNoting = 0;
	return strict_text_result(told);
}
/* How a function of the runtime looks outside, see looks */
STRICT_EXPORT double StepCode_Look(double self, double name)
{
	static _Thread_local char kind[2];
	kind[0] = look_of(find_method(strict_text(name), strlen(strict_text(name))));
	return strict_text_result(kind);
}

typedef struct { cell* code; cell* pool; int64_t* starts; int64_t* jumping; int64_t* heads; int64_t used, cells, first; int pooled;
	const method* owned[80]; int named, isLocal, isTelling; const method* looking; const char* refused; char problem[160];
	int64_t lead, low, high; } assembly;
static int refuse(assembly* made, const char* reason, const char* at)
{
	size_t length = strlen(reason);
	memcpy(made->problem, reason, length);
	for (int index = 0; index < 60 && at[index] && at[index] != '\n'; index++)
		made->problem[length++] = at[index];
	made->problem[length] = 0;
	return 0;
}
/* a constant is kept once for each method, its place has the highest bit set */
static int pooled(assembly* made, cell value)
{
	for (int index = made->pooled - 1; index >= 0 && index >= made->pooled - 64; index--)
		if (made->pool[index].i == value.i)
			return index | 0x8000;
	made->pool[made->pooled] = value;
	return made->pooled++ | 0x8000;
}
static int64_t whole_number(const char* text)
{
	int isNegative = *text == '-';
	uint64_t number = 0;
	for (text += isNegative; *text >= '0' && *text <= '9'; text++)
		number = number * 10 + (uint64_t)(*text - '0');
	return (int64_t)(isNegative ? 0 - number : number);
}
/* Up to 15 digits with or without a point: both parts are exact, so their quotient is the right number */
static double decimal(const char* text, const char* end)
{
	static const double tens[] = { 1, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15 };
	const char* digits = text + (*text == '-');
	const char* at = digits;
	const char* point = 0;
	int64_t number = 0;
	for (; at < end && at - digits < 16 && ((*at >= '0' && *at <= '9') || (*at == '.' && !point)); at++)
		if (*at == '.')
			point = at;
		else
			number = number * 10 + (*at - '0');
	if (at < end || at - digits - (point != 0) > 15)
		return strtod(text, 0);
	double value = point ? (double)number / tens[end - point - 1] : (double)number;
	return digits > text ? -value : value;
}
static int operand(assembly* made, const char* text, const char* end)
{
	cell value;
	if (*text == '$')
		value.i = text[1] == '0' && text[2] == 'x' ? (int64_t)strtoull(text + 1, 0, 16) : whole_number(text + 1);
	else if (*text == '~')
	{
		value.f = strtof(text + 1, 0);
		value.i = value.w;
	}
	else if (*text == '#' && text[1] == '0' && text[2] == 'x')
		value.i = (int64_t)strtoull(text + 1, 0, 16);
	else if (*text == '#')
		value.d = decimal(text + 1, end);
	else if (*text == '&')
	{
		const char* name = strchr(text, '@') + 1;
		method* named = find_method(name, (size_t)(end - name));
		value.p = made->isTelling ? (void*)named : entry_of(named, text + 1, (size_t)(name - text - 2));
		if (!value.p)
			made->refused = text;
	}
	else if (*text == '@')
	{
		method* named = find_method(text + 1, (size_t)(end - text - 1));
		if (named && !named->address && !named->local && !named->own && !named->body && !named->text)
			find_linked(named);
		value.p = named && named->address ? named->address : (void*)named;
		if (named && (named->local || named->own))
			made->isLocal = 1;
		if (isNoting && named && look_of(named))
			made->looking = named;
		if (named && (named->local || named->own))
			;
		else if (named && !named->address && made->named < 80)
			made->owned[made->named++] = named;
	}
	else
		return (int)whole_number(text);
	return pooled(made, value);
}
/* A call of a method that has steps goes to them, a compiled function is called with the form of its inputs */
static int is_own(const assembly* made, const uint16_t* places, int count)
{
	const method* callee = count > 1 && places[1] & 0x8000 ? (const method*)made->pool[places[1] & 0x7FFF].p : 0;
	for (int index = 0; callee && index < made->named; index++)
		if (made->owned[index] == callee)
			return 1;
	return 0;
}
/* a value of a thread is asked for just before the step that uses it, in a cell behind all the others */
static uint16_t ask_local(assembly* made, uint16_t place, int count)
{
	cell* start = made->code + made->used;
	start->p = (void*)find_step("local", 5)->run;
	((uint16_t*)(start + 1))[0] = (uint16_t)(made->first + count);
	((uint16_t*)(start + 1))[1] = place;
	made->used += WORDS(2);
	if (made->first + count >= made->cells)
		made->cells = made->first + count + 1;
	return (uint16_t)(made->first + count);
}
/* the first cell no step of the text uses */
static int64_t free_cell(const char* text)
{
	int64_t most = 0;
	for (const char* at = text; *at; at++)
		if (*at == ' ' && at[1] >= '0' && at[1] <= '9' && whole_number(at + 1) >= most)
			most = whole_number(at + 1) + 1;
	return most;
}
/* the step of its own for a call of a function compiled code has inside of it, else the step as it is */
static const known* quicker(const assembly* made, const known* one, const char* at, size_t size, uint16_t function)
{
	const void* called = function & 0x8000 ? made->pool[function & 0x7FFF].p : 0;
	for (size_t index = 0; called && index < sizeof quick / sizeof *quick; index++)
		if (strlen(quick[index].form) == size && !strncmp(quick[index].form, at, size)
			&& find_method(quick[index].function, strlen(quick[index].function))->address == called)
		{
			isWatching |= quick[index].step.run == do_ask;
			return &quick[index].step;
		}
	return one;
}
/* Two steps that follow each other are run by the first one when the second reads its result: a failure and the jump by
   it, a comparison and its number, a reference and the read through it. The second step stays for the steps that go to
   it from elsewhere */
#define NUMBERED(name) { do_##name, do_uitofp, do_##name##_number, 1 },
static const struct { handler first, second, joined; int place; } joins[] = {
	{ do_failure, do_if, do_failure_if, 0 }, { do_ptr, do_load, do_ptr_load, 1 },
	NUMBERED(oeq) NUMBERED(une) NUMBERED(olt) NUMBERED(ole) NUMBERED(ogt) NUMBERED(oge) NUMBERED(one) NUMBERED(uno)
	NUMBERED(ord) NUMBERED(eq) NUMBERED(ne) NUMBERED(slt) NUMBERED(sle) NUMBERED(sgt) NUMBERED(sge) NUMBERED(ult)
	NUMBERED(ule) NUMBERED(ugt) NUMBERED(uge) };
static void join(assembly* made, int64_t line, const known* one, const uint16_t* places)
{
	cell* last = line ? made->code + made->starts[line - 1] : 0;
	for (size_t index = 0; last && index < sizeof joins / sizeof *joins; index++)
		if ((handler)one->run == joins[index].second && (handler)last->p == joins[index].first
			&& last + 2 == made->code + made->used && ((const uint16_t*)(last + 1))[0] == places[joins[index].place])
			last->p = (void*)joins[index].joined;
}
/* the lines a loop goes back to */
static void find_heads(const assembly* made, const char* text)
{
	int64_t line = 0;
	for (const char* at = text; *at; line += *at++ == '\n')
		if (*at == '>' && whole_number(at + 1) <= line)
			made->heads[whole_number(at + 1)] = 1;
}
/* the step before a call that looks outside, a function whose address is taken may be called with anything */
static void note_step(assembly* made, const uint16_t* places, int count)
{
	cell none = { 0 }, named = { .p = (void*)made->looking };
	int isCalled = count > 1 && places[1] & 0x8000 && made->pool[places[1] & 0x7FFF].p == made->looking->address;
	if (!isCalled)
	{
		unknown_input = made->looking->name;
		return;
	}
	uint16_t empty = (uint16_t)pooled(made, none);
	cell* start = made->code + made->used;
	start->p = (void*)do_note;
	((uint16_t*)(start + 1))[0] = (uint16_t)pooled(made, named);
	((uint16_t*)(start + 1))[1] = count > 2 ? places[2] : empty;
	((uint16_t*)(start + 1))[2] = count > 3 ? places[3] : empty;
	made->used += WORDS(3);
}
static int assemble(assembly* made, const char* text)
{
	int64_t line = 0;
	int isLeading = 1;
	made->first = free_cell(text);
	if (isWatching)
		find_heads(made, text);
	for (const char* at = text; *at; line++)
	{
		const char* end = at;
		while (!is_end(*end))
			end++;
		const known* one = find_step(at, (size_t)(end - at));
		uint16_t places[84];
		int count = 0, jumps = 0, locals = 0;
		int32_t targets[2];
		made->named = 0;
		made->looking = 0;
		made->starts[line] = made->used;
		if (made->heads[line])
			made->code[made->used++].p = (void*)do_look;
		while (*end == ' ')
		{
			const char* from = ++end;
			while (!is_end(*end))
				end++;
			if (*from == '>' && jumps < 2)
				targets[jumps++] = (int32_t)whole_number(from + 1);
			else if (count < 80)
			{
				made->isLocal = 0;
				if (isWatching && !strncmp(from, "&d_iii@", 7))
					made->heads[line + 1] = 1;
				places[count] = (uint16_t)operand(made, from, end);
				if (made->isLocal)
					places[count] = ask_local(made, places[count], locals++);
				count++;
			}
		}
		if (made->refused)
			return refuse(made, "NoEntry: ", made->refused);
		for (int index = 0; index < count; index++)
			if (!(places[index] & 0x8000) && places[index] >= made->cells)
				made->cells = places[index] + 1;
		if (made->looking)
			note_step(made, places, count);
		if (count == 3 && !strncmp(at, "cell ", 5) && places[1] + places[2] > made->cells)
			made->cells = places[1] + places[2];
		if (!strncmp(at, "call_", 5) && count < 66 && is_own(made, places, count))
		{
			memmove(places + 3, places + 2, (size_t)(count - 2) * sizeof *places);
			places[2] = (uint16_t)(count++ - 2);
			one = isWatching ? &watching : &owning;
		}
		else if (!one && !strncmp(at, "call_", 5) && count > 2 && count <= LONGEST + 2)
		{
			memmove(places + 6, places + 2, (size_t)(count - 2) * sizeof *places);
			places[2] = (uint16_t)at[5];
			places[3] = (uint16_t)(count - 2);
			places[4] = places[5] = 0;
			for (int index = 0; index < count - 2; index++)
				places[4 + index / 16] |= (uint16_t)((at[7 + index] == 'd') << index % 16);
			count += 4;
			one = &longer;
		}
		if (!one)
			return refuse(made, "UnknownStep: ", at);
		if (!strncmp(at, "call_", 5) && count > 1 && one->run != do_own && one->run != do_own_look)
			one = quicker(made, one, at, (size_t)(strchr(at, ' ') - at), places[1]);
		if (jumps != one->jumps || (one->places >= 0 && count != one->places))
			return refuse(made, "WrongOperands: ", at);
		join(made, line, one, places);
		cell* start = made->code + made->used;
		start->p = (void*)one->run;
		memcpy(start + 1, places, (size_t)count * sizeof *places);
		made->jumping[line] = jumps ? made->used * 4 + jumps : 0;
		made->used += WORDS(count);
		/* the steps a method begins with that empty a cell, enter() does them all at once */
		isLeading = isLeading && one->run == do_mov && !(places[0] & 0x8000) && places[1] & 0x8000 && !made->pool[places[1] & 0x7FFF].i;
		if (isLeading)
		{
			made->low = made->lead && made->low < places[0] ? made->low : places[0];
			made->high = made->lead && made->high > places[0] ? made->high : places[0] + 1;
			made->lead = made->used;
		}
		if (jumps)
			memcpy(made->code + made->used++, targets, sizeof targets);
		at = *end ? end + 1 : end;
	}
	made->starts[line] = made->used;
	for (int64_t index = 0; index < line; index++)
	{
		int32_t* targets = (int32_t*)(made->code + made->starts[index + 1] - 1);
		for (int jump = 0; jump < made->jumping[index] % 4; jump++)
		{
			if (targets[jump] < 0 || targets[jump] >= line)
				return refuse(made, "JumpOutside", "");
			targets[jump] = (int32_t)(made->starts[targets[jump]] - made->jumping[index] / 4);
		}
	}
	return 1;
}
/* Names, entries and steps are made by one thread at a time */
static int making;
static void begin(void) { while (__atomic_exchange_n(&making, 1, __ATOMIC_ACQUIRE)) while (__atomic_load_n(&making, __ATOMIC_RELAXED)) ; }
static void end(void) { __atomic_store_n(&making, 0, __ATOMIC_RELEASE); }
/* A place all methods are made in, one after the other, it grows with the longest one */
static cell* making_place(size_t cells)
{
	static cell* place;
	static size_t held;
	if (cells > held)
	{
		free(place);
		held = cells * 2;
		place = (cell*)malloc(held * sizeof(cell));
	}
	return place;
}
static int assembled(assembly* made, const char* text, cell* place, size_t size, size_t lines, int isTelling)
{
	*made = (assembly){ place, place + 2 * size + 3 * lines };
	made->starts = (int64_t*)(made->pool + size + 1);
	made->jumping = made->starts + lines;
	made->heads = made->jumping + lines;
	made->isTelling = isTelling;
	memset(made->heads, 0, lines * sizeof(int64_t));
	return assemble(made, text) && made->pooled < 0x8000;
}
/* Makes the words of a method from its text, false with the problem when that is not possible */
static int make(method* stored, const char* source, char* problem)
{
	size_t size = strlen(source), lines = 2;
	for (size_t index = 0; index < size; index++)
		lines += source[index] == '\n';
	cell* place = making_place(3 * size + 6 * lines + 1);
	assembly made;
	int isTelling = stored == find_method("strict_places_fill", 18), wasWatching = isWatching;
	int isGood = assembled(&made, source, place, size, lines, isTelling);
	/* the runner of the tests is the first method that looks */
	if (isGood && isWatching != wasWatching)
		isGood = assembled(&made, source, place, size, lines, isTelling);
	if (!isGood)
	{
		memcpy(problem, made.problem, sizeof made.problem);
		return 0;
	}
	body* whole = (body*)malloc(sizeof(body) + (size_t)(made.used + made.pooled) * sizeof(cell));
	cell* code = (cell*)(whole + 1);
	memcpy(code, made.code, (size_t)made.used * sizeof(cell));
	memcpy(code + made.used, made.pool, (size_t)made.pooled * sizeof(cell));
	*whole = (body){ code, code + made.used, made.cells, code + made.lead, made.low, made.high };
	__atomic_store_n(&stored->body, whole, __ATOMIC_RELEASE);
	return 1;
}
/* Stores the steps of a method, one a line, and says what is wrong with them, nothing when they are complete */
STRICT_EXPORT double StepCode_Store(double self, double name, double text)
{
	static _Thread_local char problem[160];
	begin();
	int isGood = make(find_method(strict_text(name), strlen(strict_text(name))), strict_text(text), problem);
	end();
	return strict_text_result(isGood ? "" : problem);
}
static char lost[400];
/* The first call of a method: steps the compiler wrote and nobody can read are a fault of strict, the program ends */
static const body* prepare(method* named)
{
	char problem[400] = "NoSteps";
	begin();
	if (!named->body && !named->text && *lost)
		memcpy(problem, lost, sizeof problem);
	int isGood = named->body || (named->text && make(named, named->text, problem));
	if (isGood)
	{
		named->text = 0;
	}
	const body* made = named->body;
	end();
	if (isGood)
		return made;
	printf("Error: %s in %s\n", problem, named->name);
	fflush(stdout);
	exit(1);
	return 0;
}
/* Whether a compiled function or a placed value has this name */
STRICT_EXPORT double StepCode_IsCompiled(double self, double name)
{
	const method* found = find_method(strict_text(name), strlen(strict_text(name)));
	return found && (found->address || found->local) ? 1 : 0;
}
/* false when C code asks for a variable of the environment whose name is not known, see LibraryReads */
static int isRead = 1;
/* Opens a compiled library, C code beside a type is built into one: its functions are looked up when a step names them */
static int is_linked(const char* library)
{
#if defined(_WIN32)
	void* found = (void*)LoadLibraryA(library);
#elif defined(__wasm__)
	void* found = 0;
#else
	void* found = dlopen(library, RTLD_NOW);
#endif
	for (int index = 0; index < opened; index++)
		if (libraries[index] == found)
			return 1;
	if (found && opened < LIBRARIES)
	{
		libraries[opened] = found;
		watched[opened] = isNoting && isRead ? watch_library(opened) : 0;
		opened++;
	}
	return found != 0;
}
static uint64_t mixed(uint64_t left, uint64_t right)
{
	unsigned __int128 product = (unsigned __int128)left * right;
	return (uint64_t)product ^ (uint64_t)(product >> 64);
}
/* 128 bits for a text, equal ones mean that the steps written for it before are right for it now */
STRICT_EXPORT double StepCode_Digest(double self, double text)
{
	static _Thread_local char digest[33];
	const char* at = strict_text(text);
	size_t size = (size_t)strict_text_size(text);
	uint64_t first = 0x9E3779B97F4A7C15 ^ size, second = 0xC2B2AE3D27D4EB4F + size;
	for (size_t used = 0; used < size; used += 16)
	{
		uint64_t words[2] = { 0, 0 };
		memcpy(words, at + used, size - used < 16 ? size - used : 16);
		first = mixed(first ^ words[0], words[1] ^ 0xA0761D6478BD642F);
		second = mixed(second + words[1], words[0] ^ 0xE7037ED1A0B428DB) + first;
	}
	snprintf(digest, sizeof digest, "%016llx%016llx", (unsigned long long)mixed(first, 0x8EBC6AF09C88C6E3 ^ second),
		(unsigned long long)mixed(second, 0x589965CC75374CC3 ^ size));
	return strict_text_result(digest);
}
/* Runs a stored method with numbers as its inputs */
STRICT_EXPORT double StepCode_Enter(double self, double name, double inputs)
{
	cell values[64];
	int64_t count = (int64_t)strict_count(inputs);
	const double* numbers = strict_items(inputs);
	const method* found = find_method(strict_text(name), strlen(strict_text(name)));
	for (int64_t index = 0; index < count && index < 64 && numbers; index++)
		values[index].d = numbers[index];
	return found && (found->body || found->text) ? enter(found, values, count) : 0.0 / 0.0;
}
/* A compiler that writes no table of the runtime (StepTable) leaves this one, nothing runs in steps then */
STRICT_EXPORT __attribute__((weak)) double StepCode_Connect(double self)
{
	return 0;
}
/* The arguments a program is started with, the first is its name as in main of a compiled program */
static struct { char** texts; int count; } started;
STRICT_EXPORT double StepCode_Give(double self, double text)
{
	size_t size = (size_t)strict_text_size(text);
	char* kept = malloc(size + 1);
	char** texts = realloc(started.texts, (size_t)(started.count + 2) * sizeof(char*));
	if (texts)
		started.texts = texts;
	if (!kept || !texts)
		return strict_fail("NotEnoughMemory");
	memcpy(kept, strict_text(text), size);
	kept[size] = 0;
	texts[started.count++] = kept;
	texts[started.count] = 0;
	return started.count;
}
/* The first frames of the program that runs: a method that waits or loops until the program ends has its mark there.
   The place below is touched once, another thread can read it then whatever the program has used of it */
#define OUTERMOST 32768
static cell* outermost;
static int isFollowed;
static NOT_INLINE void find_outermost(void)
{
	volatile cell place[OUTERMOST];
	for (int64_t index = OUTERMOST - 1; index >= 0; index--)
		place[index].i = 0;
	__atomic_store_n(&outermost, (cell*)place, __ATOMIC_RELEASE);
}
/* Runs a stored main with the arguments given before */
STRICT_EXPORT double StepCode_Launch(double self, double name)
{
	const method* found = find_method(strict_text(name), strlen(strict_text(name)));
	cell values[2] = { { .i = started.count }, { .p = started.texts } };
	memset(&started, 0, sizeof started);
	if (isFollowed)
		find_outermost();
	return found && (found->body || found->text) ? enter(found, values, 2) : 0.0 / 0.0;
}
/* The end of the stack of this thread, 0 when it is not known or the thread is on another one now */
static const cell* stack_end(const cell* now)
{
#if defined(_WIN32)
	ULONG_PTR low, high;
	GetCurrentThreadStackLimits(&low, &high);
#elif defined(__APPLE__)
	uintptr_t high = (uintptr_t)pthread_get_stackaddr_np(pthread_self()), low = high - pthread_get_stacksize_np(pthread_self());
#elif defined(__linux__)
	pthread_attr_t kept;
	void* start = 0;
	size_t size = 0;
	if (pthread_getattr_np(pthread_self(), &kept))
		return 0;
	pthread_attr_getstack(&kept, &start, &size);
	pthread_attr_destroy(&kept);
	uintptr_t low = (uintptr_t)start, high = low + size;
#else
	uintptr_t low = 0, high = 0;
#endif
	return (uintptr_t)now >= low && (uintptr_t)now < high ? (const cell*)high : 0;
}
/* The methods of the program this thread is in when it ends with a fault, as strict_places_print names those of a
   compiled one: strict_places_fill of the program writes the place of each method, here beside the method itself */
#define DEEPEST 64
/* Added to the mark of a method that runs while a later one is taken: this run of it ends as it began */
#define LEFT 1
static int is_named(const method* one, const method* marked)
{
	while (one && one != marked)
		one = one->before;
	return one != 0;
}
static void told_places(void)
{
	cell here = { 0 };
	const cell* end = stack_end(&here);
	char problem[160];
	method* filling = find_method("strict_places_fill", 18);
	const cell* table = (const cell*)find_method("strict_places", 13)->address;
	if (!end || !table || (!filling->body && (!filling->text || !make(filling, filling->text, problem))))
		return;
	cell count = { enter(filling, &here, 0) };
	int told = 0;
	for (const cell* at = &here; at < end && told < DEEPEST; at++)
	{
		const method* marked = (const method*)((at->i ^ (int64_t)at) & ~(int64_t)LEFT);
		for (int64_t index = 0; index < count.i && marked; index++)
			if (is_named(table[2 * index].p, marked))
			{
				const char* place = table[2 * index + 1].p;
				printf("\tat %s in %s\n", place, place + strlen(place) + 1);
				told++;
				break;
			}
	}
}
/* The compiled functions and values of the runtime a step can name, the compiler writes them into every program that uses
   the steps (StepTable, StepCode_Connect). A name after ~ has a value for each thread, its address is asked for */
static int exchanged;
static double edits_done(double self)
{
	(void)self;
	return exchanged;
}
static double is_interpreted(double self)
{
	(void)self;
	return 1;
}
/* What a program calls besides the runtime: a Dictionary with a Byte as key empties its places at once */
static const struct { const char* name; void* place; } called[] = {
	{ "memcpy", (void*)memcpy }, { "memset", (void*)memset }, { "memcmp", (void*)memcmp }, { "malloc", (void*)malloc },
	{ "strict_process_edits", (void*)edits_done } };
STRICT_EXPORT void StepCode_Know(const char* names, void* const* addresses, int64_t count)
{
	for (int64_t index = 0; index < count; index++, names += strlen(names) + 1)
		if (*names == '~')
			find_method(names + 1, strlen(names + 1))->local = (void* (*)(void))addresses[index];
		else
			find_method(names, strlen(names))->address = addresses[index];
	/* Process.IsInterpreted: a program in steps was started by strict run, only the code of the runtime is compiled */
	names = "strict_process_isinterpreted";
	find_method(names, strlen(names))->address = (void*)is_interpreted;
	for (size_t index = 0; index < sizeof called / sizeof *called; index++)
		find_method(called[index].name, strlen(called[index].name))->address = called[index].place;
	/* a test in steps is watched like one in the older VM */
	find_method("strict_testbudget_start", 23)->address = find_method("strict_testbudget_watch", 23)->address;
	names = "strict_places_teller";
	void (*teller)(void (*)(void)) = (void (*)(void (*)(void)))find_method(names, strlen(names))->address;
	if (teller)
		teller(told_places);
}
static int digit(char letter) { return letter <= '9' ? letter - '0' : (letter & 0xDF) - 'A' + 10; }
/* Makes a value of the program: "bytes" with \\0A for one of them, 40 for that many empty bytes, else a number as in a step */
static size_t place_size(const char* text)
{
	return (*text >= '0' && *text <= '9' ? (size_t)atoll(text) : strlen(text)) + sizeof(cell);
}
static void* fill(char* place, const char* text)
{
	size_t size = strlen(text), used = 0;
	cell none[1];
	assembly made = { 0, none };
	if (*text == '"')
		for (const char* at = text + 1; at < text + size - 1; at++)
			if (*at == '\\' && at + 2 < text + size - 1)
			{
				place[used++] = (char)(digit(at[1]) * 16 + digit(at[2]));
				at += 2;
			}
			else
				place[used++] = *at;
	else if (*text == '#' || *text == '$')
	{
		operand(&made, text, text + size);
		*(cell*)place = none[0];
	}
	return place;
}
static void* placed(const char* text) { return fill((char*)calloc(place_size(text), 1), text); }
static int is_named_in(char** entries, const char* entry, size_t size)
{
	while (*entries && strncmp(*entries, entry, size))
		entries++;
	return *entries != 0;
}
static int set_variable(const char* entry, size_t size, const char* text)
{
	char* name = strdup(entry);
	name[size - 1] = 0;
#ifdef _WIN32
	int isSet = _putenv_s(name, text ? text : "") == 0;
#else
	int isSet = (text ? setenv(name, text, 1) : unsetenv(name)) == 0;
#endif
	free(name);
	return isSet;
}
/* The variables and the folder a process was started with, the first call keeps them and each later one brings them back:
   a test program counts itself in STRICT_TESTING, a test may set others */
static void restore_surroundings(void)
{
	static char** kept;
	static char folder[4096];
	int count = 0;
	if (!kept)
	{
		while (environ[count])
			count++;
		kept = (char**)calloc((size_t)count + 1, sizeof(char*));
		while (count-- > 0)
			kept[count] = strdup(environ[count]);
		if (!getcwd(folder, sizeof folder))
			*folder = 0;
		return;
	}
	while (environ[count])
	{
		size_t size = strcspn(environ[count] + 1, "=") + 2;
		if (is_named_in(kept, environ[count], size) || !set_variable(environ[count], size, 0))
			count++;
	}
	for (char** at = kept; *at; at++)
		if (!is_named_in(environ, *at, strlen(*at) + 1))
		{
			size_t size = strcspn(*at + 1, "=") + 2;
			set_variable(*at, size, *at + size);
		}
	if (*folder && chdir(folder))
		*folder = 0;
}
/* The next change of a method in the same process (MutantBatch): each value of the program is what it was at the start,
   so constants are made again, and nothing a test left open of the last one stays. A change that waits without working ends
   2.7 seconds later */
STRICT_EXPORT double StepCode_Vary(double self, double number, double seconds)
{
	static const char* const opened[] = { "strict_captured_depth", "strict_test_constants" };
	const catalog* all = __atomic_load_n(&methods, __ATOMIC_ACQUIRE);
	int isWatched = variant_seconds > 0;
	for (uint32_t slot = 0; all && slot < all->slots; slot++)
	{
		const method* one = all->methods[slot];
		if (one && one->address && one->held && !one->own)
			fill(memset((void*)one->address, 0, place_size(one->held)), one->held);
	}
	memset(own_values, 0, sizeof own_values);
	for (int index = 0; index < 2; index++)
	{
		const method* found = find_method(opened[index], strlen(opened[index]));
		if (found->local)
			*(int64_t*)found->local() = 0;
	}
	fflush(0);
	restore_surroundings();
	started.count = 0;
	variant = number;
	variant_seconds = used_seconds() + seconds;
	variant_ends = now_seconds() + seconds + 2.7;
	if (!isWatched)
		start_watch();
	return number;
}
static void set_runtime(const char* name, int place, const void* value)
{
	const method* found = find_method(name, strlen(name));
	if (found->address)
		((const void**)found->address)[place] = value;
}
/* The runtime is part of strict and has no kernels: it takes the ones of the program and reads them again after a change,
   a loop that runs keeps the kernel it began with */
static void take_kernels(const void* named)
{
	set_runtime("strict_gpu_program", 0, named);
	set_runtime("strict_gpu_handles", 1, 0);
	set_runtime("strict_gpu_code", 0, 0);
	set_runtime("strict_gpu_binary", 0, 0);
	set_runtime("strict_gpu_runtime", 0, 0);
	set_runtime("strict_gpu_runtime_code", 0, 0);
	set_runtime("strict_gpu_runtime_binary", 0, 0);
}
/* C code that does not compile here, as it may be for the web only, ends the program when a function of it is called */
static const char* lose(const char* library)
{
	const char* failed = strstr(library, "clang failed");
	if (!failed)
		return library;
	snprintf(lost, sizeof lost, "MissingLibrary: %s", failed);
	return 0;
}
/* Takes a part of an image: a value and a library at once, a method as text until its first call, a start calls few of them */
static const char* take(char* part)
{
	char* name = strchr(part, ' ');
	char* rest = name ? strchr(name + 1, ' ') : 0;
	if (isNoting && !strncmp(part, "variable ", 9))
	{
		if (part[9] == '?')
			isRead = 0;
		else
			note_variable(part + 9);
	}
	if (!strncmp(part, "library ", 8))
		return is_linked(part + 8) ? 0 : lose(part + 8);
	if (!strncmp(part, "kernels ", 8))
		set_runtime("strict_gpu_executable_path", 0, part + 8);
	if (rest && !strncmp(part, "shape ", 6))
		find_method(part, (size_t)(rest - part))->held = rest + 1;
	if (!rest || (strncmp(part, "value ", 6) && strncmp(part, "method ", 7)))
		return 0;
	method* found = find_method(name + 1, (size_t)(rest - name - 1));
	found->held = rest + 1;
	if (*part == 'v' && rest[1] == '~')
	{
		if (!found->own && owned_values == OWN_VALUES)
			return "more than 256 values of a thread";
		found->own = found->own ? found->own : ++owned_values;
	}
	else if (*part == 'v')
	{
		found->address = placed(rest + 1);
		if (!strcmp(found->name, "strict_gpu_ptx"))
			take_kernels(found->address);
	}
	else
	{
		char* first = strchr(rest, '\n');
		found->text = first ? first + 1 : 0;
		__atomic_store_n(&found->body, 0, __ATOMIC_RELEASE);
	}
	return 0;
}
/* The next part of a text, an empty line is between two of them, at is moved behind it */
static char* next_part(char** at, const char* end)
{
	char* part = *at;
	for (char* line = part; line && (line = memchr(line, '\n', (size_t)(end - line))); )
		if (*++line == '\n')
		{
			line[-1] = 0;
			*at = line + 1;
			return part;
		}
	*at = 0;
	return part;
}
static char* kept_text(double image, size_t* size)
{
	*size = (size_t)strict_text_size(image);
	char* text = malloc(*size + 1);
	if (text)
	{
		memcpy(text, strict_text(image), *size);
		text[*size] = 0;
	}
	return text;
}
/* Takes all parts of an image and says what is missing. The text stays in memory */
static struct { char* text; size_t size; } loaded;
STRICT_EXPORT double StepCode_Load(double self, double image)
{
	static _Thread_local char problem[300];
	size_t size;
	char *text = kept_text(image, &size), *at = text;
	const char* missing = 0;
	if (!text)
		return strict_text_result("NotEnoughMemory");
	begin();
	while (at)
	{
		const char* lost = take(next_part(&at, text + size));
		missing = missing ? missing : lost;
	}
	loaded.text = text;
	loaded.size = size;
	end();
	snprintf(problem, sizeof problem, missing ? "MissingLibrary: %s" : "%s", missing ? missing : "");
	return strict_text_result(problem);
}

/* A later image for a program that runs: only what differs is taken. A part is a method, a value or the members of a type
   with the types it uses. KEPT is what stays as it was, it relies on a type whose members differ */
enum { SAME, REACHES, CHANGED, KEPT };
typedef struct { method* named; char *text, state, isApart; int64_t first, end; const char* reshaped; } part;
typedef struct { part* parts; int64_t count, *used, uses; const char* reshaped; const part* apart; } later;
static int is_method(const part* one) { return *one->text == 'm'; }
static int is_shape(const part* one) { return *one->text == 's'; }
static const char* content(const part* one) { return strchr(strchr(one->text, ' ') + 1, ' ') + 1; }
static int is_other(const part* one)
{
	const char *new = content(one), *old = one->named->held;
	size_t size = is_method(one) ? strcspn(new, "\n") : is_shape(one) ? strcspn(new, " ") : strlen(new);
	return !old || strncmp(old, new, size) || !(*one->text == 'v' ? !old[size] : is_end(old[size]));
}
static part* part_of(later* image, const method* named)
{
	return named && named->part > 0 && named->part <= image->count && image->parts[named->part - 1].named == named ?
		image->parts + named->part - 1 : 0;
}
static part* named_part(later* image, const char* start, const char* name, const char* ending)
{
	char full[512];
	int size = snprintf(full, sizeof full, "%s%s%s", start, name, ending);
	return size < (int)sizeof full ? part_of(image, find_method(full, (size_t)size)) : 0;
}
/* The parts each method names, a name comes after @ */
static void find_uses(later* image)
{
	for (int64_t index = 0; index < image->count; index++)
	{
		part* one = image->parts + index;
		one->first = image->uses;
		for (const char* at = is_method(one) ? one->text : 0; at && (at = strchr(at, '@')); )
		{
			size_t size = strcspn(++at, " \n");
			const part* other = part_of(image, find_method(at, size));
			if (other)
				image->used[image->uses++] = other - image->parts;
		}
		one->end = image->uses;
	}
}
static const part* shape_of(later* image, const char* name, size_t size)
{
	char full[512];
	int length = snprintf(full, sizeof full, "shape %.*s", (int)size, name);
	return length < (int)sizeof full ? part_of(image, find_method(full, (size_t)length)) : 0;
}
static void keep(part* one, const char* reshaped)
{
	one->state = KEPT;
	one->reshaped = reshaped;
}
/* A type relies on the members of all types it uses and they use, its methods may hold code of theirs */
static void keep_types(later* image)
{
	for (int isAgain = 1; isAgain; )
	{
		isAgain = 0;
		for (int64_t index = 0; index < image->count; index++)
		{
			part* one = image->parts + index;
			if (!is_shape(one) || one->state == KEPT)
				continue;
			for (const char* at = strchr(content(one), ' '); at && one->state != KEPT; at = strchr(at, ' '))
			{
				size_t size = strcspn(++at, " ");
				const part* used = shape_of(image, at, size);
				if (used && used->state == KEPT)
					keep(one, used->reshaped);
			}
			isAgain |= one->state == KEPT;
		}
	}
}
/* The types a method is given and gives, after the point behind the digest of its steps: what stays calls it as before.
   A mark ! says that it can fail, then every call asks for an Error: one that no longer fails is called as before */
static int is_called_other(const part* one)
{
	if (!is_method(one) || !one->named->held)
		return 0;
	const char *new = content(one), *old = one->named->held;
	size_t size = strcspn(new, "\n"), known = strcspn(old, "\n"), at = strcspn(new, ".\n"), before = strcspn(old, ".\n");
	known -= known > before && old[known - 1] == '!' && new[size - 1] != '!';
	return size - at != known - before || strncmp(new + at, old + before, size - at);
}
/* The method a loop or a row of the pool is a piece of: it is only called by that one, with what both agreed on */
static const part* owner_of(later* image, const part* one)
{
	const char *name = one->named->name, *at = name + strlen(name);
	while (at > name && at[-1] >= '0' && at[-1] <= '9')
		at--;
	size_t size = (size_t)(at - name);
	size = size > 5 && !strncmp(at - 5, "_loop", 5) ? size - 5 : size > 4 && !strncmp(at - 4, "_row", 4) ? size - 4 : 0;
	return size && *at ? part_of(image, find_method(name, size)) : 0;
}
/* The type that is kept a method or value belongs to, one of the compiler does when it names such a type */
static const part* kept_owner(later* image, const part* one)
{
	const char* name = one->named->name + !is_method(one);
	for (size_t size = strlen(name); size > 0; size--)
	{
		const part* owner = name[size] == '_' ? shape_of(image, name, size) : 0;
		if (owner)
			return owner->state == KEPT ? owner : 0;
	}
	for (int64_t index = 0; index < image->count; index++)
		if (is_shape(image->parts + index) && image->parts[index].state == KEPT && strstr(name, image->parts[index].named->name + 6))
			return image->parts + index;
	return 0;
}
static void keep_reshaped(later* image)
{
	keep_types(image);
	for (int64_t index = 0; index < image->count; index++)
	{
		part* one = image->parts + index;
		const part* owner = one->state == CHANGED ? kept_owner(image, one) : 0;
		if (owner || (one->state == CHANGED && is_called_other(one)))
			keep(one, owner ? owner->reshaped : image->reshaped);
	}
	for (int isAgain = 1; isAgain; )
	{
		isAgain = 0;
		for (int64_t index = 0; index < image->count; index++)
		{
			part* one = image->parts + index;
			for (int64_t use = one->first; use < one->end && one->state == CHANGED; use++)
				if (image->parts[image->used[use]].state == KEPT)
				{
					keep(one, image->parts[image->used[use]].reshaped);
					isAgain = 1;
				}
		}
	}
}
/* The type with other members that holds back a part the program has, one it never had is only called by such a part */
static const char* held_back(const later* image)
{
	for (int64_t index = 0; index < image->count; index++)
		if (image->parts[index].state == KEPT && !is_shape(image->parts + index) && image->parts[index].named->held)
			return image->parts[index].reshaped;
	return 0;
}
/* A method is changed when its steps or a value it names are, and reaches a change when it calls such a method */
static void find_changes(later* image)
{
	for (int isAgain = 1; isAgain; )
	{
		isAgain = 0;
		for (int64_t index = 0; index < image->count; index++)
		{
			part* one = image->parts + index;
			char state = one->state;
			for (int64_t use = one->first; use < one->end && state < CHANGED; use++)
			{
				const part* other = image->parts + image->used[use];
				if (other->state != SAME && other->state != KEPT)
					state = !is_method(other) && other->state == CHANGED ? CHANGED : REACHES;
			}
			isAgain |= state != one->state;
			one->state = state;
		}
	}
}
/* What stays as it was has its steps for itself, they were part of the image before */
static void keep_own(method* one)
{
	if (!one->held || one->held < loaded.text || one->held > loaded.text + loaded.size)
		return;
	char* own = strict_copied(one->held);
	one->text = one->text ? own + (one->text - one->held) : 0;
	one->held = own;
}
/* A method that is called in another way than before becomes one of its own: what runs still calls the one it was made
   for, everything else is made again and finds the later one. A constant of another kind has another place too */
static void find_apart(later* image)
{
	char problem[160];
	for (int64_t index = 0; index < image->count; index++)
	{
		part* one = image->parts + index;
		const part* owner = one->state == CHANGED && is_method(one) && one->named->held ? owner_of(image, one) : 0;
		if (one->state != CHANGED || !(is_called_other(one) || (owner && is_other(owner))))
			continue;
		one->isApart = 1;
		image->apart = owner ? image->apart : one;
		if (!one->named->body && one->named->text)
			make(one->named, one->named->text, problem);
	}
	for (int64_t index = 0; index < image->count; index++)
	{
		part* one = image->parts + index;
		size_t size = one->isApart ? strlen(one->named->name) : 0;
		int isConstant = size > 6 && !strcmp(one->named->name + size - 6, "Cached");
		for (int64_t use = one->first; use < one->end; use++)
		{
			part* other = image->parts + image->used[use];
			if (other->isApart && one->state != KEPT)
				one->state = CHANGED;
			if (isConstant && !is_method(other) && strchr("sk", *other->named->name))
				other->state = CHANGED;
		}
	}
}
static void set_apart(part* one)
{
	method *before = one->named, *made = (method*)calloc(1, sizeof(method));
	uint32_t slot = hashed(before->name, strlen(before->name)) & (methods->slots - 1);
	while (methods->methods[slot] != before)
		slot = (slot + 1) & (methods->slots - 1);
	keep_own(before);
	made->name = before->name;
	made->part = before->part;
	made->before = before;
	one->named = methods->methods[slot] = made;
}
/* What a changed method kept for itself (a list written out, a kernel) begins empty, one that runs keeps the old one */
static void renew_kept(later* image, const part* one)
{
	for (int64_t use = one->first; use < one->end; use++)
	{
		part* other = image->parts + image->used[use];
		if (!is_method(other) && (*other->named->name == 'l' || *other->named->name == 'f'))
			other->state = CHANGED;
	}
}
/* A constant that was made and reaches a change is made again when it is read next */
static int is_made_again(later* image, const part* one)
{
	const char* name = one->named->name;
	size_t size = strlen(name);
	char constant[400];
	if (!is_method(one) || one->state == SAME || one->state == KEPT || size < 7 || size > 399 || strcmp(name + size - 6, "Cached"))
		return 0;
	snprintf(constant, sizeof constant, "%.*s", (int)size - 6, name);
	const part *state = named_part(image, "s", constant, ""), *value = named_part(image, "k", constant, "");
	int64_t made = 2;
	return state && value && state->state == SAME && __atomic_compare_exchange_n((int64_t*)state->named->address, &made, 0, 0,
		__ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
}
static int read_parts(later* image, char* text, size_t size)
{
	int64_t lines = 1, names = 1;
	for (const char* at = text; (at = memchr(at, '\n', (size_t)(text + size - at))); at++)
		lines += at[1] == '\n';
	for (const char* at = text; (at = memchr(at, '@', (size_t)(text + size - at))); at++)
		names++;
	image->parts = calloc((size_t)lines, sizeof(part));
	image->used = malloc((size_t)names * sizeof(int64_t));
	if (!image->parts || !image->used)
		return 0;
	for (char* at = text; at; )
	{
		char *one = next_part(&at, text + size), *name = strchr(one, ' '), *rest = name ? strchr(name + 1, ' ') : 0;
		int isShape = !strncmp(one, "shape ", 6);
		if (!rest || (!isShape && strncmp(one, "value ", 6) && strncmp(one, "method ", 7)))
			continue;
		method* named = isShape ? find_method(one, (size_t)(rest - one)) : find_method(name + 1, (size_t)(rest - name - 1));
		image->parts[image->count] = (part){ named, one };
		int isOther = is_other(image->parts + image->count);
		if (isShape && isOther && named->held)
			image->reshaped = one + 6;
		image->parts[image->count].reshaped = one + 6;
		image->parts[image->count].state = isOther && !isShape ? CHANGED : isOther && named->held ? KEPT : SAME;
		named->part = ++image->count;
	}
	return 1;
}
/* Everything points into the later image now, a method it no longer has keeps its steps for a call that still comes */
static void keep_later(const later* image, char* text, size_t size)
{
	for (int64_t index = 0; index < image->count; index++)
	{
		const part* one = image->parts + index;
		if (one->state == KEPT && (!is_shape(one) || is_other(one)))
		{
			keep_own(one->named);
			continue;
		}
		one->named->held = content(one);
		if (one->named->text)
			one->named->text = strchr(one->text, '\n') ? strchr(one->text, '\n') + 1 : 0;
	}
	for (uint32_t slot = 0; slot < methods->slots; slot++)
	{
		method* one = methods->methods[slot];
		if (!one || !one->held || one->held < loaded.text || one->held > loaded.text + loaded.size)
			continue;
		one->held = 0;
		one->text = one->text ? strict_copied(one->text) : 0;
	}
	free(loaded.text);
	loaded.text = text;
	loaded.size = size;
}
/* The runs of methods that are changed, seen from outside: a mark that is still LEFT is of a run that began before */
#define RUNS 64
#if defined(__wasm__)
static void pause_for(int milliseconds) { (void)milliseconds; }
#else
static void pause_for(int milliseconds);
#endif
typedef struct { struct { cell* mark; int64_t left; const part* of; } runs[RUNS]; int count; } running;
static const part* changed_method(const later* image, const method* named, const method* first, const method* last)
{
	if (named < first || named > last || (int64_t)named & 7)
		return 0;
	for (int64_t index = 0; index < image->count; index++)
		if (image->parts[index].named == named && image->parts[index].state == CHANGED && is_method(image->parts + index))
			return image->parts + index;
	return 0;
}
static void find_runs(const later* image, running* seen)
{
	cell* at = __atomic_load_n(&outermost, __ATOMIC_ACQUIRE);
	const method *first = 0, *last = 0;
	for (int64_t index = 0; index < image->count; index++)
	{
		const part* one = image->parts + index;
		if (one->state != CHANGED || !is_method(one))
			continue;
		first = !first || one->named < first ? one->named : first;
		last = one->named > last ? one->named : last;
	}
	for (int64_t index = at && first ? OUTERMOST - 1 : -1; index >= 0 && seen->count < RUNS; index--)
	{
		int64_t now = __atomic_load_n(&at[index].i, __ATOMIC_RELAXED), left = now ^ LEFT;
		const part* one = now ? changed_method(image, (const method*)(now ^ (int64_t)(at + index)), first, last) : 0;
		if (!one || !__atomic_compare_exchange_n(&at[index].i, &now, left, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
			continue;
		seen->runs[seen->count].mark = at + index;
		seen->runs[seen->count].left = left;
		seen->runs[seen->count++].of = one;
	}
}
/* Most runs end with the picture or the request they are for, one that does not is in a method that needs a new start */
static void wait_for_runs(running* seen)
{
	for (int waited = 0; waited < 50 && seen->count; waited++)
	{
		int count = 0;
		for (int index = 0; index < seen->count; index++)
			if (__atomic_load_n(&seen->runs[index].mark->i, __ATOMIC_ACQUIRE) == seen->runs[index].left)
				seen->runs[count++] = seen->runs[index];
		seen->count = count;
		if (count)
			pause_for(10);
	}
}
static int is_told(const running* seen, int index)
{
	for (int before = 0; before < index; before++)
		if (seen->runs[before].of == seen->runs[index].of)
			return 1;
	return 0;
}
static int is_counted(const part* one) { return is_method(one) && strncmp(one->named->name, "strict_", 7); }
/* Box.Go for Box_Go_0 and for the loops and rows that are pieces of it */
static const char* plain_name(later* image, const part* one)
{
	static char plain[200];
	for (const part* owner = one; owner; owner = owner_of(image, owner))
		one = owner;
	snprintf(plain, sizeof plain, "%s", one->named->name);
	for (int isName = 0; isName < 2 && strrchr(plain, '_'); isName++)
		*strrchr(plain, '_') = isName ? '.' : 0;
	return plain;
}
static void write_told(char* told, size_t size, const char* form, ...)
{
	size_t used = strlen(told);
	va_list given;
	va_start(given, form);
	used += (size_t)snprintf(told + used, size - used, "%s", used ? ", " : "");
	vsnprintf(told + used, size - used, form, given);
	va_end(given);
}
static int take_changed(later* image)
{
	int methods = 0;
	for (int isValue = 1; isValue >= 0; isValue--)
		for (int64_t index = 0; index < image->count; index++)
		{
			part* one = image->parts + index;
			if (one->state != CHANGED || is_method(one) == isValue)
				continue;
			methods += is_counted(one);
			if (one->isApart)
				set_apart(one);
			take(one->text);
		}
	return methods;
}
/* Says what is in the program now and what needs a new start of it */
static const char* tell_changes(later* image, const running* seen, int methods, int constants)
{
	static char told[600];
	const char* reshaped = held_back(image);
	int isTaken = methods + constants > 0;
	*told = 0;
	for (int index = 0; index < seen->count; index++)
		methods -= !is_told(seen, index) && is_counted(seen->runs[index].of);
	if (methods + constants > 0)
		write_told(told, sizeof told, "%d methods and %d constants changed", methods, constants);
	if (reshaped)
		write_told(told, sizeof told, "%.*s has other members, start the program again to use them", (int)strcspn(reshaped, " "), reshaped);
	for (int index = 0; index < seen->count && strlen(told) < sizeof told / 2; index++)
		if (!is_told(seen, index))
			write_told(told, sizeof told, "%s still runs with the code before, start the program again to use its change",
				plain_name(image, seen->runs[index].of));
	if (image->apart && !reshaped && !seen->count)
		write_told(told, sizeof told, "%s is called in another way now, a method that runs already keeps the one before",
			plain_name(image, image->apart));
	return isTaken || reshaped ? told : "";
}
/* Takes what differs in a later image while the program runs, a method that runs ends as it began. Says how much it was.
   Nothing that relies on a type with other members is taken: values the program holds were made with the ones before */
static const char* renew(char* text, size_t size)
{
	static char problem[400];
	later made = { 0 };
	running seen = { 0 };
	int methods = 0, constants = 0;
	const char* refused = text ? strstr(text, "\n\nrefused ") : 0;
	if (refused)
	{
		snprintf(problem, sizeof problem, "%.300s, the program goes on as it was", refused + 10);
		free(text);
		return problem;
	}
	begin();
	int isRead = text && read_parts(&made, text, size);
	if (!isRead)
	{
		end();
		free(made.parts);
		free(made.used);
		free(text);
		return "NotEnoughMemory";
	}
	find_uses(&made);
	if (made.reshaped)
		keep_reshaped(&made);
	find_changes(&made);
	find_apart(&made);
	for (int64_t index = 0; index < made.count; index++)
		if (made.parts[index].state == CHANGED && is_method(made.parts + index))
			renew_kept(&made, made.parts + index);
	find_runs(&made, &seen);
	methods = take_changed(&made);
	for (int64_t index = 0; index < made.count; index++)
		constants += is_made_again(&made, made.parts + index);
	exchanged += methods + constants > 0;
	keep_later(&made, text, size);
	end();
	wait_for_runs(&seen);
	const char* told = tell_changes(&made, &seen, methods, constants);
	free(made.parts);
	free(made.used);
	return told;
}
STRICT_EXPORT double StepCode_Renew(double self, double image)
{
	size_t size;
	char* text = kept_text(image, &size);
	return strict_text_result(renew(text, size));
}

/* While the program runs a thread looks at the file of its image and takes what a later one has, the command that writes
   the file after a change starts a second after the program, a short one ends before */
#if !defined(__wasm__)
static struct { char *image, *command; int64_t seen; } followed;
#if defined(_WIN32)
#define THREAD(name) static DWORD WINAPI name(LPVOID given)
static void pause_for(int milliseconds) { Sleep((DWORD)milliseconds); }
static int64_t stamp_of(const char* path)
{
	WIN32_FILE_ATTRIBUTE_DATA found;
	if (!GetFileAttributesExA(path, GetFileExInfoStandard, &found) || !found.nFileSizeLow)
		return 0;
	return ((int64_t)found.ftLastWriteTime.dwHighDateTime << 32 | found.ftLastWriteTime.dwLowDateTime) * 31 + found.nFileSizeLow;
}
static void start(char* command, const char* folder)
{
	STARTUPINFOA how = { .cb = sizeof how };
	PROCESS_INFORMATION made;
	if (!CreateProcessA(0, command, 0, 0, 1, 0, 0, folder, &how, &made))
		return;
	CloseHandle(made.hThread);
	CloseHandle(made.hProcess);
}
static int is_running(int64_t id)
{
	HANDLE found = OpenProcess(SYNCHRONIZE, 0, (DWORD)id);
	int isWaiting = found && WaitForSingleObject(found, 0) == WAIT_TIMEOUT;
	if (found)
		CloseHandle(found);
	return isWaiting;
}
#else
#define THREAD(name) static void* name(void* given)
static void pause_for(int milliseconds)
{
	struct timespec time = { milliseconds / 1000, milliseconds % 1000 * 1000000L };
	nanosleep(&time, 0);
}
static int64_t stamp_of(const char* path)
{
	struct stat found;
	if (stat(path, &found) || !found.st_size)
		return 0;
#if defined(__APPLE__)
	return ((int64_t)found.st_mtimespec.tv_sec * 1000000000 + found.st_mtimespec.tv_nsec) * 31 + found.st_size;
#else
	return ((int64_t)found.st_mtim.tv_sec * 1000000000 + found.st_mtim.tv_nsec) * 31 + found.st_size;
#endif
}
static void start(char* command, const char* folder)
{
	char* const words[] = { "sh", "-c", command, 0 };
	posix_spawn_file_actions_t moved;
	pid_t made;
	posix_spawn_file_actions_init(&moved);
	posix_spawn_file_actions_addchdir_np(&moved, folder);
	posix_spawn(&made, "/bin/sh", &moved, 0, words, environ);
	posix_spawn_file_actions_destroy(&moved);
}
/* 0 would be the own process group and always answer */
static int is_running(int64_t id) { return id > 0 && (!kill((pid_t)id, 0) || errno == EPERM); }
#endif
static char* whole_file(const char* path, size_t* size)
{
	FILE* file = strict_open(path, "rb");
	char* text = 0;
	if (!file)
		return 0;
	fseek(file, 0, SEEK_END);
	*size = (size_t)ftell(file);
	rewind(file);
	text = malloc(*size + 1);
	if (text)
		text[fread(text, 1, *size, file)] = 0;
	fclose(file);
	return text;
}
/* The follower starts in the folder of the source, above obj with the image: the program may leave its own and delete it */
THREAD(follow)
{
	pause_for(1000);
	char* folder = strict_copied(followed.image);
	for (int above = 0; above < 2 && strrchr(folder, '/'); above++)
		*strrchr(folder, '/') = 0;
	start(followed.command, folder);
	free(folder);
	for (;;)
	{
		pause_for(20);
		int64_t now = stamp_of(followed.image);
		if (!now || now == followed.seen)
			continue;
		pause_for(10);
		if (stamp_of(followed.image) != now)
			continue;
		size_t size = 0;
		char* text = whole_file(followed.image, &size);
		const char* told = text ? renew(text, size) : "";
		followed.seen = now;
		if (*told)
			printf("%s\n", told);
		fflush(stdout);
	}
	return 0;
}
#endif
STRICT_EXPORT double StepCode_IsFollowing(double self, double image, double command)
{
#if defined(__wasm__)
	return 0;
#else
	size_t size;
	followed.image = kept_text(image, &size);
	followed.command = kept_text(command, &size);
	if (!followed.image || !followed.command)
		return 0;
	followed.seen = stamp_of(followed.image);
	isFollowed = 1;
#if defined(_WIN32)
	HANDLE made = CreateThread(0, 0, follow, 0, 0, 0);
	if (made)
		CloseHandle(made);
	return made != 0;
#else
	pthread_t made;
	return !pthread_create(&made, 0, follow, 0) && !pthread_detach(made);
#endif
#endif
}
/* A line beside what the program prints, a script that reads the results does not see it */
STRICT_EXPORT double StepCode_IsTold(double self, double line)
{
	size_t size;
	char* text = kept_text(line, &size);
	int isWritten = text && fprintf(stderr, "%s\n", text) > 0;
	free(text);
	return isWritten;
}
STRICT_EXPORT double StepCode_IsRunning(double self, double process)
{
#if defined(__wasm__)
	return 0;
#else
	return is_running((int64_t)process);
#endif
}
