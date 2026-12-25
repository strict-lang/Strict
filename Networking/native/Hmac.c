/* HMAC-SHA256 (RFC 2104 over the SHA-256 of FIPS 180-4) in portable C without the crypto of an OS: the lowercase hex of
   the digest of a message signed with a secret, both texts taken as their UTF-8 bytes, and the SHA-256 of a file.
   On x86-64 processors with the SHA extension (checked at runtime; STRICT_SHA_PLAIN=1 forces the portable C rounds),
   64-byte blocks run through the hardware SHA-256 instructions while older and non-x86 targets run the scalar rounds. */
#define _CRT_SECURE_NO_WARNINGS
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "strict.h"

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#define STRICT_X86_SHANI 1
#include <immintrin.h>
#endif

#ifdef _WIN32
__declspec(dllimport) unsigned long __stdcall GetEnvironmentVariableA(const char* name, char* buffer, unsigned long size);
#endif

typedef struct
{
	uint32_t state[8];
	uint64_t bytes;
	unsigned char block[64];
	size_t filled;
	int useShani;
} sha256;

static const uint32_t rounds[64] = {
	0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
	0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
	0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
	0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
	0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
	0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
	0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
	0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
};

static inline uint32_t rotated(uint32_t value, int bits)
{
	return (value >> bits) | (value << (32 - bits));
}

static void compressed_plain(uint32_t state[8], const unsigned char* data, size_t blocks)
{
	for (size_t blockIndex = 0; blockIndex < blocks; blockIndex++, data += 64)
	{
		uint32_t words[64];
		for (int index = 0; index < 16; index++)
			words[index] = (uint32_t)data[index * 4] << 24 | (uint32_t)data[index * 4 + 1] << 16 |
				(uint32_t)data[index * 4 + 2] << 8 | data[index * 4 + 3];
		for (int index = 16; index < 64; index++)
		{
			uint32_t early = words[index - 15], late = words[index - 2];
			words[index] = words[index - 16] + (rotated(early, 7) ^ rotated(early, 18) ^ (early >> 3)) + words[index - 7] +
				(rotated(late, 17) ^ rotated(late, 19) ^ (late >> 10));
		}
		uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
		uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
		for (int index = 0; index < 64; index++)
		{
			uint32_t sigma1 = rotated(e, 6) ^ rotated(e, 11) ^ rotated(e, 25);
			uint32_t choice = (e & f) ^ (~e & g);
			uint32_t mixed = h + sigma1 + choice + rounds[index] + words[index];
			uint32_t sigma0 = rotated(a, 2) ^ rotated(a, 13) ^ rotated(a, 22);
			uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
			h = g;
			g = f;
			f = e;
			e = d + mixed;
			d = c;
			c = b;
			b = a;
			a = mixed + sigma0 + majority;
		}
		state[0] += a;
		state[1] += b;
		state[2] += c;
		state[3] += d;
		state[4] += e;
		state[5] += f;
		state[6] += g;
		state[7] += h;
	}
}

#ifdef STRICT_X86_SHANI
static int cpu_supports_shani(void)
{
	static int cached = -1;
	int known = __atomic_load_n(&cached, __ATOMIC_RELAXED);
	if (known >= 0)
		return known;
	uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
	__asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(0), "c"(0));
	int supported = 0;
	if (eax >= 7)
	{
		uint32_t ecx1 = 0, ebx7 = 0;
		__asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx1), "=d"(edx) : "a"(1), "c"(0));
		__asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx7), "=c"(ecx), "=d"(edx) : "a"(7), "c"(0));
		int hasSsse3 = (ecx1 & (1u << 9)) != 0;
		int hasSse41 = (ecx1 & (1u << 19)) != 0;
		int hasSha = (ebx7 & (1u << 29)) != 0;
		supported = hasSsse3 && hasSse41 && hasSha;
	}
	__atomic_store_n(&cached, supported, __ATOMIC_RELAXED);
	return supported;
}

__attribute__((target("sha,ssse3,sse4.1")))
static void compressed_shani(uint32_t state[8], const unsigned char* data, size_t blocks)
{
	const __m128i swapMask = _mm_set_epi8(12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);
	__m128i tmp = _mm_shuffle_epi32(_mm_loadu_si128((const __m128i*)(state + 0)), 0xB1);
	__m128i state1 = _mm_shuffle_epi32(_mm_loadu_si128((const __m128i*)(state + 4)), 0x1B);
	__m128i state0 = _mm_alignr_epi8(tmp, state1, 8);
	state1 = _mm_blend_epi16(state1, tmp, 0xF0);
	for (size_t blockIndex = 0; blockIndex < blocks; blockIndex++, data += 64)
	{
		__m128i abefSave = state0, cdghSave = state1;
		__m128i msg0 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(data + 0)), swapMask);
		__m128i msg1 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(data + 16)), swapMask);
		__m128i msg2 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(data + 32)), swapMask);
		__m128i msg3 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(data + 48)), swapMask);
		__m128i msg;

		msg = _mm_add_epi32(msg0, _mm_loadu_si128((const __m128i*)(rounds + 0)));
		state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
		msg = _mm_shuffle_epi32(msg, 0x0E);
		state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

		msg = _mm_add_epi32(msg1, _mm_loadu_si128((const __m128i*)(rounds + 4)));
		state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
		msg = _mm_shuffle_epi32(msg, 0x0E);
		state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
		msg0 = _mm_sha256msg1_epu32(msg0, msg1);

		msg = _mm_add_epi32(msg2, _mm_loadu_si128((const __m128i*)(rounds + 8)));
		state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
		msg = _mm_shuffle_epi32(msg, 0x0E);
		state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
		msg1 = _mm_sha256msg1_epu32(msg1, msg2);

		msg = _mm_add_epi32(msg3, _mm_loadu_si128((const __m128i*)(rounds + 12)));
		state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
		msg = _mm_shuffle_epi32(msg, 0x0E);
		state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
		msg0 = _mm_add_epi32(msg0, _mm_alignr_epi8(msg3, msg2, 4));
		msg0 = _mm_sha256msg2_epu32(msg0, msg3);
		msg2 = _mm_sha256msg1_epu32(msg2, msg3);

		for (int round = 16; round < 48; round += 16)
		{
			msg = _mm_add_epi32(msg0, _mm_loadu_si128((const __m128i*)(rounds + round + 0)));
			state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
			msg = _mm_shuffle_epi32(msg, 0x0E);
			state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
			msg1 = _mm_add_epi32(msg1, _mm_alignr_epi8(msg0, msg3, 4));
			msg1 = _mm_sha256msg2_epu32(msg1, msg0);
			msg3 = _mm_sha256msg1_epu32(msg3, msg0);

			msg = _mm_add_epi32(msg1, _mm_loadu_si128((const __m128i*)(rounds + round + 4)));
			state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
			msg = _mm_shuffle_epi32(msg, 0x0E);
			state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
			msg2 = _mm_add_epi32(msg2, _mm_alignr_epi8(msg1, msg0, 4));
			msg2 = _mm_sha256msg2_epu32(msg2, msg1);
			msg0 = _mm_sha256msg1_epu32(msg0, msg1);

			msg = _mm_add_epi32(msg2, _mm_loadu_si128((const __m128i*)(rounds + round + 8)));
			state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
			msg = _mm_shuffle_epi32(msg, 0x0E);
			state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
			msg3 = _mm_add_epi32(msg3, _mm_alignr_epi8(msg2, msg1, 4));
			msg3 = _mm_sha256msg2_epu32(msg3, msg2);
			msg1 = _mm_sha256msg1_epu32(msg1, msg2);

			msg = _mm_add_epi32(msg3, _mm_loadu_si128((const __m128i*)(rounds + round + 12)));
			state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
			msg = _mm_shuffle_epi32(msg, 0x0E);
			state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
			msg0 = _mm_add_epi32(msg0, _mm_alignr_epi8(msg3, msg2, 4));
			msg0 = _mm_sha256msg2_epu32(msg0, msg3);
			msg2 = _mm_sha256msg1_epu32(msg2, msg3);
		}

		msg = _mm_add_epi32(msg0, _mm_loadu_si128((const __m128i*)(rounds + 48)));
		state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
		msg = _mm_shuffle_epi32(msg, 0x0E);
		state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
		msg1 = _mm_add_epi32(msg1, _mm_alignr_epi8(msg0, msg3, 4));
		msg1 = _mm_sha256msg2_epu32(msg1, msg0);
		msg3 = _mm_sha256msg1_epu32(msg3, msg0);

		msg = _mm_add_epi32(msg1, _mm_loadu_si128((const __m128i*)(rounds + 52)));
		state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
		msg = _mm_shuffle_epi32(msg, 0x0E);
		state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
		msg2 = _mm_add_epi32(msg2, _mm_alignr_epi8(msg1, msg0, 4));
		msg2 = _mm_sha256msg2_epu32(msg2, msg1);

		msg = _mm_add_epi32(msg2, _mm_loadu_si128((const __m128i*)(rounds + 56)));
		state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
		msg = _mm_shuffle_epi32(msg, 0x0E);
		state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
		msg3 = _mm_add_epi32(msg3, _mm_alignr_epi8(msg2, msg1, 4));
		msg3 = _mm_sha256msg2_epu32(msg3, msg2);

		msg = _mm_add_epi32(msg3, _mm_loadu_si128((const __m128i*)(rounds + 60)));
		state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
		msg = _mm_shuffle_epi32(msg, 0x0E);
		state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

		state0 = _mm_add_epi32(state0, abefSave);
		state1 = _mm_add_epi32(state1, cdghSave);
	}
	tmp = _mm_shuffle_epi32(state0, 0x1B);
	state1 = _mm_shuffle_epi32(state1, 0xB1);
	_mm_storeu_si128((__m128i*)(state + 0), _mm_blend_epi16(tmp, state1, 0xF0));
	_mm_storeu_si128((__m128i*)(state + 4), _mm_alignr_epi8(state1, tmp, 8));
}
#endif

static int wants_plain_sha(void)
{
#ifdef _WIN32
	char value[8];
	unsigned long length = GetEnvironmentVariableA("STRICT_SHA_PLAIN", value, sizeof(value));
	if (length > 0 && length < sizeof(value))
		return value[0] == '1';
#endif
	const char* env = getenv("STRICT_SHA_PLAIN");
	return env && env[0] == '1';
}

static void compressed_blocks(sha256* hash, const unsigned char* data, size_t blocks)
{
#ifdef STRICT_X86_SHANI
	if (hash->useShani)
	{
		compressed_shani(hash->state, data, blocks);
		return;
	}
#endif
	compressed_plain(hash->state, data, blocks);
}

static void started(sha256* hash)
{
	static const uint32_t initial[8] = {
		0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
	memcpy(hash->state, initial, sizeof(initial));
	hash->bytes = 0;
	hash->filled = 0;
#ifdef STRICT_X86_SHANI
	hash->useShani = cpu_supports_shani() && !wants_plain_sha();
#else
	hash->useShani = 0;
#endif
}

static void added(sha256* hash, const unsigned char* data, size_t size)
{
	hash->bytes += size;
	if (hash->filled > 0 && hash->filled + size >= 64)
	{
		size_t need = 64 - hash->filled;
		memcpy(hash->block + hash->filled, data, need);
		compressed_blocks(hash, hash->block, 1);
		hash->filled = 0;
		data += need;
		size -= need;
	}
	if (size >= 64)
	{
		size_t blocks = size / 64;
		compressed_blocks(hash, data, blocks);
		data += blocks * 64;
		size -= blocks * 64;
	}
	if (size > 0)
	{
		memcpy(hash->block + hash->filled, data, size);
		hash->filled += size;
	}
}

static void finished(sha256* hash, unsigned char* digest)
{
	uint64_t bits = hash->bytes * 8;
	unsigned char padding[64] = { 0x80 }, length[8];
	added(hash, padding, (hash->filled < 56 ? 56 : 120) - hash->filled);
	for (int index = 0; index < 8; index++)
		length[index] = (unsigned char)(bits >> (56 - index * 8));
	added(hash, length, 8);
	for (int index = 0; index < 32; index++)
		digest[index] = (unsigned char)(hash->state[index / 4] >> (24 - index % 4 * 8));
}

static void digested(const unsigned char* first, size_t firstSize, const unsigned char* second, size_t secondSize,
	unsigned char* digest)
{
	sha256 hash;
	started(&hash);
	added(&hash, first, firstSize);
	added(&hash, second, secondSize);
	finished(&hash, digest);
}

static double hexed(const unsigned char* digest)
{
	static const char digits[16] = {
		'0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'a', 'b', 'c', 'd', 'e', 'f' };
	static _Thread_local char hex[65];
	for (int index = 0; index < 32; index++)
	{
		hex[index * 2] = digits[digest[index] >> 4];
		hex[index * 2 + 1] = digits[digest[index] & 15];
	}
	hex[64] = 0;
	return strict_text_result(hex);
}

STRICT_EXPORT double Hmac_Sha256(double self, double secret, double message)
{
	(void)self;
	const char* key = strict_text(secret);
	const char* text = strict_text(message);
	unsigned char block[64] = { 0 }, inner[64], outer[64], innerDigest[32], digest[32];
	size_t keySize = (size_t)strict_text_size(secret);
	if (keySize > 64)
		digested((const unsigned char*)key, keySize, 0, 0, block);
	else if (keySize)
		memcpy(block, key, keySize);
	for (int index = 0; index < 64; index++)
	{
		inner[index] = block[index] ^ 0x36;
		outer[index] = block[index] ^ 0x5c;
	}
	digested(inner, 64, (const unsigned char*)text, (size_t)strict_text_size(message), innerDigest);
	digested(outer, 64, innerDigest, 32, digest);
	return hexed(digest);
}

/* the name of the Error is copied right after the call, the next failure of the thread frees it */
static double file_failed(const char* reason, const char* path)
{
	static _Thread_local char* name;
	size_t size = strlen(reason) + strlen(path) + 1;
	free(name);
	name = malloc(size);
	if (!name)
		return strict_fail(reason);
	snprintf(name, size, "%s%s", reason, path);
	return strict_fail(name);
}

/* the SHA-256 of the bytes of the file at path as lowercase hex, read in 64 KB pieces */
STRICT_EXPORT double FileDigest_Sha256(double self, double path)
{
	(void)self;
	static _Thread_local unsigned char piece[65536];
	const char* name = strict_text(path);
	name = name ? name : "";
	FILE* file = fopen(name, "rb");
	if (!file)
		return file_failed("FileNotFound: ", name);
	sha256 hash;
	started(&hash);
	size_t size;
	while ((size = fread(piece, 1, sizeof(piece), file)) > 0)
		added(&hash, piece, size);
	int isBroken = ferror(file);
	fclose(file);
	if (isBroken)
		return file_failed("FileNotReadable: ", name);
	unsigned char digest[32];
	finished(&hash, digest);
	return hexed(digest);
}
