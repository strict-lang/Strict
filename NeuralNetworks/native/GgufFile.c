#define _FILE_OFFSET_BITS 64
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <stdatomic.h>
#include "strict.h"
#include "Parallel.h"
#include "ThreadState.h"
#include "ggml-cpu/quants.h"
#include "ggml-impl.h"
#pragma STDC FP_CONTRACT OFF
#ifdef _WIN32
#define strict_tell _ftelli64
#else
#define strict_tell ftello
#endif

/* A GGUF file (llama.cpp models): the metadata (keys with numbers, texts or arrays of them) and the tensor infos are read
   once per path, tensors when asked for. Supported tensor types are F32, F16, BF16, Q8_0, Q5_1, Q4_K, Q5_K, Q6_K,
   IQ4_NL and the ternary Q2_0, PQ2_0 and PTQ1_0 (Prism ML's llama.cpp fork), blocks decode to floats exactly like ggml's
   dequantize_row functions (no fused multiply-add). */
enum { F32 = 0, F16 = 1, Q5_1 = 7, Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ4_NL = 20, BF16 = 30, Q2_0 = 42, PQ2_0 = 142, PTQ1_0 = 143 };
/* The header of a model has several MB, the 4 KB buffer of the C library needs over a thousand reads for it. */
enum { HeaderBuffer = 1 << 20 };
typedef struct { char* key; char* value; char* escaped; } Entry;
typedef struct { char* name; uint32_t type; uint32_t dimensions; uint64_t shape[4]; uint64_t offset; uint32_t shard; uint64_t start; } Tensor;
typedef struct { FILE* file; int failed; } Reader;
typedef struct { char* data; uint64_t length; uint64_t capacity; } Builder;
static _Thread_local char* loadedPath = 0;
static _Thread_local Entry* entries = 0;
static _Thread_local uint64_t entryCount = 0;
static _Thread_local Tensor* tensors = 0;
static _Thread_local uint64_t tensorCount = 0;
static _Thread_local char** shardPaths = 0;
static _Thread_local uint32_t shardCount = 0;

static void Read(Reader* reader, void* target, uint64_t size)
{
	if (!reader->failed && fread(target, 1, size, reader->file) != size)
		reader->failed = 1;
}

static uint64_t Unsigned(Reader* reader, int bytes)
{
	uint64_t value = 0;
	unsigned char data[8] = { 0 };
	Read(reader, data, bytes);
	for (int index = bytes - 1; index >= 0; index--)
		value = value * 256 + data[index];
	return value;
}

static char* Text(Reader* reader)
{
	uint64_t length = Unsigned(reader, 8);
	if (reader->failed || length > 100000000)
	{
		reader->failed = 1;
		return 0;
	}
	char* text = malloc(length + 1);
	Read(reader, text, length);
	text[length] = 0;
	return text;
}

/* Appends one scalar of the GGUF value type as text (floats like printf %.9g), returns 0 for an unknown type. */
static int Appended(Reader* reader, uint32_t type, Builder* text)
{
	static const int sizes[] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
	char number[64];
	char* added = number;
	if (type == 8)
		added = Text(reader);
	else if (type > 12 || type == 9)
		return 0;
	else
	{
		uint64_t bits = Unsigned(reader, sizes[type]);
		int shift = 64 - 8 * sizes[type];
		union { uint32_t bits; float value; } single = { (uint32_t)bits };
		if (type == 6)
			snprintf(number, sizeof number, "%.9g", single.value);
		else if (type == 12)
			snprintf(number, sizeof number, "%.17g", strict_value(bits));
		else if (type == 7)
			snprintf(number, sizeof number, "%s", bits ? "true" : "false");
		else if (type == 1 || type == 3 || type == 5 || type == 11)
			snprintf(number, sizeof number, "%lld", (long long)((int64_t)(bits << shift) >> shift));
		else
			snprintf(number, sizeof number, "%llu", (unsigned long long)bits);
	}
	if (!added)
		return 0;
	uint64_t size = strlen(added);
	if (text->length + size + 2 > text->capacity)
	{
		text->capacity = (text->length + size + 2) * 2;
		text->data = realloc(text->data, text->capacity);
	}
	memcpy(text->data + text->length, added, size + 1);
	text->length += size;
	if (added != number)
		free(added);
	return 1;
}

/* Appends the element of a text array from start to the end of text again with its backslashes, line feeds and carriage
   returns escaped (\\, \n, \r), returns whether it had any. */
static int Escaped(const Builder* text, uint64_t start, Builder* escaped)
{
	int found = 0;
	if (escaped->length + 2 * (text->length - start) + 2 > escaped->capacity)
	{
		escaped->capacity = (escaped->length + 2 * (text->length - start) + 2) * 2;
		escaped->data = realloc(escaped->data, escaped->capacity);
	}
	for (uint64_t index = start; index < text->length; index++)
	{
		char letter = text->data[index];
		int isEscaped = letter == 10 || letter == 13 || letter == 92;
		found |= isEscaped;
		if (isEscaped)
			escaped->data[escaped->length++] = 92;
		escaped->data[escaped->length++] = letter == 10 ? 'n' : letter == 13 ? 'r' : letter;
	}
	escaped->data[escaped->length] = 0;
	return found;
}

/* The value of one metadata entry as text, an array as its elements one per line; escaped gets the same lines with the
   line breaks and backslashes inside the elements escaped when a text array has any (0 else, the value itself is safe). */
static char* Value(Reader* reader, char** escaped)
{
	uint32_t type = (uint32_t)Unsigned(reader, 4);
	Builder text = { calloc(1, 16), 0, 16 };
	Builder safe = { calloc(1, 16), 0, 16 };
	uint32_t itemType = type == 9 ? (uint32_t)Unsigned(reader, 4) : type;
	uint64_t count = type == 9 ? Unsigned(reader, 8) : 1;
	int isNeeded = 0;
	for (uint64_t index = 0; index < count && !reader->failed; index++)
	{
		if (index > 0)
			text.data[text.length++] = 10;
		if (index > 0 && type == 9 && itemType == 8)
			safe.data[safe.length++] = 10;
		uint64_t start = text.length;
		if (!Appended(reader, itemType, &text))
		{
			free(text.data);
			free(safe.data);
			return 0;
		}
		if (type == 9 && itemType == 8)
			isNeeded |= Escaped(&text, start, &safe);
	}
	*escaped = isNeeded ? safe.data : 0;
	if (!isNeeded)
		free(safe.data);
	return text.data;
}

static _Thread_local Opening* openings = 0;
static _Thread_local uint64_t* openingSizes = 0;

static void Forget(void)
{
	for (uint64_t index = 0; index < entryCount; index++)
	{
		free(entries[index].key);
		free(entries[index].value);
		free(entries[index].escaped);
	}
	for (uint64_t index = 0; index < tensorCount; index++)
		free(tensors[index].name);
	for (uint32_t shard = 0; shard < shardCount; shard++)
	{
		free(shardPaths[shard]);
		if (openings && openings[shard])
			Closed(openings[shard]);
	}
	free(openings);
	free(openingSizes);
	openings = 0;
	openingSizes = 0;
	free(entries);
	free(tensors);
	free(shardPaths);
	free(loadedPath);
	entries = 0;
	tensors = 0;
	shardPaths = 0;
	loadedPath = 0;
	entryCount = tensorCount = 0;
	shardCount = 0;
}

/* Every model loaded so far, the current one also in the globals above: switching between models (a draft head and its
   trunk) keeps their metadata and open files instead of reading all headers again (~265 ms for Qwen3.8-Flash-Next). */
typedef struct
{
	char* path;
	Entry* entries;
	Tensor* tensors;
	char** shardPaths;
	Opening* openings;
	uint64_t* openingSizes;
	uint64_t entryCount, tensorCount;
	uint32_t shardCount;
} Model;
static _Thread_local Model* models = 0;
static _Thread_local uint64_t modelCount = 0, currentModel = 0;

static void Kept(void)
{
	Model model = { loadedPath, entries, tensors, shardPaths, openings, openingSizes, entryCount, tensorCount, shardCount };
	models[currentModel] = model;
}

static void Switched(const Model* model)
{
	loadedPath = model->path, entries = model->entries, tensors = model->tensors, shardPaths = model->shardPaths;
	openings = model->openings, openingSizes = model->openingSizes;
	entryCount = model->entryCount, tensorCount = model->tensorCount, shardCount = model->shardCount;
}

static _Thread_local strict_numbers *shape, *numbers, *outputs, *picked;
static _Thread_local unsigned char* staged;
static _Thread_local uint64_t stagedBytes;

static void ThreadReleased(void)
{
	if (loadedPath)
		Kept();
	for (uint64_t index = 0; index < modelCount; index++)
	{
		Switched(&models[index]);
		Forget();
	}
	free(models);
	free(shape);
	free(numbers);
	free(outputs);
	free(picked);
	free(staged);
}

/* Adds the metadata and tensor infos of one file of a model to the loaded ones, returns the failure name if it can't. */
static const char* Header(const char* path, uint32_t shard)
{
	Reader reader = { fopen(path, "rb"), 0 };
	if (!reader.file)
		return "GgufFileNotReadable";
	char* buffer = malloc(HeaderBuffer);
	setvbuf(reader.file, buffer, _IOFBF, HeaderBuffer);
	uint32_t magic = (uint32_t)Unsigned(&reader, 4);
	uint32_t version = (uint32_t)Unsigned(&reader, 4);
	uint64_t declaredTensors = Unsigned(&reader, 8);
	uint64_t declaredEntries = Unsigned(&reader, 8);
	if (reader.failed || magic != 0x46554747 || version < 2 || declaredTensors > 1000000 || declaredEntries > 1000000)
	{
		fclose(reader.file);
		free(buffer);
		return "NotAGgufFile";
	}
	uint64_t alignment = 32, firstTensor = tensorCount;
	entries = realloc(entries, (entryCount + declaredEntries + 1) * sizeof(Entry));
	tensors = realloc(tensors, (tensorCount + declaredTensors + 1) * sizeof(Tensor));
	memset(entries + entryCount, 0, (declaredEntries + 1) * sizeof(Entry));
	memset(tensors + tensorCount, 0, (declaredTensors + 1) * sizeof(Tensor));
	for (uint64_t index = 0; index < declaredEntries && !reader.failed; index++, entryCount++)
	{
		entries[entryCount].key = Text(&reader);
		entries[entryCount].value = entries[entryCount].key ? Value(&reader, &entries[entryCount].escaped) : 0;
		if (!entries[entryCount].value)
			reader.failed = 1;
		else if (strcmp(entries[entryCount].key, "general.alignment") == 0)
			alignment = strtoull(entries[entryCount].value, 0, 10);
	}
	for (uint64_t index = 0; index < declaredTensors && !reader.failed; index++, tensorCount++)
	{
		Tensor* tensor = &tensors[tensorCount];
		tensor->name = Text(&reader);
		tensor->dimensions = (uint32_t)Unsigned(&reader, 4);
		if (!tensor->name || tensor->dimensions > 4)
			reader.failed = 1;
		for (uint32_t dimension = 0; dimension < tensor->dimensions && !reader.failed; dimension++)
			tensor->shape[dimension] = Unsigned(&reader, 8);
		tensor->type = (uint32_t)Unsigned(&reader, 4);
		tensor->offset = Unsigned(&reader, 8);
		tensor->shard = shard;
	}
	uint64_t end = (uint64_t)strict_tell(reader.file);
	fclose(reader.file);
	free(buffer);
	if (reader.failed || alignment == 0)
		return "GgufHeaderTruncated";
	for (uint64_t index = firstTensor; index < tensorCount; index++)
		tensors[index].start = (end + alignment - 1) / alignment * alignment;
	return 0;
}

/* The name of file shard (from 0) of a model split like llama.cpp does (Name-00001-of-00004.gguf), 0 if path is not
   the first of such files. */
static char* ShardPath(const char* path, uint32_t shard)
{
	const char* marker = strstr(path, "-00001-of-");
	if (!marker)
		return 0;
	char* named = malloc(strlen(path) + 1);
	char number[8];
	strcpy(named, path);
	snprintf(number, sizeof(number), "%05u", shard + 1);
	memcpy(named + (marker - path) + 1, number, 5);
	return named;
}

/* Reads the header of the file at path unless it is the one already loaded, and of the other files of a split model
   (split.count in the first), returns the failure name if it can't. */
static const char* Loaded(const char* path)
{
	if (!ThreadReady())
		return "NativeThreadStateFailed";
	if (loadedPath && strcmp(loadedPath, path) == 0)
		return 0;
	if (loadedPath)
		Kept();
	for (currentModel = 0; currentModel < modelCount; currentModel++)
		if (strcmp(models[currentModel].path, path) == 0)
		{
			Switched(&models[currentModel]);
			return 0;
		}
	Model empty = { 0 };
	Switched(&empty);
	const char* failure = Header(path, 0);
	uint32_t count = 1;
	for (uint64_t index = 0; !failure && index < entryCount; index++)
		if (strcmp(entries[index].key, "split.count") == 0)
			count = (uint32_t)strtoul(entries[index].value, 0, 10);
	shardPaths = calloc(count + 1, sizeof(char*));
	shardPaths[0] = malloc(strlen(path) + 1);
	strcpy(shardPaths[0], path);
	shardCount = 1;
	for (uint32_t shard = 1; !failure && shard < count; shard++)
	{
		shardPaths[shard] = ShardPath(path, shard);
		shardCount++;
		failure = shardPaths[shard] ? Header(shardPaths[shard], shard) : "GgufSplitFileNameNotFound";
	}
	if (failure)
	{
		Forget();
		return failure;
	}
	loadedPath = malloc(strlen(path) + 1);
	strcpy(loadedPath, path);
	models = realloc(models, (modelCount + 1) * sizeof(Model));
	currentModel = modelCount++;
	Kept();
	return 0;
}

static const Tensor* Found(const char* name)
{
	for (uint64_t index = 0; index < tensorCount; index++)
		if (strcmp(tensors[index].name, name) == 0)
			return &tensors[index];
	return 0;
}

/* The metadata value of key as text (an array one element per line), an empty text when the file has no such key. */
STRICT_EXPORT double GgufFile_Value(double self, double path, double key)
{
	const char* failure = Loaded(strict_text(path));
	if (failure)
		return strict_fail(failure);
	for (uint64_t index = 0; index < entryCount; index++)
		if (strcmp(entries[index].key, strict_text(key)) == 0)
			return strict_text_result(entries[index].value);
	return strict_text_result("");
}

/* GgufFile_Value of a text array with the line feeds, carriage returns and backslashes inside its elements escaped as
   \n, \r and \\ (Gemma's vocabulary has tokens of line feeds), so every line is one element. */
STRICT_EXPORT double GgufFile_Escape(double self, double path, double key)
{
	const char* failure = Loaded(strict_text(path));
	if (failure)
		return strict_fail(failure);
	for (uint64_t index = 0; index < entryCount; index++)
		if (strcmp(entries[index].key, strict_text(key)) == 0)
			return strict_text_result(entries[index].escaped ? entries[index].escaped : entries[index].value);
	return strict_text_result("");
}

/* The shape of the tensor name with the slowest changing dimension first (rows, columns), empty without such a tensor. */
STRICT_EXPORT double GgufFile_Shape(double self, double path, double name)
{
	const char* failure = Loaded(strict_text(path));
	if (failure)
		return strict_fail(failure);
	const Tensor* tensor = Found(strict_text(name));
	uint32_t dimensions = tensor ? tensor->dimensions : 0;
	free(shape);
	shape = malloc(sizeof(strict_numbers) + 4 * sizeof(double));
	shape->count = dimensions;
	for (uint32_t index = 0; index < dimensions; index++)
		shape->items[index] = (double)tensor->shape[dimensions - 1 - index];
	return strict_numbers_result(shape);
}


static uint64_t BlockNumbers(uint32_t type)
{
	return type == Q8_0 || type == Q5_1 || type == IQ4_NL ? 32 : type == Q4_K || type == Q5_K || type == Q6_K ? 256 :
		type == Q2_0 ? 64 : type == PQ2_0 || type == PTQ1_0 ? 128 : 1;
}

/* The bytes of one block of the type, 0 if the type is not supported. */
static uint64_t BlockBytes(uint32_t type)
{
	switch (type)
	{
	case F32: return 4;
	case F16: case BF16: return 2;
	case Q5_1: return 24;
	case Q8_0: return 34;
	case Q4_K: return 144;
	case Q5_K: return 176;
	case Q6_K: return 210;
	case IQ4_NL: return 18;
	case Q2_0: return 18;
	case PQ2_0: return 34;
	case PTQ1_0: return 28;
	default: return 0;
	}
}
static float HalfAt(const unsigned char* bytes) { return strict_half_float((uint16_t)(bytes[0] | bytes[1] << 8)); }

/* The 6 bit scale and minimum of group j of a Q4_K block (get_scale_min_k4 of ggml). */
static void ScaleMin(int j, const unsigned char* q, int* scale, int* minimum)
{
	*scale = j < 4 ? q[j] & 63 : (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
	*minimum = j < 4 ? q[j + 4] & 63 : (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
}

/* 256 numbers of 4 bits with a scale and minimum per 32 (d, dmin, 12 bytes of scales, 128 bytes of nibbles), Q5_K
   blocks have 32 bytes of fifth bits (bit j of byte index is number j * 32 + index) before the nibbles. */
static void DecodedQ4KOrQ5K(const unsigned char* block, int hasFifthBits, float* y)
{
	float d = HalfAt(block), low = HalfAt(block + 2);
	const unsigned char* high = block + 16;
	const unsigned char* q = block + (hasFifthBits ? 48 : 16);
	int fifthBits = hasFifthBits ? 3 : 0;
	for (int first = 0; first < 256; first += 64, q += 32)
	{
		int scale, minimum;
		ScaleMin(first / 32, block + 4, &scale, &minimum);
		float d1 = d * scale, m1 = low * minimum;
		ScaleMin(first / 32 + 1, block + 4, &scale, &minimum);
		float d2 = d * scale, m2 = low * minimum;
		for (int index = 0; index < 32; index++)
		{
			int fifth = high[index] >> (first / 32) & fifthBits;
			y[first + index] = d1 * ((q[index] & 0xF) | (fifth & 1) << 4) - m1;
			y[first + 32 + index] = d2 * ((q[index] >> 4) | (fifth & 2) << 3) - m2;
		}
	}
}

/* 256 numbers of 6 bits (low nibbles, high bit pairs, a signed scale per 16 and d). */
static void DecodedQ6K(const unsigned char* block, float* y)
{
	const unsigned char* low = block;
	const unsigned char* high = block + 128;
	const int8_t* scales = (const int8_t*)(block + 192);
	float d = HalfAt(block + 208);
#ifdef __AVX2__
	const __m256i nibble = _mm256_set1_epi8(15), pair = _mm256_set1_epi8(0x30), offset = _mm256_set1_epi8(32);
	for (int first = 0; first < 256; first += 128, low += 64, high += 32, scales += 8)
	{
		__m256i low0 = _mm256_loadu_si256((const __m256i*)low), low1 = _mm256_loadu_si256((const __m256i*)(low + 32));
		__m256i bits = _mm256_loadu_si256((const __m256i*)high), codes[4];
		codes[0] = _mm256_or_si256(_mm256_and_si256(low0, nibble), _mm256_and_si256(_mm256_slli_epi16(bits, 4), pair));
		codes[1] = _mm256_or_si256(_mm256_and_si256(low1, nibble), _mm256_and_si256(_mm256_slli_epi16(bits, 2), pair));
		codes[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(low0, 4), nibble), _mm256_and_si256(bits, pair));
		codes[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(low1, 4), nibble),
			_mm256_and_si256(_mm256_srli_epi16(bits, 2), pair));
		for (int part = 0; part < 4; part++)
		{
			__m256i value = _mm256_sub_epi8(codes[part], offset);
			__m128i halves[2] = { _mm256_castsi256_si128(value), _mm256_extracti128_si256(value, 1) };
			for (int group = 0; group < 2; group++)
			{
				__m256 scale = _mm256_set1_ps(d * scales[part * 2 + group]);
				float* out = y + first + part * 32 + group * 16;
				_mm256_storeu_ps(out, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(halves[group]))));
				_mm256_storeu_ps(out + 8, _mm256_mul_ps(scale,
					_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(halves[group], 8)))));
			}
		}
	}
#else
	for (int first = 0; first < 256; first += 128, low += 64, high += 32, scales += 8)
		for (int index = 0; index < 32; index++)
		{
			int group = index / 16;
			y[first + index] = d * scales[group] * (((low[index] & 0xF) | ((high[index] & 3) << 4)) - 32);
			y[first + index + 32] = d * scales[group + 2] * (((low[index + 32] & 0xF) | (((high[index] >> 2) & 3) << 4)) - 32);
			y[first + index + 64] = d * scales[group + 4] * (((low[index] >> 4) | (((high[index] >> 4) & 3) << 4)) - 32);
			y[first + index + 96] = d * scales[group + 6] * (((low[index + 32] >> 4) | (((high[index] >> 6) & 3) << 4)) - 32);
		}
#endif
}

/* 32 numbers of 5 bits: half d and minimum m, 4 bytes of fifth bits and 16 bytes of nibbles (low ones first). */
static void DecodedQ51(const unsigned char* block, float* y)
{
	float d = HalfAt(block), m = HalfAt(block + 2);
	uint32_t high = (uint32_t)block[4] | (uint32_t)block[5] << 8 | (uint32_t)block[6] << 16 | (uint32_t)block[7] << 24;
	for (int index = 0; index < 16; index++)
	{
		y[index] = ((block[8 + index] & 0xF) | ((high >> index) & 1) << 4) * d + m;
		y[index + 16] = ((block[8 + index] >> 4) | ((high >> (index + 16)) & 1) << 4) * d + m;
	}
}

/* 32 numbers of 4 bit indices into the non-linear kvalues_iq4nl of ggml times half d (low nibbles first). */
static void DecodedIQ4NL(const unsigned char* block, float* y)
{
	static const int8_t values[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
	float d = HalfAt(block);
	for (int index = 0; index < 16; index++)
	{
		y[index] = d * values[block[2 + index] & 0xF];
		y[index + 16] = d * values[block[2 + index] >> 4];
	}
}

/* The codes (ternary weight + 1) of the numbers of a Q2_0 or PQ2_0 block (the half d, then 4 codes of 2 bits per byte from
   the lowest bits on) or a PTQ1_0 block: 24 bytes of 5 trits (bytes 0 to 15 give numbers 0 to 79, 16 to 23 numbers 80 to
   119, each trit n of all bytes of a stage after another), 2 bytes of 4 trits, then the half d; a byte holds its trits as
   a fraction of 243. */
static const int TritStages[3][3] = { { 0, 16, 5 }, { 16, 8, 5 }, { 24, 2, 4 } };
static void Codes(uint32_t type, const unsigned char* block, unsigned char* codes)
{
	static const uint8_t powers[5] = { 1, 3, 9, 27, 81 };
	int count = (int)BlockNumbers(type);
	if (type != PTQ1_0)
		for (int index = 0; index < count; index++)
			codes[index] = (block[2 + index / 4] >> index % 4 * 2) & 3;
	else
		for (int stage = 0, number = 0; stage < 3; stage++)
			for (int trit = 0; trit < TritStages[stage][2]; trit++)
				for (int byte = 0; byte < TritStages[stage][1]; byte++)
					codes[number++] = (unsigned char)((uint16_t)(uint8_t)(block[TritStages[stage][0] + byte] * powers[trit]) * 3 >> 8);
}
/* The PTQ1_0 block of 128 codes below 3 and the half d: a byte holds the base 3 number of its trits (the first highest,
   a missing fifth 0) times 256 / 243 rounded up, like ggml's TQ1_0, so Codes finds them again. */
static void Trits(const unsigned char* codes, const unsigned char* half, unsigned char* block)
{
	for (int stage = 0, first = 0; stage < 3; first += TritStages[stage][1] * TritStages[stage][2], stage++)
		for (int byte = 0; byte < TritStages[stage][1]; byte++)
		{
			int number = 0;
			for (int trit = 0; trit < 5; trit++)
				number = number * 3 + (trit < TritStages[stage][2] ? codes[first + trit * TritStages[stage][1] + byte] : 0);
			block[TritStages[stage][0] + byte] = (unsigned char)((number * 256 + 242) / 243);
		}
	memcpy(block + 26, half, 2);
}
/* Whether all codes of count PQ2_0 blocks are below 3 (no byte with both bits of a code set), so they fit PTQ1_0 blocks. */
static int IsTernary(const unsigned char* blocks, uint64_t count)
{
	unsigned char both = 0;
	for (uint64_t block = 0; block < count; block++)
		for (int at = 2; at < 34; at++)
			both |= blocks[block * 34 + at] & blocks[block * 34 + at] >> 1;
	return !(both & 0x55);
}
static const unsigned char* TernaryHalf(uint32_t type, const unsigned char* block) { return type == PTQ1_0 ? block + 26 : block; }

/* Decodes one block of 32 or more numbers of the type into floats, scales read once (writes to y could change block). */
static void DecodedBlock(uint32_t type, const unsigned char* block, float* y)
{
	if (type == Q8_0)
	{
		float d = HalfAt(block);
		for (int index = 0; index < 32; index++)
			y[index] = d * (int8_t)block[2 + index];
	}
	else if (type == Q5_1)
		DecodedQ51(block, y);
	else if (type == Q4_K || type == Q5_K)
		DecodedQ4KOrQ5K(block, type == Q5_K, y);
	else if (type == IQ4_NL)
		DecodedIQ4NL(block, y);
	else if (type == Q2_0 || type == PQ2_0 || type == PTQ1_0)
	{
		unsigned char codes[128];
		Codes(type, block, codes);
		float d = HalfAt(TernaryHalf(type, block));
		for (int index = 0, count = (int)BlockNumbers(type); index < count; index++)
			y[index] = (codes[index] - 1) * d;
	}
	else
		DecodedQ6K(block, y);
}

/* Decodes count numbers (whole blocks) of the type at blocks into floats, numbers of their own in one loop each. */
static void Decoded(uint32_t type, const unsigned char* blocks, uint64_t count, float* y)
{
	uint64_t blockNumbers = BlockNumbers(type), blockBytes = BlockBytes(type);
	if (type == F32)
		memcpy(y, blocks, count * sizeof(float));
	else if (type == F16)
		for (uint64_t index = 0; index < count; index++)
			y[index] = HalfAt(blocks + 2 * index);
	else if (type == BF16)
		for (uint64_t index = 0; index < count; index++)
			y[index] = strict_brain_float((uint16_t)(blocks[2 * index] | blocks[2 * index + 1] << 8));
	else
		for (uint64_t block = 0; block < count / blockNumbers; block++)
			DecodedBlock(type, blocks + block * blockBytes, y + block * blockNumbers);
}

static uint64_t Elements(const Tensor* tensor)
{
	uint64_t elements = 1;
	for (uint32_t index = 0; index < tensor->dimensions; index++)
		elements *= tensor->shape[index];
	return elements;
}


/* Whether the file of the tensor holds all of its data, the file is open for reads then. */
static int Covered(const Tensor* tensor)
{
	if (!openings)
		openings = calloc(shardCount, sizeof(Opening)), openingSizes = calloc(shardCount, sizeof(uint64_t));
	if (!openings[tensor->shard])
		openings[tensor->shard] = OpenedFile(shardPaths[tensor->shard], &openingSizes[tensor->shard]);
	uint64_t end = tensor->start + tensor->offset + Elements(tensor) / BlockNumbers(tensor->type) * BlockBytes(tensor->type);
	return openings[tensor->shard] && end <= openingSizes[tensor->shard];
}

/* Reads the blocks of the tensor as they are stored, 0 and the failure name if it can't. */
static unsigned char* Blocks(const Tensor* tensor, uint64_t count, const char** failure)
{
	uint32_t type = tensor->type;
	uint64_t blockBytes = BlockBytes(type), blocks = count / BlockNumbers(type);
	if (blockBytes == 0 || count % BlockNumbers(type) != 0)
	{
		*failure = "GgufTensorTypeNotSupported";
		return 0;
	}
	unsigned char* raw = malloc(blocks * blockBytes + 1);
	if (raw && Covered(tensor) && ReadParts(openings[tensor->shard], tensor->start + tensor->offset, raw, blocks * blockBytes))
		return raw;
	free(raw);
	*failure = "GgufTensorDataTruncated";
	return 0;
}

/* Reads all numbers of the tensor as floats, 0 and the failure name if it can't. */
static float* Floats(const Tensor* tensor, uint64_t count, const char** failure)
{
	unsigned char* raw = Blocks(tensor, count, failure);
	float* floats = raw ? malloc(count * sizeof(float) + 1) : 0;
	if (floats)
		Decoded(tensor->type, raw, count, floats);
	free(raw);
	return floats;
}

static const Tensor* Requested(double path, double name, uint32_t dimensions, const char** failure)
{
	*failure = Loaded(strict_text(path));
	const Tensor* tensor = *failure ? 0 : Found(strict_text(name));
	if (!*failure && (!tensor || (dimensions && tensor->dimensions != dimensions)))
		*failure = "GgufTensorNotFound";
	return *failure ? 0 : tensor;
}

/* All numbers of the tensor name as doubles. */
STRICT_EXPORT double GgufFile_Values(double self, double path, double name)
{
	const char* failure = 0;
	const Tensor* tensor = Requested(path, name, 0, &failure);
	uint64_t count = tensor ? Elements(tensor) : 0;
	float* floats = tensor ? Floats(tensor, count, &failure) : 0;
	if (!floats)
		return strict_fail(failure);
	free(numbers);
	numbers = malloc(sizeof(strict_numbers) + count * sizeof(double));
	numbers->count = (double)count;
	for (uint64_t index = 0; index < count; index++)
		numbers->items[index] = floats[index];
	free(floats);
	return strict_numbers_result(numbers);
}

/* The rows of the matrix name (its contiguous dimension is a row) packed with bits 32, 16 or 8. Q8_0 rows packed with 8
   bits keep their numbers: their scales are halves, so strict_quantized finds the same scales and bytes again. */
/* The blocks of one row of a Q4_K, Q6_K, PTQ1_0 or PQ2_0 matrix as a packed row of 4, 6 or 3 bits: Q4_K and PTQ1_0
   blocks stay as they are, Q6_K blocks give their half scale d to the end of the row, PQ2_0 blocks become PTQ1_0 blocks. */
static void Repacked(const unsigned char* blocks, uint32_t type, uint64_t bits, uint64_t width, unsigned char* data)
{
	uint64_t count = width / 256;
	if (bits == 4 || type == PTQ1_0)
		memcpy(data, blocks, strict_packed_data(width, bits));
	for (uint64_t block = 0; bits == 6 && block < count; block++)
	{
		memcpy(data + block * 208, blocks + block * 210, 208);
		memcpy(data + count * 208 + block * 2, blocks + block * 210 + 208, 2);
	}
	for (uint64_t group = 0; type == PQ2_0 && group < width / 128; group++)
	{
		unsigned char codes[128];
		Codes(type, blocks + group * 34, codes);
		Trits(codes, TernaryHalf(type, blocks + group * 34), data + group * 28);
	}
}

enum { RowChunk = 16 };
typedef struct { const unsigned char* raw; int isBlocked; unsigned char* data; uint64_t stride, width, height, kept;
	uint32_t type; atomic_int failed; } Packing;

/* RowChunk rows of the packing from item on: blocks repacked, other rows decoded here (on every thread, a whole tensor
   decoded first took 0.14 s for a Q5_K query matrix of Qwen3.5 9B) and quantized to 8 or kept as 16 or 32 bits. */
static void Packed(void* context, uint64_t item)
{
	Packing* packing = context;
	uint64_t width = packing->width, kept = packing->kept, blockNumbers = BlockNumbers(packing->type);
	uint64_t blockBytes = BlockBytes(packing->type), rowBytes = width / blockNumbers * blockBytes;
	float* floats = packing->isBlocked ? 0 : malloc(width * sizeof(float) + 1);
	if (!packing->isBlocked && !floats)
		atomic_store(&packing->failed, 1);
	for (uint64_t row = item * RowChunk; (packing->isBlocked || floats) && row < (item + 1) * RowChunk &&
		row < packing->height; row++)
	{
		unsigned char* data = packing->data + row * packing->stride;
		const unsigned char* blocks = packing->raw + row * rowBytes;
		if (packing->isBlocked)
		{
			Repacked(blocks, packing->type, kept, width, data);
			continue;
		}
		Decoded(packing->type, blocks, width, floats);
		if (kept == 8)
			strict_quantized(data, floats, width, 1);
		else if (kept == 16)
			strict_halves((uint16_t*)data, floats, width, 1);
		else
			memcpy(data, floats, width * sizeof(float));
	}
	free(floats);
}

/* Rows of 32, 16 or 8 bits, 4 keeps Q4_K, Q6_K and the ternary PTQ1_0 and PQ2_0 matrices in 4, 6 and 3 bits (PQ2_0 with a
   code 3 and other types become 8 bits). The matrices of a stack (the experts of a mixture) follow each other. */
STRICT_EXPORT double GgufFile_Rows(double self, double path, double name, double bits)
{
	const char* failure = bits != 4 && bits != 8 && bits != 16 && bits != 32 ? "OnlyMatricesOf4Or8Or16Or32BitsAreSupported" : 0;
	const Tensor* tensor = failure ? 0 : Requested(path, name, 0, &failure);
	if (tensor && tensor->dimensions != 2 && tensor->dimensions != 3)
		tensor = 0, failure = "OnlyMatricesAndStacksOfThemHaveRows";
	uint64_t width = tensor ? tensor->shape[0] : 0;
	uint64_t height = tensor ? tensor->shape[1] * (tensor->dimensions == 3 ? tensor->shape[2] : 1) : 0;
	uint32_t type = tensor ? tensor->type : F32;
	uint64_t kept = bits != 4 ? (uint64_t)bits : type == Q4_K ? 4 : type == Q6_K ? 6 : type == PTQ1_0 || type == PQ2_0 ? 3 : 8;
	int isBlocked = kept == 4 || kept == 6 || kept == 3;
	unsigned char* raw = tensor ? Blocks(tensor, width * height, &failure) : 0;
	if (raw && type == PQ2_0 && !IsTernary(raw, width * height / 128))
		kept = 8, isBlocked = 0;
	if (!raw)
		return strict_fail(failure);
	unsigned char* data = 0;
	uint64_t stride = 0;
	double result = strict_rows(height, width, (double)kept, &data, &stride);
	Packing packing = { raw, isBlocked, data, stride, width, height, kept, type };
	if (data)
		Parallel(Packed, &packing, (height + RowChunk - 1) / RowChunk);
	free(raw);
	return atomic_load(&packing.failed) ? strict_fail("TensorTooLarge") : result;
}

/* ggml's tables (ggml-cpu.c fills them in ggml_cpu_init) and the functions of ggml.c its quantization code refers to:
   the kernels used here only read the halves table, the rest is never used. */
float ggml_table_f32_f16[1 << 16];
float ggml_table_f32_e8m0_half[1 << 8];
float ggml_table_f32_ue4m3[1 << 8];

void ggml_abort(const char* file, int line, const char* format, ...)
{
	fprintf(stderr, "ggml failed at %s:%d: %s\n", file, line, format);
	abort();
}

size_t ggml_type_size(enum ggml_type type) { GGML_ABORT("ggml_type_size is not available"); }
size_t ggml_row_size(enum ggml_type type, int64_t count) { GGML_ABORT("ggml_row_size is not available"); }
const char* ggml_type_name(enum ggml_type type) { GGML_ABORT("ggml_type_name is not available"); }

typedef void (*Dot)(int, float*, size_t, const void*, size_t, const void*, size_t, int);
typedef struct { Dot dot; void (*quantize)(const float*, void*, int64_t); uint64_t numbers; uint64_t bytes; } Product;

/* ggml's dot product of a row of type with an input quantized to the type ggml pairs with it, no dot without one. */
static Product Multiplied(uint32_t type)
{
	Product none = { 0, 0, 1, 0 };
	Product q4k = { ggml_vec_dot_q4_K_q8_K, quantize_row_q8_K, QK_K, sizeof(block_q8_K) };
	Product q5k = { ggml_vec_dot_q5_K_q8_K, quantize_row_q8_K, QK_K, sizeof(block_q8_K) };
	Product q51 = { ggml_vec_dot_q5_1_q8_1, quantize_row_q8_1, QK8_1, sizeof(block_q8_1) };
	Product q80 = { ggml_vec_dot_q8_0_q8_0, quantize_row_q8_0, QK8_0, sizeof(block_q8_0) };
	return type == Q4_K ? q4k : type == Q5_K ? q5k : type == Q5_1 ? q51 : type == Q8_0 ? q80 : none;
}

/* The stacked expert matrices name (columns, rows, experts) of the layer prefix, of a type ggml multiplies. */
static const Tensor* Stacked(double path, double prefix, const char* name, const char** failure)
{
	char full[256];
	snprintf(full, sizeof(full), "%s%s", strict_text(prefix), name);
	*failure = *failure ? *failure : Loaded(strict_text(path));
	const Tensor* tensor = *failure ? 0 : Found(full);
	if (!*failure && (!tensor || tensor->dimensions != 3))
		*failure = "GgufExpertsNotFound";
	else if (!*failure && (!Multiplied(tensor->type).dot || tensor->shape[0] % Multiplied(tensor->type).numbers != 0))
		*failure = "OnlyQ4_KQ5_KQ5_1AndQ8_0ExpertsAreSupported";
	else if (!*failure && !Covered(tensor))
		*failure = "GgufTensorDataTruncated";
	return *failure ? 0 : tensor;
}

static int IsIndex(double number, uint64_t count) { return number >= 0 && number < count && number == floor(number); }

static const char* Mismatched(const Tensor* gate, const Tensor* up, const Tensor* down, double chosen, double input)
{
	uint64_t hidden = gate->shape[0], width = gate->shape[1], count = gate->shape[2];
	if (memcmp(up->shape, gate->shape, sizeof(gate->shape)) != 0 || down->shape[0] != width ||
		down->shape[1] != hidden || down->shape[2] != count)
		return "GgufExpertsShapesDiffer";
	if (Multiplied(up->type).quantize != Multiplied(gate->type).quantize)
		return "GgufExpertsGateAndUpTypesDiffer";
	uint64_t tokens = strict_count(input) / hidden;
	if (tokens == 0 || strict_count(input) % hidden != 0 || strict_count(chosen) % tokens != 0)
		return "ExpertsInputLengthDiffers";
	for (uint64_t index = 0; index < strict_count(chosen); index++)
		if (!IsIndex(strict_number(chosen, index), count))
			return "ExpertNumberOutOfRange";
	return 0;
}

/* The values quantized to the type ggml multiplies rows of type with. */
static void* Quantized(uint32_t type, const float* values, uint64_t count)
{
	Product product = Multiplied(type);
	void* quantized = malloc(count / product.numbers * product.bytes + 1);
	product.quantize(values, quantized, (int64_t)count);
	return quantized;
}

typedef struct
{
	unsigned char* rows;
	uint64_t rowBytes, width, height, offset;
	Opening file;
	Dot dot;
	const void* input;
	float* output;
} Task;
typedef struct { const Task* tasks; uint64_t chunks; } Job;

/* The rows of the matrix of expert in stacked (read by Staged) times the quantized input into output. */
static Task Rows(const Tensor* stacked, uint64_t expert, const void* input, float* output)
{
	uint64_t width = stacked->shape[0], height = stacked->shape[1];
	uint64_t rowBytes = width / BlockNumbers(stacked->type) * BlockBytes(stacked->type);
	uint64_t offset = stacked->start + stacked->offset + expert * height * rowBytes;
	Task task = { 0, rowBytes, width, height, offset, openings[stacked->shard], Multiplied(stacked->type).dot, input, output };
	return task;
}

typedef struct { Task* tasks; atomic_int failed; } Staging;

static void Fetched(void* context, uint64_t item)
{
	Staging* staging = context;
	Task* task = &staging->tasks[item];
	if (!ReadFrom(task->file, task->offset, task->rows, task->height * task->rowBytes))
		atomic_store(&staging->failed, 1);
}

/* Reads the rows of all tasks into one buffer kept for the next call, one read per matrix on all threads: reading
   them from the file cache is copying, the pages of a mapping fault one by one (40 to 120 thousand a second). */
static int Staged(Task* tasks, uint64_t count)
{
	uint64_t total = 0;
	for (uint64_t index = 0; index < count; index++)
		total += tasks[index].height * tasks[index].rowBytes;
	if (total > stagedBytes)
		free(staged), staged = malloc(total), stagedBytes = total;
	for (uint64_t index = 0, at = 0; index < count; at += tasks[index].height * tasks[index].rowBytes, index++)
		tasks[index].rows = staged + at;
	Staging staging = { tasks, 0 };
	Parallel(Fetched, &staging, count);
	return !atomic_load(&staging.failed);
}

/* RowChunk rows of a task of the job, one ggml dot product per row. */
static void Products(void* context, uint64_t item)
{
	const Job* job = context;
	const Task* task = &job->tasks[item / job->chunks];
	uint64_t first = item % job->chunks * RowChunk, end = first + RowChunk;
	for (uint64_t row = first; row < end && row < task->height; row++)
		task->dot((int)task->width, task->output + row, 0, task->rows + row * task->rowBytes, 0, task->input, 0, 1);
}

/* The tasks (all of the same height) on all threads. */
static void Ran(const Task* tasks, uint64_t count)
{
	Job job = { tasks, (tasks[0].height + RowChunk - 1) / RowChunk };
	Parallel(Products, &job, count * job.chunks);
}

/* silu(gate) * up of every expert quantized for the down matrices. */
static unsigned char* Activated(const Tensor* down, float* gated, const float* upped, uint64_t count)
{
	uint64_t width = down->shape[0], bytes = width / Multiplied(down->type).numbers * Multiplied(down->type).bytes;
	unsigned char* activated = malloc(count * bytes + 1);
	for (uint64_t column = 0; column < count * width; column++)
		gated[column] = gated[column] / (1 + expf(-gated[column])) * upped[column];
	for (uint64_t index = 0; index < count; index++)
		Multiplied(down->type).quantize(gated + index * width, activated + index * bytes, (int64_t)width);
	return activated;
}

/* Stages the gate, up and down rows of each distinct expert of the tasks once (pairs of gate and up tasks, then the
   downs) and points the tasks of every token choosing it at them. */
static int Shared(Task* tasks, uint64_t count, double experts, uint64_t expertCount)
{
	uint64_t* slots = malloc((expertCount + count + 1) * sizeof(uint64_t)), * chosen = slots + expertCount, distinct = 0;
	Task* staging = malloc((count * 3 + 1) * sizeof(Task));
	for (uint64_t expert = 0; expert < expertCount; expert++)
		slots[expert] = count;
	for (uint64_t index = 0; index < count; index++)
	{
		uint64_t expert = (uint64_t)strict_number(experts, index);
		if (slots[expert] == count)
		{
			staging[distinct * 3] = tasks[index * 2], staging[distinct * 3 + 1] = tasks[index * 2 + 1];
			staging[distinct * 3 + 2] = tasks[count * 2 + index], slots[expert] = distinct++;
		}
		chosen[index] = slots[expert];
	}
	int isStaged = Staged(staging, distinct * 3);
	for (uint64_t index = 0; index < count; index++)
	{
		tasks[index * 2].rows = staging[chosen[index] * 3].rows;
		tasks[index * 2 + 1].rows = staging[chosen[index] * 3 + 1].rows;
		tasks[count * 2 + index].rows = staging[chosen[index] * 3 + 2].rows;
	}
	free(staging), free(slots);
	return isStaged;
}

/* The outputs of the chosen experts of the layer prefix for each input token (as many chosen experts per token) one
   after the other like llama.cpp's CPU backend computes them: down(silu(gate input) * up input), each product ggml's
   dot product of rows as stored (read from the files, Q4_K, Q5_K, Q5_1 or Q8_0) with the input quantized for them, the
   rows spread over all threads, an expert chosen by several tokens read once. */
STRICT_EXPORT double GgufFile_ExpertOutputs(double self, double path, double prefix, double chosen, double input)
{
	static atomic_int isTabled;
	const char* failure = 0;
	const Tensor* gate = Stacked(path, prefix, "ffn_gate_exps.weight", &failure);
	const Tensor* up = Stacked(path, prefix, "ffn_up_exps.weight", &failure);
	const Tensor* down = Stacked(path, prefix, "ffn_down_exps.weight", &failure);
	failure = failure ? failure : Mismatched(gate, up, down, chosen, input);
	if (failure)
		return strict_fail(failure);
	if (!atomic_load(&isTabled))
	{
		Locked(&poolLock);
		if (!atomic_load(&isTabled))
		{
			for (uint32_t bits = 0; bits < 65536; bits++)
				ggml_table_f32_f16[bits] = ggml_compute_fp16_to_fp32((ggml_fp16_t)bits);
			atomic_store(&isTabled, 1);
		}
		Unlocked(&poolLock);
	}
	uint64_t hidden = gate->shape[0], width = gate->shape[1], count = strict_count(chosen);
	uint64_t tokens = strict_count(input) / hidden, used = count / tokens;
	float* floats = malloc((tokens * hidden + count * (width * 2 + hidden) + 1) * sizeof(float));
	float* gated = floats + tokens * hidden, * upped = gated + count * width, * downs = upped + count * width;
	for (uint64_t index = 0; index < tokens * hidden; index++)
		floats[index] = (float)strict_number(input, index);
	unsigned char* quantized = Quantized(gate->type, floats, tokens * hidden);
	uint64_t inputBytes = hidden / Multiplied(gate->type).numbers * Multiplied(gate->type).bytes;
	Task* tasks = malloc((count * 3 + 1) * sizeof(Task));
	for (uint64_t index = 0; index < count; index++)
	{
		uint64_t expert = (uint64_t)strict_number(chosen, index);
		const unsigned char* token = quantized + index / used * inputBytes;
		tasks[index * 2] = Rows(gate, expert, token, gated + index * width);
		tasks[index * 2 + 1] = Rows(up, expert, token, upped + index * width);
		tasks[count * 2 + index] = Rows(down, expert, 0, downs + index * hidden);
	}
	if (!Shared(tasks, count, chosen, gate->shape[2]))
	{
		free(tasks), free(quantized), free(floats);
		return strict_fail("GgufTensorDataTruncated");
	}
	Ran(tasks, count * 2);
	unsigned char* activated = Activated(down, gated, upped, count);
	uint64_t activatedBytes = width / Multiplied(down->type).numbers * Multiplied(down->type).bytes;
	for (uint64_t index = 0; index < count; index++)
		tasks[count * 2 + index].input = activated + index * activatedBytes;
	Ran(tasks + count * 2, count);
	free(outputs);
	outputs = malloc(sizeof(strict_numbers) + count * hidden * sizeof(double));
	outputs->count = (double)(count * hidden);
	for (uint64_t index = 0; index < count * hidden; index++)
		outputs->items[index] = downs[index];
	free(activated);
	free(tasks);
	free(quantized);
	free(floats);
	return strict_numbers_result(outputs);
}

/* The numbers of the rows (the contiguous dimension) of the tensor name one after the other, decoded like Values, read
   row by row, so a huge table (the n-gram embeddings of Qwen3.8-Flash-Next) is never loaded as a whole. */
STRICT_EXPORT double GgufFile_Pick(double self, double path, double name, double rows)
{
	const char* failure = 0;
	const Tensor* tensor = Requested(path, name, 0, &failure);
	uint32_t type = tensor ? tensor->type : F32;
	uint64_t width = tensor ? tensor->shape[0] : 0, height = tensor ? Elements(tensor) / width : 0;
	if (tensor && (BlockBytes(type) == 0 || width % BlockNumbers(type) != 0))
		failure = "GgufTensorTypeNotSupported";
	failure = failure ? failure : Covered(tensor) ? 0 : "GgufTensorDataTruncated";
	for (uint64_t index = 0; !failure && index < strict_count(rows); index++)
		if (!IsIndex(strict_number(rows, index), height))
			failure = "GgufRowOutOfRange";
	if (failure)
		return strict_fail(failure);
	uint64_t count = strict_count(rows), blockNumbers = BlockNumbers(type);
	uint64_t rowBytes = width / blockNumbers * BlockBytes(type);
	unsigned char* row = malloc(rowBytes + 1);
	float* decoded = malloc(width * sizeof(float) + 1);
	free(picked);
	picked = malloc(sizeof(strict_numbers) + count * width * sizeof(double));
	picked->count = (double)(count * width);
	for (uint64_t index = 0; index < count; index++)
	{
		uint64_t offset = tensor->start + tensor->offset + (uint64_t)strict_number(rows, index) * rowBytes;
		if (!ReadFrom(openings[tensor->shard], offset, row, rowBytes))
			memset(row, 0, rowBytes), failure = "GgufTensorDataTruncated";
		Decoded(type, row, width, decoded);
		for (uint64_t column = 0; column < width; column++)
			picked->items[index * width + column] = decoded[column];
	}
	free(decoded);
	free(row);
	return failure ? strict_fail(failure) : strict_numbers_result(picked);
}
