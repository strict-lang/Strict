// Kernels translated from the LLVM IR of NativeRuntimeDevice.mlir and the loops of a program by MetalShader.strict
#include <metal_stdlib>
using namespace metal;
// Metal has no doubles: their bits stay in a ulong, loads and stores move them, these convert them (nearest even)
float strict_float(ulong bits)
{
	uint sign = (uint)(bits >> 63) << 31;
	int exponent = (int)((bits >> 52) & 0x7FF);
	ulong mantissa = bits & 0xFFFFFFFFFFFFFul;
	if (exponent == 0x7FF)
		return as_type<float>(sign | 0x7F800000u | (mantissa != 0 ? 0x400000u : 0u));
	int single = exponent - 896;
	if (single >= 0xFF)
		return as_type<float>(sign | 0x7F800000u);
	int shift = single > 0 ? 29 : 30 - single;
	if (shift > 53)
		return as_type<float>(sign);
	ulong full = exponent == 0 ? mantissa : mantissa | (1ul << 52);
	ulong kept = full >> shift;
	ulong rest = full & ((1ul << shift) - 1);
	ulong middle = 1ul << (shift - 1);
	uint rounded = (uint)kept + ((rest > middle || (rest == middle && (kept & 1))) ? 1u : 0u);
	return as_type<float>(sign | (single > 0 ? ((uint)single << 23) + (rounded - 0x800000u) : rounded));
}
ulong strict_double(float value)
{
	uint bits = as_type<uint>(value);
	ulong sign = (ulong)(bits >> 31) << 63;
	int exponent = (int)((bits >> 23) & 0xFF);
	ulong mantissa = bits & 0x7FFFFFu;
	if (exponent == 0xFF)
		return sign | 0x7FF0000000000000ul | (mantissa << 29);
	if (exponent == 0 && mantissa == 0)
		return sign;
	if (exponent == 0)
		for (exponent = 1; (mantissa & 0x800000u) == 0; exponent--)
			mantissa <<= 1;
	return sign | ((ulong)(exponent + 896) << 52) | ((mantissa & 0x7FFFFFu) << 29);
}
// the doubles with the order of their values as whole numbers, both zeros are 0
long strict_rank(ulong bits)
{
	long size = (long)(bits & 0x7FFFFFFFFFFFFFFFul);
	return bits >> 63 ? -size : size;
}
bool strict_ordered(ulong left, ulong right)
{
	return (left & 0x7FFFFFFFFFFFFFFFul) <= 0x7FF0000000000000ul && (right & 0x7FFFFFFFFFFFFFFFul) <= 0x7FF0000000000000ul;
}
ulong strict_whole(int value)
{
	if (value == 0)
		return 0;
	uint size = value < 0 ? 0u - (uint)value : (uint)value;
	int zeros = (int)clz(size);
	ulong mantissa = ((ulong)size << (21 + zeros)) & 0xFFFFFFFFFFFFFul;
	return ((ulong)(value < 0) << 63) | ((ulong)(1054 - zeros) << 52) | mantissa;
}
// not every Metal device has bfloat, its 16 bits stay in a ushort like the doubles in a ulong (nearest even)
float strict_wide(ushort bits) { return as_type<float>((uint)bits << 16); }
ushort strict_brain(float value)
{
	uint bits = as_type<uint>(value);
	if ((bits & 0x7FFFFFFFu) > 0x7F800000u)
		return (ushort)(bits >> 16 | 0x40u);
	return (ushort)((bits + 0x7FFFu + (bits >> 16 & 1u)) >> 16);
}
ushort strict_brain_size(ushort bits) { return bits & 0x7FFF; }
// the rest NVIDIA kernels compute for frem
float strict_remainder(float value, float divisor)
{
	return isinf(divisor) && !isinf(value) ? value : fma(-trunc(value / divisor), divisor, value);
}
int strict_saturated(float value)
{
	if (isnan(value))
		return 0;
	return value >= 2147483647.0f ? 2147483647 : value <= -2147483648.0f ? -2147483647 - 1 : (int)value;
}
int strict_rounded(float value) { return (int)rint(value); }
template<typename T> T strict_shuffled(int mask, T value, int offset, int clamp) { return simd_shuffle_xor(value, (ushort)offset); }
