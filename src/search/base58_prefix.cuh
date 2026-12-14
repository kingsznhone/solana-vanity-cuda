#ifndef SEARCH_BASE58_PREFIX_CUH
#define SEARCH_BASE58_PREFIX_CUH

#include <assert.h>
#include <stdint.h>
#include <string.h>

static int const BASE58_MAX_LENGTH = 44;
static int const PREFIX_LENGTH_VARIANTS = 2;

typedef struct
{
	uint8_t lower[PREFIX_LENGTH_VARIANTS][32];
	uint8_t upper[PREFIX_LENGTH_VARIANTS][32];
	uint8_t slow_path_limit[32];
	uint64_t lower64[PREFIX_LENGTH_VARIANTS];
	uint64_t span64[PREFIX_LENGTH_VARIANTS];
	uint64_t slow_path_limit64;
	uint64_t leading_zero_mask64;
	char prefix[BASE58_MAX_LENGTH + 1];
	uint8_t prefix_length;
	uint8_t leading_ones;
	uint8_t range_valid[PREFIX_LENGTH_VARIANTS];
	uint8_t upper_unbounded[PREFIX_LENGTH_VARIANTS];
} prefix_range;

#ifdef VANITY_KERNEL_TU
static __constant__ prefix_range device_prefix_ranges[MAX_PATTERNS];
static __constant__ int device_prefix_count;
#endif

static inline uint64_t load_be64_host(const uint8_t bytes[32])
{
	return (static_cast<uint64_t>(bytes[0]) << 56) |
		   (static_cast<uint64_t>(bytes[1]) << 48) |
		   (static_cast<uint64_t>(bytes[2]) << 40) |
		   (static_cast<uint64_t>(bytes[3]) << 32) |
		   (static_cast<uint64_t>(bytes[4]) << 24) |
		   (static_cast<uint64_t>(bytes[5]) << 16) |
		   (static_cast<uint64_t>(bytes[6]) << 8) |
		   static_cast<uint64_t>(bytes[7]);
}

static int base58_digit(char character)
{
	static const char base58_digits[] = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
	const char *position = strchr(base58_digits, character);
	return position == NULL ? -1 : static_cast<int>(position - base58_digits);
}

static bool add_small(uint8_t *value, int first_byte, uint8_t amount)
{
	int carry = amount;
	for (int index = 31; index >= first_byte && carry != 0; --index)
	{
		int sum = value[index] + carry;
		value[index] = static_cast<uint8_t>(sum);
		carry = sum >> 8;
	}
	return carry == 0;
}

static bool multiply_small(uint8_t *value, int first_byte, uint8_t factor)
{
	int carry = 0;
	for (int index = 31; index >= first_byte; --index)
	{
		int product = value[index] * factor + carry;
		value[index] = static_cast<uint8_t>(product);
		carry = product >> 8;
	}
	return carry == 0;
}

static int max_base58_length(int byte_count)
{
	uint8_t power[32] = {0};
	power[31] = 1;
	int length = 1;
	while (multiply_small(power, 32 - byte_count, 58))
	{
		++length;
	}
	return length;
}

static bool build_base58_boundary(const char *suffix, int suffix_length, int encoded_length,
								  int byte_count, bool increment_prefix, uint8_t *boundary)
{
	memset(boundary, 0, 32);
	for (int index = 0; index < suffix_length; ++index)
	{
		int digit = base58_digit(suffix[index]);
		if (digit < 0 || !multiply_small(boundary, 32 - byte_count, 58) ||
			!add_small(boundary, 32 - byte_count, static_cast<uint8_t>(digit)))
		{
			return false;
		}
	}
	if (increment_prefix && !add_small(boundary, 32 - byte_count, 1))
	{
		return false;
	}
	for (int index = suffix_length; index < encoded_length; ++index)
	{
		if (!multiply_small(boundary, 32 - byte_count, 58))
		{
			return false;
		}
	}
	return true;
}

static void build_prefix_range(const char *prefix, prefix_range &range)
{
	memset(&range, 0, sizeof(range));
	range.prefix_length = static_cast<uint8_t>(strlen(prefix));
	assert(range.prefix_length > 0 && range.prefix_length <= BASE58_MAX_LENGTH);
	memcpy(range.prefix, prefix, range.prefix_length + 1);

	while (range.leading_ones < range.prefix_length && prefix[range.leading_ones] == '1')
	{
		++range.leading_ones;
	}

	if (range.leading_ones == 0)
	{
		range.leading_zero_mask64 = 0ULL;
	}
	else if (range.leading_ones >= 8)
	{
		range.leading_zero_mask64 = ~0ULL;
	}
	else
	{
		range.leading_zero_mask64 = ~0ULL << (64 - 8 * range.leading_ones);
	}

	int byte_count = 32 - range.leading_ones;
	int suffix_length = range.prefix_length - range.leading_ones;
	if (byte_count <= 0 || suffix_length == 0)
	{
		return;
	}

	int max_length = max_base58_length(byte_count);
	for (int variant = 0; variant < PREFIX_LENGTH_VARIANTS; ++variant)
	{
		int encoded_length = max_length - variant;
		if (encoded_length < suffix_length)
		{
			continue;
		}
		range.range_valid[variant] = build_base58_boundary(prefix + range.leading_ones,
														   suffix_length, encoded_length, byte_count, false, range.lower[variant]);
		range.upper_unbounded[variant] = !build_base58_boundary(prefix + range.leading_ones,
																suffix_length, encoded_length, byte_count, true, range.upper[variant]);
		if (range.range_valid[variant])
		{
			uint64_t lo64 = load_be64_host(range.lower[variant]);
			uint64_t hi64 = range.upper_unbounded[variant] ? ~0ULL : load_be64_host(range.upper[variant]);
			range.lower64[variant] = lo64;
			range.span64[variant] = (hi64 >= lo64) ? (hi64 - lo64) : 0ULL;
		}
	}

	int fallback_length = max_length - PREFIX_LENGTH_VARIANTS + 1;
	if (fallback_length > 0)
	{
		build_base58_boundary("1", 1, fallback_length, byte_count, false, range.slow_path_limit);
		range.slow_path_limit64 = load_be64_host(range.slow_path_limit);
	}
}

#ifdef VANITY_KERNEL_TU
// Fast 64-bit conservative filter on public_key[0..7] (big-endian uint64_t).
// Guaranteed zero false negatives: any exact match or Base58 fallback will return true.
static __device__ __forceinline__ bool fast_might_match_head64(uint64_t head64)
{
	int count = device_prefix_count;
	if (count == 1)
	{
		const prefix_range &range = device_prefix_ranges[0];
		if ((head64 & range.leading_zero_mask64) != 0ULL)
		{
			return false;
		}
		if (range.leading_ones >= 8 || range.prefix_length == range.leading_ones)
		{
			return true;
		}
		if (range.range_valid[0] && (head64 - range.lower64[0]) <= range.span64[0])
		{
			return true;
		}
		if (range.range_valid[1] && (head64 - range.lower64[1]) <= range.span64[1])
		{
			return true;
		}
		return head64 <= range.slow_path_limit64;
	}

	for (int pattern = 0; pattern < count; ++pattern)
	{
		const prefix_range &range = device_prefix_ranges[pattern];
		if ((head64 & range.leading_zero_mask64) != 0ULL)
		{
			continue;
		}
		if (range.leading_ones >= 8 || range.prefix_length == range.leading_ones)
		{
			return true;
		}
		if (range.range_valid[0] && (head64 - range.lower64[0]) <= range.span64[0])
		{
			return true;
		}
		if (range.range_valid[1] && (head64 - range.lower64[1]) <= range.span64[1])
		{
			return true;
		}
		if (head64 <= range.slow_path_limit64)
		{
			return true;
		}
	}
	return false;
}

static __device__ int compare_u256(const uint8_t *left, const uint8_t *right)
{
	for (int index = 0; index < 32; ++index)
	{
		if (left[index] != right[index])
		{
			return left[index] < right[index] ? -1 : 1;
		}
	}
	return 0;
}

static __device__ bool matches_exact_prefix(const char *key, const prefix_range &range)
{
	for (int index = 0; index < range.prefix_length; ++index)
	{
		if (key[index] != range.prefix[index])
		{
			return false;
		}
	}
	return true;
}

static __device__ bool has_required_leading_zeros(const uint8_t *public_key,
												  const prefix_range &range)
{
	for (int index = 0; index < range.leading_ones; ++index)
	{
		if (public_key[index] != 0)
		{
			return false;
		}
	}
	if (range.prefix_length > range.leading_ones && range.leading_ones < 32 &&
		public_key[range.leading_ones] == 0)
	{
		return false;
	}
	return true;
}

static __device__ int matching_prefix_range(const uint8_t *public_key)
{
	for (int pattern = 0; pattern < device_prefix_count; ++pattern)
	{
		const prefix_range &range = device_prefix_ranges[pattern];
		if (!has_required_leading_zeros(public_key, range))
		{
			continue;
		}
		if (range.prefix_length == range.leading_ones)
		{
			return pattern;
		}
		for (int variant = 0; variant < PREFIX_LENGTH_VARIANTS; ++variant)
		{
			if (!range.range_valid[variant] || compare_u256(public_key, range.lower[variant]) < 0)
			{
				continue;
			}
			if (range.upper_unbounded[variant] || compare_u256(public_key, range.upper[variant]) < 0)
			{
				return pattern;
			}
		}
	}
	return -1;
}

static __device__ bool needs_base58_fallback(const uint8_t *public_key)
{
	for (int pattern = 0; pattern < device_prefix_count; ++pattern)
	{
		const prefix_range &range = device_prefix_ranges[pattern];
		if (has_required_leading_zeros(public_key, range) &&
			range.prefix_length > range.leading_ones &&
			compare_u256(public_key, range.slow_path_limit) < 0)
		{
			return true;
		}
	}
	return false;
}

static __device__ bool base58_encode_device(char *output, size_t *output_size,
											uint8_t *data, size_t input_size)
{
	const char digits[] = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
	const uint8_t *input = data;
	int carry;
	size_t index;
	size_t digit_index;
	size_t high;
	size_t zero_count = 0;

	while (zero_count < input_size && !input[zero_count])
	{
		++zero_count;
	}

	size_t size = (input_size - zero_count) * 138 / 100 + 1;
	uint8_t buffer[45];
	memset(buffer, 0, size);
	for (index = zero_count, high = size - 1; index < input_size; ++index, high = digit_index)
	{
		for (carry = input[index], digit_index = size - 1;
			 (digit_index > high) || carry; --digit_index)
		{
			carry += 256 * buffer[digit_index];
			buffer[digit_index] = carry % 58;
			carry /= 58;
			if (!digit_index)
			{
				break;
			}
		}
	}

	for (digit_index = 0; digit_index < size && !buffer[digit_index]; ++digit_index)
	{
	}
	if (*output_size <= zero_count + size - digit_index)
	{
		*output_size = zero_count + size - digit_index + 1;
		return false;
	}

	if (zero_count)
	{
		memset(output, '1', zero_count);
	}
	for (index = zero_count; digit_index < size; ++index, ++digit_index)
	{
		output[index] = digits[buffer[digit_index]];
	}
	output[index] = '\0';
	*output_size = index + 1;
	return true;
}
#endif // VANITY_KERNEL_TU

#endif
