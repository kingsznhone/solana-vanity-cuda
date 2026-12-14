#ifndef SEARCH_VANITY_KERNEL_CUH
#define SEARCH_VANITY_KERNEL_CUH

#include <stddef.h>
#include <stdint.h>
#include <cuda_runtime.h>

#include "../config.h"
#include "base58_prefix.cuh"
#include "ed25519_ge256.cuh"
#include "match_record.h"

#if defined(__CUDACC__) && VANITY_USE_LAUNCH_BOUNDS
#define VANITY_KERNEL_LAUNCH_BOUNDS __launch_bounds__(VANITY_THREADS_PER_BLOCK)
#else
#define VANITY_KERNEL_LAUNCH_BOUNDS
#endif

static int const MAX_MATCHES_PER_LAUNCH = 64;
static int const VANITY_MIN_WINDOW_BITS = 11;
static int const VANITY_MAX_WINDOW_BITS = 23;

#ifndef VANITY_DEFAULT_BATCH_SIZE
#define VANITY_DEFAULT_BATCH_SIZE 128
#endif

struct vanity_signed_device_table
{
	signed_window_table_desc desc;
	ge256_precomp *bottom_table;
	ge256_top_point *top_table;
};

struct vanity_batch_scratch
{
	uint4 *buf_Y;
	uint4 *buf_T;
	uint4 *buf_P;
	int batch_size;
	uint32_t stride;
};

bool vanity_window_bits_supported(int window_bits);
cudaError_t vanity_upload_prefixes(const prefix_range host_ranges[MAX_PATTERNS], int active_prefix_count);
cudaError_t vanity_build_signed_table(int gpu, int window_bits, vanity_signed_device_table &table);
void vanity_free_signed_table(vanity_signed_device_table &table);
cudaError_t vanity_query_occupancy(int window_bits, int block_size, int *max_active_blocks);
cudaError_t vanity_launch_scan(
	int window_bits,
	int grid_size,
	int block_size,
	int gpu_id,
	uint64_t salt0,
	uint64_t salt1,
	uint64_t salt2,
	uint64_t salt3,
	int attempts_per_thread,
	const vanity_signed_device_table &table,
	const vanity_batch_scratch &scratch,
	unsigned long long *keys_found,
	match_record *matches,
	unsigned long long *match_count);

#endif
