#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <cuda_runtime.h>

#define VANITY_KERNEL_TU 1

#include "../config.h"
#include "base58_prefix.cuh"
#include "ed25519_fe256.cuh"
#include "ed25519_ge256.cuh"
#include "match_record.h"
#include "sha512_fast.cuh"
#include "vanity_kernel.cuh"

#ifdef __CUDA_ARCH__

static __device__ __forceinline__ void store_soa_fe256(
	uint4 *__restrict__ base, uint32_t slot, uint32_t stride, uint32_t tid, const fe256 &a)
{
	size_t idx0 = static_cast<size_t>(2u * slot) * stride + tid;
	base[idx0] = make_uint4(a.v[0], a.v[1], a.v[2], a.v[3]);
	base[idx0 + stride] = make_uint4(a.v[4], a.v[5], a.v[6], a.v[7]);
}

static __device__ __forceinline__ void load_soa_fe256(
	fe256 &r, const uint4 *__restrict__ base, uint32_t slot, uint32_t stride, uint32_t tid)
{
	size_t idx0 = static_cast<size_t>(2u * slot) * stride + tid;
	uint4 lo = base[idx0];
	uint4 hi = base[idx0 + stride];
	r.v[0] = lo.x; r.v[1] = lo.y; r.v[2] = lo.z; r.v[3] = lo.w;
	r.v[4] = hi.x; r.v[5] = hi.y; r.v[6] = hi.z; r.v[7] = hi.w;
}

static __device__ __forceinline__ void store_soa_u32x8(
	uint4 *__restrict__ base, uint32_t slot, uint32_t stride, uint32_t tid, const uint32_t s[8])
{
	size_t idx0 = static_cast<size_t>(2u * slot) * stride + tid;
	base[idx0] = make_uint4(s[0], s[1], s[2], s[3]);
	base[idx0 + stride] = make_uint4(s[4], s[5], s[6], s[7]);
}

static __device__ __forceinline__ void load_soa_u32x8(
	uint32_t s[8], const uint4 *__restrict__ base, uint32_t slot, uint32_t stride, uint32_t tid)
{
	size_t idx0 = static_cast<size_t>(2u * slot) * stride + tid;
	uint4 lo = base[idx0];
	uint4 hi = base[idx0 + stride];
	s[0] = lo.x; s[1] = lo.y; s[2] = lo.z; s[3] = lo.w;
	s[4] = hi.x; s[5] = hi.y; s[6] = hi.z; s[7] = hi.w;
}

static __device__ __forceinline__ void derive_thread_w012(
	int gpu_id, uint32_t tid,
	uint64_t salt0, uint64_t salt1, uint64_t salt2,
	uint64_t &w0, uint64_t &w1, uint64_t &w2)
{
	w0 = salt0 ^ (static_cast<uint64_t>(gpu_id) << 32) ^ static_cast<uint64_t>(tid);
	w1 = salt1 + static_cast<uint64_t>(tid) * 0x9e3779b97f4a7c15ULL;
	w2 = salt2 ^ (static_cast<uint64_t>(tid) * 0xbf58476d1ce4e5b9ULL);
}

static __device__ __noinline__ void vanity_verify_and_record(
	int gpu_id,
	int window_bits,
	uint64_t w0, uint64_t w1, uint64_t w2, uint64_t w3,
	const ge256_precomp *__restrict__ bottom_table,
	const ge256_top_point *__restrict__ top_table,
	unsigned long long *keys_found,
	match_record *matches,
	unsigned long long *match_count)
{
	sha512_prefix_ctx sha_ctx;
	sha512_prefix_init(sha_ctx, w0, w1, w2);
	uint32_t scalar[8];
	sha512_32_clamped_scalar(sha_ctx, w3, scalar);

	unsigned char public_key[32];
	ge256_scalarmult_clamped_tobytes(public_key, scalar, window_bits, bottom_table, top_table);

	char encoded_key[45];
	size_t key_size = sizeof(encoded_key);
	if (base58_encode_device(encoded_key, &key_size, public_key, sizeof(public_key)))
	{
		int matched_prefix = -1;
		for (int index = 0; index < device_prefix_count; ++index)
		{
			if (matches_exact_prefix(encoded_key, device_prefix_ranges[index]))
			{
				matched_prefix = index;
				break;
			}
		}

		if (matched_prefix >= 0)
		{
			atomicAdd(keys_found, 1ULL);
			unsigned long long match_index = atomicAdd(match_count, 1ULL);
			if (match_index < MAX_MATCHES_PER_LAUNCH)
			{
				matches[match_index].gpu = gpu_id;
				store_seed_be64(matches[match_index].seed, w0, w1, w2, w3);
				memcpy(matches[match_index].public_key, public_key, sizeof(public_key));
			}
		}
	}
}

#endif // __CUDA_ARCH__

// Phase 1: Pure SHA-512 batch kernel (low register pressure, zero spills).
void __global__ vanity_phase1_sha512(
	int gpu_id,
	uint64_t salt0,
	uint64_t salt1,
	uint64_t salt2,
	uint64_t batch_w3,
	int cur_batch,
	uint32_t stride,
	uint4 *__restrict__ buf_Y)
{
#ifdef __CUDA_ARCH__
	uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
	uint64_t w0, w1, w2;
	derive_thread_w012(gpu_id, tid, salt0, salt1, salt2, w0, w1, w2);

	sha512_prefix_ctx sha_ctx;
	sha512_prefix_init(sha_ctx, w0, w1, w2);

	#pragma unroll 1
	for (int b = 0; b < cur_batch; ++b)
	{
		uint32_t scalar[8];
		sha512_32_clamped_scalar(sha_ctx, batch_w3 + static_cast<uint64_t>(b), scalar);
		store_soa_u32x8(buf_Y, static_cast<uint32_t>(b), stride, tid, scalar);
	}
#endif
}

// Phase 2: Pure Ed25519 signed-window scalar mult + running prefix products (zero spills!).
template <int W>
void __global__ VANITY_KERNEL_LAUNCH_BOUNDS vanity_phase2_ed25519(
	int cur_batch,
	uint32_t stride,
	const ge256_precomp *__restrict__ bottom_table,
	const ge256_top_point *__restrict__ top_table,
	uint4 *__restrict__ buf_Y,
	uint4 *__restrict__ buf_T,
	uint4 *__restrict__ buf_P)
{
#ifdef __CUDA_ARCH__
	uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
	fe256 acc;

	#pragma unroll 1
	for (int b = 0; b < cur_batch; ++b)
	{
		uint32_t scalar[8];
		load_soa_u32x8(scalar, buf_Y, static_cast<uint32_t>(b), stride, tid);

		fe256 cur_Y, cur_T;
		ge256_scalarmult_clamped_yt<W>(cur_Y, cur_T, scalar, bottom_table, top_table);
		store_soa_fe256(buf_Y, static_cast<uint32_t>(b), stride, tid, cur_Y);

		if (b == 0)
		{
			fe256_copy(acc, cur_T);
		}
		else
		{
			fe256_mul(acc, acc, cur_T);
			store_soa_fe256(buf_T, static_cast<uint32_t>(b - 1), stride, tid, cur_T);
		}
		store_soa_fe256(buf_P, static_cast<uint32_t>(b), stride, tid, acc);
	}
#endif
}

// Phase 3: Single Montgomery inversion + backward unwind + 64-bit prefix filter (zero spills!).
void __global__ vanity_phase3_inv_check(
	int gpu_id,
	int window_bits,
	uint64_t salt0,
	uint64_t salt1,
	uint64_t salt2,
	uint64_t batch_w3,
	int cur_batch,
	uint32_t stride,
	const ge256_precomp *__restrict__ bottom_table,
	const ge256_top_point *__restrict__ top_table,
	const uint4 *__restrict__ buf_Y,
	const uint4 *__restrict__ buf_T,
	const uint4 *__restrict__ buf_P,
	unsigned long long *keys_found,
	match_record *matches,
	unsigned long long *match_count)
{
#ifdef __CUDA_ARCH__
	uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;

	fe256 prod, inv;
	load_soa_fe256(prod, buf_P, static_cast<uint32_t>(cur_batch - 1), stride, tid);
	fe256_invert(inv, prod);

	#pragma unroll 1
	for (int b = cur_batch - 1; b >= 1; --b)
	{
		fe256 prev_P, this_T, this_Y, inv_T, y;
		load_soa_fe256(prev_P, buf_P, static_cast<uint32_t>(b - 1), stride, tid);
		load_soa_fe256(this_T, buf_T, static_cast<uint32_t>(b - 1), stride, tid);
		load_soa_fe256(this_Y, buf_Y, static_cast<uint32_t>(b), stride, tid);

		fe256_mul(inv_T, inv, prev_P);
		fe256_mul(inv, inv, this_T);
		fe256_mul(y, this_Y, inv_T);

		uint64_t head64 = fe256_head64_be(y);
		if (VANITY_UNLIKELY(fast_might_match_head64(head64)))
		{
			uint64_t w0, w1, w2;
			derive_thread_w012(gpu_id, tid, salt0, salt1, salt2, w0, w1, w2);
			vanity_verify_and_record(
				gpu_id, window_bits, w0, w1, w2, batch_w3 + static_cast<uint64_t>(b),
				bottom_table, top_table, keys_found, matches, match_count);
		}
	}

	// b = 0: inv is now T_0^-1
	{
		fe256 this_Y, y;
		load_soa_fe256(this_Y, buf_Y, 0u, stride, tid);
		fe256_mul(y, this_Y, inv);

		uint64_t head64 = fe256_head64_be(y);
		if (VANITY_UNLIKELY(fast_might_match_head64(head64)))
		{
			uint64_t w0, w1, w2;
			derive_thread_w012(gpu_id, tid, salt0, salt1, salt2, w0, w1, w2);
			vanity_verify_and_record(
				gpu_id, window_bits, w0, w1, w2, batch_w3,
				bottom_table, top_table, keys_found, matches, match_count);
		}
	}
#endif
}

bool vanity_window_bits_supported(int window_bits)
{
	switch (window_bits)
	{
	case 11: case 12: case 13: case 14: case 15:
	case 16: case 17: case 18: case 20: case 21: case 23:
		return true;
	default:
		return false;
	}
}

cudaError_t vanity_upload_prefixes(const prefix_range host_ranges[MAX_PATTERNS], int active_prefix_count)
{
	cudaError_t status = cudaMemcpyToSymbol(
		device_prefix_ranges, host_ranges, sizeof(prefix_range) * MAX_PATTERNS);
	if (status != cudaSuccess) return status;
	return cudaMemcpyToSymbol(device_prefix_count, &active_prefix_count, sizeof(active_prefix_count));
}

cudaError_t vanity_build_signed_table(int gpu, int window_bits, vanity_signed_device_table &table)
{
	table = {};
	if (!vanity_window_bits_supported(window_bits)) return cudaErrorInvalidValue;
	table.desc = make_signed_window_desc(window_bits);

	cudaError_t status = cudaSetDevice(gpu);
	if (status != cudaSuccess) return status;

	ge256_p3 *dev_anchors = NULL;
	ge256_p3 *dev_top_offset = NULL;

	status = cudaMalloc(&table.bottom_table, table.desc.bottom_bytes);
	if (status == cudaSuccess) status = cudaMalloc(&table.top_table, table.desc.top_bytes);
	if (status == cudaSuccess) status = cudaMalloc(&dev_anchors, table.desc.num_windows * sizeof(ge256_p3));
	if (status == cudaSuccess) status = cudaMalloc(&dev_top_offset, sizeof(ge256_p3));

	if (status != cudaSuccess)
	{
		cudaFree(dev_anchors);
		cudaFree(dev_top_offset);
		vanity_free_signed_table(table);
		return status;
	}

	build_signed_anchors_kernel<<<1, 1>>>(dev_anchors, dev_top_offset, window_bits, table.desc.num_windows);
	status = cudaGetLastError();

	if (status == cudaSuccess)
	{
		const uint32_t chunk_len = 64u;
		uint32_t bottom_threads = (table.desc.bottom_stride + chunk_len - 1u) / chunk_len;
		uint32_t block = 128u;
		dim3 grid_bottom((bottom_threads + block - 1u) / block, static_cast<unsigned int>(table.desc.bottom_windows));
		build_signed_bottom_table_kernel<<<grid_bottom, block>>>(
			table.bottom_table, dev_anchors,
			table.desc.bottom_windows, table.desc.bottom_stride, chunk_len);
		status = cudaGetLastError();
	}

	if (status == cudaSuccess)
	{
		const uint32_t chunk_len = 64u;
		uint32_t top_threads = (table.desc.top_entries + chunk_len - 1u) / chunk_len;
		uint32_t block = 128u;
		uint32_t grid_top = (top_threads + block - 1u) / block;
		build_signed_top_table_kernel<<<grid_top, block>>>(
			table.top_table, dev_anchors, dev_top_offset,
			table.desc.bottom_windows, table.desc.top_entries, chunk_len);
		status = cudaGetLastError();
	}

	if (status == cudaSuccess)
	{
		status = cudaDeviceSynchronize();
	}

	cudaFree(dev_anchors);
	cudaFree(dev_top_offset);

	if (status != cudaSuccess)
	{
		vanity_free_signed_table(table);
	}
	return status;
}

void vanity_free_signed_table(vanity_signed_device_table &table)
{
	if (table.bottom_table != NULL)
	{
		cudaFree(table.bottom_table);
		table.bottom_table = NULL;
	}
	if (table.top_table != NULL)
	{
		cudaFree(table.top_table);
		table.top_table = NULL;
	}
}

cudaError_t vanity_query_occupancy(int window_bits, int block_size, int *max_active_blocks)
{
	switch (window_bits)
	{
	case 11: return cudaOccupancyMaxActiveBlocksPerMultiprocessor(max_active_blocks, vanity_phase2_ed25519<11>, block_size, 0);
	case 12: return cudaOccupancyMaxActiveBlocksPerMultiprocessor(max_active_blocks, vanity_phase2_ed25519<12>, block_size, 0);
	case 13: return cudaOccupancyMaxActiveBlocksPerMultiprocessor(max_active_blocks, vanity_phase2_ed25519<13>, block_size, 0);
	case 14: return cudaOccupancyMaxActiveBlocksPerMultiprocessor(max_active_blocks, vanity_phase2_ed25519<14>, block_size, 0);
	case 15: return cudaOccupancyMaxActiveBlocksPerMultiprocessor(max_active_blocks, vanity_phase2_ed25519<15>, block_size, 0);
	case 16: return cudaOccupancyMaxActiveBlocksPerMultiprocessor(max_active_blocks, vanity_phase2_ed25519<16>, block_size, 0);
	case 17: return cudaOccupancyMaxActiveBlocksPerMultiprocessor(max_active_blocks, vanity_phase2_ed25519<17>, block_size, 0);
	case 18: return cudaOccupancyMaxActiveBlocksPerMultiprocessor(max_active_blocks, vanity_phase2_ed25519<18>, block_size, 0);
	case 20: return cudaOccupancyMaxActiveBlocksPerMultiprocessor(max_active_blocks, vanity_phase2_ed25519<20>, block_size, 0);
	case 21: return cudaOccupancyMaxActiveBlocksPerMultiprocessor(max_active_blocks, vanity_phase2_ed25519<21>, block_size, 0);
	case 23: return cudaOccupancyMaxActiveBlocksPerMultiprocessor(max_active_blocks, vanity_phase2_ed25519<23>, block_size, 0);
	default: return cudaErrorInvalidValue;
	}
}

template <int W>
static cudaError_t launch_triplets_for_w(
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
	unsigned long long *match_count)
{
	int offset = 0;
	while (offset < attempts_per_thread)
	{
		int cur_batch = attempts_per_thread - offset;
		if (cur_batch > scratch.batch_size) cur_batch = scratch.batch_size;
		uint64_t batch_w3 = salt3 + static_cast<uint64_t>(offset);

		vanity_phase1_sha512<<<grid_size, block_size>>>(
			gpu_id, salt0, salt1, salt2, batch_w3, cur_batch, scratch.stride, scratch.buf_Y);
		vanity_phase2_ed25519<W><<<grid_size, block_size>>>(
			cur_batch, scratch.stride, table.bottom_table, table.top_table,
			scratch.buf_Y, scratch.buf_T, scratch.buf_P);
		vanity_phase3_inv_check<<<grid_size, block_size>>>(
			gpu_id, W, salt0, salt1, salt2, batch_w3, cur_batch, scratch.stride,
			table.bottom_table, table.top_table,
			scratch.buf_Y, scratch.buf_T, scratch.buf_P,
			keys_found, matches, match_count);

		offset += cur_batch;
	}
	return cudaGetLastError();
}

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
	unsigned long long *match_count)
{
	switch (window_bits)
	{
	case 11: return launch_triplets_for_w<11>(grid_size, block_size, gpu_id, salt0, salt1, salt2, salt3, attempts_per_thread, table, scratch, keys_found, matches, match_count);
	case 12: return launch_triplets_for_w<12>(grid_size, block_size, gpu_id, salt0, salt1, salt2, salt3, attempts_per_thread, table, scratch, keys_found, matches, match_count);
	case 13: return launch_triplets_for_w<13>(grid_size, block_size, gpu_id, salt0, salt1, salt2, salt3, attempts_per_thread, table, scratch, keys_found, matches, match_count);
	case 14: return launch_triplets_for_w<14>(grid_size, block_size, gpu_id, salt0, salt1, salt2, salt3, attempts_per_thread, table, scratch, keys_found, matches, match_count);
	case 15: return launch_triplets_for_w<15>(grid_size, block_size, gpu_id, salt0, salt1, salt2, salt3, attempts_per_thread, table, scratch, keys_found, matches, match_count);
	case 16: return launch_triplets_for_w<16>(grid_size, block_size, gpu_id, salt0, salt1, salt2, salt3, attempts_per_thread, table, scratch, keys_found, matches, match_count);
	case 17: return launch_triplets_for_w<17>(grid_size, block_size, gpu_id, salt0, salt1, salt2, salt3, attempts_per_thread, table, scratch, keys_found, matches, match_count);
	case 18: return launch_triplets_for_w<18>(grid_size, block_size, gpu_id, salt0, salt1, salt2, salt3, attempts_per_thread, table, scratch, keys_found, matches, match_count);
	case 20: return launch_triplets_for_w<20>(grid_size, block_size, gpu_id, salt0, salt1, salt2, salt3, attempts_per_thread, table, scratch, keys_found, matches, match_count);
	case 21: return launch_triplets_for_w<21>(grid_size, block_size, gpu_id, salt0, salt1, salt2, salt3, attempts_per_thread, table, scratch, keys_found, matches, match_count);
	case 23: return launch_triplets_for_w<23>(grid_size, block_size, gpu_id, salt0, salt1, salt2, salt3, attempts_per_thread, table, scratch, keys_found, matches, match_count);
	default: return cudaErrorInvalidValue;
	}
}
