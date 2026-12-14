#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdio.h>
#include <string.h>
#include <vector>

#include <cuda_runtime.h>

#include "../config.h"
#include "base58_prefix.cuh"
#include "match_record.h"
#include "result_writer.h"
#include "vanity_kernel.cuh"
#include "vanity_search.h"

/* -- Types ----------------------------------------------------------------- */

typedef struct
{
	unsigned long long *device_keys_found[8];
	unsigned long long *device_match_counts[8];
	match_record *device_matches[8];
	std::vector<match_record> host_matches[8];
	vanity_signed_device_table signed_tables[8];
	vanity_batch_scratch scratch[8];
	int window_bits[8];
	int block_sizes[8];
	int grid_sizes[8];
	int gpu_count;
} config;

static volatile std::sig_atomic_t stop_requested = 0;

static void request_stop(int)
{
	stop_requested = 1;
}

#ifdef _WIN32
struct signal_state
{
	void (*sigint)(int);
	void (*sigterm)(int);
};

static signal_state install_signal_handlers()
{
	signal_state previous = {
		std::signal(SIGINT, request_stop),
		std::signal(SIGTERM, request_stop)};
	return previous;
}

static void restore_signal_handlers(const signal_state &previous)
{
	std::signal(SIGINT, previous.sigint);
	std::signal(SIGTERM, previous.sigterm);
}
#else
struct signal_state
{
	struct sigaction sigint;
	struct sigaction sigterm;
};

static signal_state install_signal_handlers()
{
	signal_state previous = {};
	struct sigaction action = {};
	action.sa_handler = request_stop;
	sigemptyset(&action.sa_mask);
	sigaction(SIGINT, &action, &previous.sigint);
	sigaction(SIGTERM, &action, &previous.sigterm);
	return previous;
}

static void restore_signal_handlers(const signal_state &previous)
{
	sigaction(SIGINT, &previous.sigint, NULL);
	sigaction(SIGTERM, &previous.sigterm, NULL);
}
#endif

/* -- Helpers --------------------------------------------------------------- */

bool vanity_setup(config &vanity, bool deterministic, const vanity_options &options);
bool vanity_run(config &vanity, const vanity_options &options);
void vanity_cleanup(config &vanity);

static size_t window_table_total_bytes(int W)
{
	signed_window_table_desc d = make_signed_window_desc(W);
	return d.bottom_bytes + d.top_bytes;
}

static int select_window_bits_heuristic(const cudaDeviceProp &device, size_t free_vram)
{
	const size_t headroom = 256ULL * 1024ULL * 1024ULL;
	size_t l2 = static_cast<size_t>(device.l2CacheSize);

	int preferred = 16;
	if (l2 >= 90ULL * 1024ULL * 1024ULL) preferred = 17;      // 84.8 MiB fits inside 96 MiB L2 (RTX 5090)
	else if (l2 >= 64ULL * 1024ULL * 1024ULL) preferred = 16; // 45.2 MiB fits inside 72 MiB L2 (RTX 4090)
	else if (free_vram >= 2ULL * 1024ULL * 1024ULL * 1024ULL) preferred = 21; // 1.125 GiB (11 adds)
	else if (free_vram >= 512ULL * 1024ULL * 1024ULL) preferred = 18;         // 168 MiB (13 adds)

	static const int fallback_order[] = {21, 20, 18, 17, 16, 15, 14, 13, 12, 11};
	if (window_table_total_bytes(preferred) + headroom <= free_vram)
	{
		return preferred;
	}
	for (int w : fallback_order)
	{
		if (window_table_total_bytes(w) + headroom <= free_vram)
		{
			return w;
		}
	}
	return 11;
}

static std::vector<int> build_auto_tune_candidates(const cudaDeviceProp &device, size_t free_vram)
{
	const size_t headroom = 256ULL * 1024ULL * 1024ULL;
	size_t l2 = static_cast<size_t>(device.l2CacheSize);

	std::vector<int> raw;
	if (l2 >= 40ULL * 1024ULL * 1024ULL)
	{
		// Large-L2 GPUs (RTX 4090 / 5090 / H100): compare L2-resident (16/17) vs wide-table (20/21/23).
		raw = {16, 17, 20, 21};
		if (free_vram >= 8ULL * 1024ULL * 1024ULL * 1024ULL)
		{
			raw.push_back(23);
		}
	}
	else if (l2 >= 24ULL * 1024ULL * 1024ULL)
	{
		raw = {15, 16, 18, 20, 21};
	}
	else
	{
		// Smaller-L2 GPUs (RTX 3070 Ti / 3080 / 3090 / older): compare mid vs wide tables.
		raw = {16, 18, 20, 21};
		if (free_vram < 512ULL * 1024ULL * 1024ULL)
		{
			raw = {12, 14, 16};
		}
	}

	std::vector<int> filtered;
	for (int w : raw)
	{
		if (vanity_window_bits_supported(w) &&
			window_table_total_bytes(w) + headroom <= free_vram)
		{
			filtered.push_back(w);
		}
	}
	if (filtered.empty())
	{
		filtered.push_back(select_window_bits_heuristic(device, free_vram));
	}
	return filtered;
}

static int auto_tune_window_bits(
	int gpu,
	const cudaDeviceProp &device,
	size_t free_vram,
	int grid_size,
	int block_size,
	const vanity_batch_scratch &scratch,
	unsigned long long *device_keys_found,
	match_record *device_matches,
	unsigned long long *device_match_counts)
{
	std::vector<int> candidates = build_auto_tune_candidates(device, free_vram);
	if (candidates.size() == 1)
	{
		return candidates[0];
	}

	auto tune_start = std::chrono::steady_clock::now();
	prefix_range empty_ranges[MAX_PATTERNS] = {};
	vanity_upload_prefixes(empty_ranges, 0);

	cudaEvent_t ev_start = NULL, ev_stop = NULL;
	if (cudaEventCreate(&ev_start) != cudaSuccess || cudaEventCreate(&ev_stop) != cudaSuccess)
	{
		if (ev_start) cudaEventDestroy(ev_start);
		if (ev_stop) cudaEventDestroy(ev_stop);
		return select_window_bits_heuristic(device, free_vram);
	}

	// Warmup 1 batch, then time 4 batches (e.g. 512 attempts/thread => ~12M keys on 3070 Ti, ~80-100ms).
	const int warmup_attempts = scratch.batch_size;
	const int probe_attempts = std::min(VANITY_ATTEMPTS_PER_EXECUTION, std::max(scratch.batch_size * 4, 256));
	const double probe_keys = static_cast<double>(grid_size) *
							  static_cast<double>(block_size) *
							  static_cast<double>(probe_attempts);

	int best_w = candidates[0];
	double best_mh_s = -1.0;

	for (int w : candidates)
	{
		vanity_signed_device_table cand_table = {};
		if (vanity_build_signed_table(gpu, w, cand_table) != cudaSuccess)
		{
			continue;
		}

		// Warmup clocks and caches
		cudaError_t status = vanity_launch_scan(
			w, grid_size, block_size, gpu,
			0x1111111111111111ULL, 0x2222222222222222ULL, 0x3333333333333333ULL, 0ULL,
			warmup_attempts, cand_table, scratch,
			device_keys_found, device_matches, device_match_counts);
		if (status == cudaSuccess) status = cudaEventRecord(ev_start);
		if (status == cudaSuccess)
		{
			status = vanity_launch_scan(
				w, grid_size, block_size, gpu,
				0x4444444444444444ULL, 0x5555555555555555ULL, 0x6666666666666666ULL, 1024ULL,
				probe_attempts, cand_table, scratch,
				device_keys_found, device_matches, device_match_counts);
		}
		if (status == cudaSuccess) status = cudaEventRecord(ev_stop);
		if (status == cudaSuccess) status = cudaEventSynchronize(ev_stop);

		float elapsed_ms = 0.0f;
		if (status == cudaSuccess)
		{
			status = cudaEventElapsedTime(&elapsed_ms, ev_start, ev_stop);
		}

		vanity_free_signed_table(cand_table);

		if (status == cudaSuccess && elapsed_ms > 0.0f)
		{
			double mh_s = probe_keys / (static_cast<double>(elapsed_ms) * 1000.0);
			double table_mib = static_cast<double>(window_table_total_bytes(w)) / (1024.0 * 1024.0);
			printf("AUTO_TUNE,gpu=%d,window_bits=%d,table_mib=%.1f,mh_s=%.2f\n",
				   gpu, w, table_mib, mh_s);
			if (mh_s > best_mh_s)
			{
				best_mh_s = mh_s;
				best_w = w;
			}
		}
	}

	cudaEventDestroy(ev_start);
	cudaEventDestroy(ev_stop);

	double total_ms = std::chrono::duration<double, std::milli>(
						  std::chrono::steady_clock::now() - tune_start)
						  .count();
	printf("AUTO_TUNE_SELECTED,gpu=%d,window_bits=%d,best_mh_s=%.2f,elapsed_ms=%.1f\n",
		   gpu, best_w, best_mh_s, total_ms);
	return best_w;
}

static int select_batch_size(size_t free_vram_bytes, uint32_t total_threads)
{
	int batch = VANITY_DEFAULT_BATCH_SIZE;
	const char *override_env = std::getenv("VANITY_BATCH_SIZE");
	if (override_env != NULL && override_env[0] != '\0')
	{
		int val = std::atoi(override_env);
		if (val >= 1 && val <= 256)
		{
			batch = val;
		}
	}
	// Cap scratch allocation to <= 25% of free VRAM so wide tables have ample room.
	size_t budget = free_vram_bytes / 4;
	while (batch > 8)
	{
		size_t needed = (static_cast<size_t>(3 * batch)) * 32ULL * static_cast<size_t>(total_threads);
		if (needed <= budget)
		{
			break;
		}
		batch /= 2;
	}
	return batch;
}

static uint64_t makeRandomU64()
{
	uint64_t value = 0;
	unsigned char *bytes = reinterpret_cast<unsigned char *>(&value);
	std::random_device rd;
	for (unsigned int b = 0; b < sizeof(value); ++b)
	{
		unsigned int r = rd();
		bytes[b] = static_cast<unsigned char>(r & 0xFFu);
	}
	return value;
}

static std::string getTimeStr()
{
	std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
	std::string s(30, '\0');
	std::strftime(&s[0], s.size(), "%Y-%m-%d %H:%M:%S", std::localtime(&now));
	return s;
}

static std::string format_attempts(std::uint64_t attempts)
{
	std::ostringstream output;
	output << std::fixed << std::setprecision(2)
		   << static_cast<double>(attempts) / 1000000.0 << "M";
	return output.str();
}

/* -- Engine API ------------------------------------------------------------ */

int run_vanity_search(const vanity_options &options)
{
	stop_requested = 0;
	signal_state previous_signals = install_signal_handlers();

	if (!initialize_result_writer())
	{
		restore_signal_handlers(previous_signals);
		return 1;
	}

	config vanity = {};
	if (!vanity_setup(vanity, false, options))
	{
		vanity_cleanup(vanity);
		restore_signal_handlers(previous_signals);
		return 1;
	}
	bool success = vanity_run(vanity, options);
	vanity_cleanup(vanity);
	restore_signal_handlers(previous_signals);
	return success ? 0 : 1;
}

/* -- Vanity Step Functions ------------------------------------------------- */

bool vanity_setup(config &vanity, bool deterministic, const vanity_options &options)
{
	printf("GPU: Initializing Memory\n");
	cudaError_t count_status = cudaGetDeviceCount(&vanity.gpu_count);
	if (count_status != cudaSuccess || vanity.gpu_count <= 0 || vanity.gpu_count > 8)
	{
		fprintf(stderr, "Expected between 1 and 8 visible CUDA devices, found %d\n", vanity.gpu_count);
		return false;
	}
	assert(options.prefix_count > 0 && options.prefix_count <= MAX_PATTERNS);
	prefix_range host_ranges[MAX_PATTERNS] = {};
	for (int i = 0; i < options.prefix_count; ++i)
	{
		build_prefix_range(options.prefixes[i], host_ranges[i]);
		printf("Prefix: %s (leading ones: %d)\n", host_ranges[i].prefix, host_ranges[i].leading_ones);
	}

	// Check explicit window override (CLI flag takes precedence over VANITY_WINDOW_BITS env var).
	int explicit_window_bits = 0;
	if (options.window_bits_override > 0)
	{
		if (!vanity_window_bits_supported(options.window_bits_override))
		{
			fprintf(stderr, "Unsupported --window-bits %d (supported: 11..18, 20, 21, 23)\n",
					options.window_bits_override);
			return false;
		}
		explicit_window_bits = options.window_bits_override;
	}
	else
	{
		const char *override_env = std::getenv("VANITY_WINDOW_BITS");
		if (override_env != NULL && override_env[0] != '\0')
		{
			int val = std::atoi(override_env);
			if (!vanity_window_bits_supported(val))
			{
				fprintf(stderr, "Unsupported VANITY_WINDOW_BITS=%s (supported: 11..18, 20, 21, 23)\n",
						override_env);
				return false;
			}
			explicit_window_bits = val;
		}
	}

	for (int i = 0; i < vanity.gpu_count; ++i)
	{
		cudaError_t status = cudaSetDevice(i);
		if (status != cudaSuccess)
		{
			fprintf(stderr, "GPU %d selection failed: %s\n", i, cudaGetErrorString(status));
			return false;
		}

		cudaDeviceProp device;
		cudaGetDeviceProperties(&device, i);

		if (VANITY_THREADS_PER_BLOCK > device.maxThreadsPerBlock)
		{
			fprintf(stderr, "GPU %d supports at most %d threads per block; build requests %d\n",
					i, device.maxThreadsPerBlock, VANITY_THREADS_PER_BLOCK);
			return false;
		}

		int maxActiveBlocks = 0;
		status = vanity_query_occupancy(16, VANITY_THREADS_PER_BLOCK, &maxActiveBlocks);
		if (status != cudaSuccess || maxActiveBlocks == 0)
		{
			fprintf(stderr, "GPU %d cannot launch kernel (registers=%s, block=%d): %s\n",
					i, VANITY_REGISTER_LIMIT, VANITY_THREADS_PER_BLOCK,
					cudaGetErrorString(status));
			return false;
		}

		vanity.block_sizes[i] = VANITY_THREADS_PER_BLOCK;
		vanity.grid_sizes[i] = maxActiveBlocks * device.multiProcessorCount;
		uint32_t total_threads = static_cast<uint32_t>(vanity.grid_sizes[i]) *
								 static_cast<uint32_t>(vanity.block_sizes[i]);

		// Allocate output & batch scratch buffers first so remaining free VRAM is exact.
		status = cudaMalloc(reinterpret_cast<void **>(&vanity.device_keys_found[i]), sizeof(unsigned long long));
		if (status == cudaSuccess)
			status = cudaMalloc(reinterpret_cast<void **>(&vanity.device_match_counts[i]), sizeof(unsigned long long));
		if (status == cudaSuccess)
			status = cudaMalloc(reinterpret_cast<void **>(&vanity.device_matches[i]),
								MAX_MATCHES_PER_LAUNCH * sizeof(match_record));
		if (status != cudaSuccess)
		{
			fprintf(stderr, "GPU %d output buffer allocation failed: %s\n", i, cudaGetErrorString(status));
			return false;
		}
		vanity.host_matches[i].resize(MAX_MATCHES_PER_LAUNCH);
		cudaMemset(vanity.device_keys_found[i], 0, sizeof(unsigned long long));
		cudaMemset(vanity.device_match_counts[i], 0, sizeof(unsigned long long));

		size_t free_bytes = 0, total_bytes = 0;
		cudaMemGetInfo(&free_bytes, &total_bytes);
		int batch_size = select_batch_size(free_bytes, total_threads);

		vanity.scratch[i].batch_size = batch_size;
		vanity.scratch[i].stride = total_threads;
		{
			size_t yp_u4 = static_cast<size_t>(2 * batch_size) * static_cast<size_t>(total_threads);
			size_t t_u4 = (batch_size > 1)
							  ? static_cast<size_t>(2 * (batch_size - 1)) * static_cast<size_t>(total_threads)
							  : 1ULL;
			status = cudaMalloc(&vanity.scratch[i].buf_Y, yp_u4 * sizeof(uint4));
			if (status == cudaSuccess) status = cudaMalloc(&vanity.scratch[i].buf_P, yp_u4 * sizeof(uint4));
			if (status == cudaSuccess) status = cudaMalloc(&vanity.scratch[i].buf_T, t_u4 * sizeof(uint4));
			if (status != cudaSuccess)
			{
				fprintf(stderr, "GPU %d batch scratch allocation failed (batch=%d): %s\n",
						i, batch_size, cudaGetErrorString(status));
				return false;
			}
		}

		cudaMemGetInfo(&free_bytes, &total_bytes);
		int win_bits = explicit_window_bits;
		if (win_bits == 0)
		{
			if (options.auto_tune && !deterministic)
			{
				win_bits = auto_tune_window_bits(
					i, device, free_bytes,
					vanity.grid_sizes[i], vanity.block_sizes[i], vanity.scratch[i],
					vanity.device_keys_found[i], vanity.device_matches[i],
					vanity.device_match_counts[i]);
			}
			else
			{
				win_bits = select_window_bits_heuristic(device, free_bytes);
			}
		}
		vanity.window_bits[i] = win_bits;

		auto t0 = std::chrono::steady_clock::now();
		status = vanity_build_signed_table(i, win_bits, vanity.signed_tables[i]);
		if (status != cudaSuccess)
		{
			fprintf(stderr, "GPU %d signed window table (W=%d) build failed: %s\n",
					i, win_bits, cudaGetErrorString(status));
			return false;
		}
		double build_ms = std::chrono::duration<double, std::milli>(
							  std::chrono::steady_clock::now() - t0)
							  .count();
		size_t table_bytes = vanity.signed_tables[i].desc.bottom_bytes +
							 vanity.signed_tables[i].desc.top_bytes;
		printf("SIGNED_TABLE_BUILT,gpu=%d,window_bits=%d,bytes=%llu,l2_bytes=%d,elapsed_ms=%.3f\n",
			   i, win_bits, static_cast<unsigned long long>(table_bytes),
			   device.l2CacheSize, build_ms);

		int active_prefix_count = deterministic ? 0 : options.prefix_count;
		status = vanity_upload_prefixes(host_ranges, active_prefix_count);
		if (status != cudaSuccess)
		{
			fprintf(stderr, "GPU %d prefix upload failed: %s\n", i, cudaGetErrorString(status));
			return false;
		}

		printf("GPU: %d (%s) -- Registers: %s, Block: %d, Active blocks/SM: %d, Grid: %d, SMs: %d, W: %d, Batch: %d\n",
			   i,
			   device.name,
			   VANITY_REGISTER_LIMIT,
			   vanity.block_sizes[i],
			   maxActiveBlocks,
			   vanity.grid_sizes[i],
			   device.multiProcessorCount,
			   win_bits,
			   batch_size);
	}

	printf("END: Initializing Memory\n");
	return true;
}

bool vanity_run(config &vanity, const vanity_options &options)
{
	std::uint64_t executions_total = 0;
	std::uint64_t executions_this_iteration;

	std::uint64_t keys_found_total = 0;
	std::uint64_t keys_found_this_iteration;

	uint64_t base_salt0 = makeRandomU64();
	uint64_t base_salt1 = makeRandomU64();
	uint64_t base_salt2 = makeRandomU64();
	uint64_t base_salt3 = makeRandomU64();

	for (int iter = 0; iter < options.max_iterations; ++iter)
	{
		if (stop_requested)
		{
			printf("Search interrupted, cleaning up GPUs.\n");
			return true;
		}
		auto start = std::chrono::high_resolution_clock::now();

		executions_this_iteration = 0;

		uint64_t iter_salt0 = base_salt0 ^ (static_cast<uint64_t>(iter) * 0x9e3779b97f4a7c15ULL);
		uint64_t iter_salt1 = base_salt1 + static_cast<uint64_t>(iter) * 0xbf58476d1ce4e5b9ULL;
		uint64_t iter_salt2 = base_salt2 ^ (static_cast<uint64_t>(iter) * 0x94d049bb133111ebULL);
		uint64_t iter_salt3 = base_salt3 + static_cast<uint64_t>(iter) * static_cast<uint64_t>(VANITY_ATTEMPTS_PER_EXECUTION);

		// Run on all GPUs
		for (int g = 0; g < vanity.gpu_count; ++g)
		{
			cudaError_t status = cudaSetDevice(g);
			if (status == cudaSuccess)
			{
				status = cudaMemsetAsync(vanity.device_keys_found[g], 0, sizeof(unsigned long long));
			}
			if (status == cudaSuccess)
			{
				status = cudaMemsetAsync(vanity.device_match_counts[g], 0, sizeof(unsigned long long));
			}
			if (status != cudaSuccess)
			{
				fprintf(stderr, "VANITY_CUDA_FAIL,stage=prepare,gpu=%d,error=%s\n",
						g, cudaGetErrorString(status));
				return false;
			}
			status = vanity_launch_scan(
				vanity.window_bits[g],
				vanity.grid_sizes[g],
				vanity.block_sizes[g],
				g,
				iter_salt0,
				iter_salt1,
				iter_salt2,
				iter_salt3,
				VANITY_ATTEMPTS_PER_EXECUTION,
				vanity.signed_tables[g],
				vanity.scratch[g],
				vanity.device_keys_found[g],
				vanity.device_matches[g],
				vanity.device_match_counts[g]);
			if (status != cudaSuccess)
			{
				fprintf(stderr, "VANITY_CUDA_FAIL,stage=launch,gpu=%d,error=%s\n",
						g, cudaGetErrorString(status));
				return false;
			}
			executions_this_iteration +=
				static_cast<std::uint64_t>(vanity.grid_sizes[g]) *
				static_cast<std::uint64_t>(vanity.block_sizes[g]) *
				static_cast<std::uint64_t>(VANITY_ATTEMPTS_PER_EXECUTION);
		}

		for (int g = 0; g < vanity.gpu_count; ++g)
		{
			cudaError_t status = cudaSetDevice(g);
			if (status == cudaSuccess)
			{
				status = cudaDeviceSynchronize();
			}
			if (status != cudaSuccess)
			{
				fprintf(stderr, "VANITY_CUDA_FAIL,stage=synchronize,gpu=%d,error=%s\n",
						g, cudaGetErrorString(status));
				return false;
			}
		}
		if (stop_requested)
		{
			printf("Search interrupted, cleaning up GPUs.\n");
			return true;
		}
		auto finish = std::chrono::high_resolution_clock::now();

		for (int g = 0; g < vanity.gpu_count; ++g)
		{
			cudaError_t status = cudaSetDevice(g);
			if (status == cudaSuccess)
			{
				status = cudaMemcpy(&keys_found_this_iteration,
									vanity.device_keys_found[g], sizeof(keys_found_this_iteration),
									cudaMemcpyDeviceToHost);
			}
			if (status != cudaSuccess)
			{
				fprintf(stderr, "VANITY_CUDA_FAIL,stage=read_keys,gpu=%d,error=%s\n",
						g, cudaGetErrorString(status));
				return false;
			}
			keys_found_total += keys_found_this_iteration;
			unsigned long long match_count = 0;
			status = cudaMemcpy(&match_count, vanity.device_match_counts[g],
								sizeof(match_count),
								cudaMemcpyDeviceToHost);
			if (status != cudaSuccess)
			{
				fprintf(stderr, "VANITY_CUDA_FAIL,stage=read_matches,gpu=%d,error=%s\n",
						g, cudaGetErrorString(status));
				return false;
			}
			int saved_match_count = static_cast<int>(std::min(
				match_count,
				static_cast<unsigned long long>(MAX_MATCHES_PER_LAUNCH)));
			if (saved_match_count > 0)
			{
				status = cudaMemcpy(vanity.host_matches[g].data(), vanity.device_matches[g],
									saved_match_count * sizeof(match_record), cudaMemcpyDeviceToHost);
				if (status != cudaSuccess)
				{
					fprintf(stderr, "VANITY_CUDA_FAIL,stage=read_match_records,gpu=%d,error=%s\n",
							g, cudaGetErrorString(status));
					return false;
				}
				for (int match = 0; match < saved_match_count; ++match)
				{
					if (!write_match(vanity.host_matches[g][match]))
					{
						return false;
					}
				}
			}
			if (match_count > MAX_MATCHES_PER_LAUNCH)
			{
				fprintf(stderr, "MATCH_BUFFER_OVERFLOW,gpu=%d,found=%llu,saved=%d\n",
						g, static_cast<unsigned long long>(match_count),
						MAX_MATCHES_PER_LAUNCH);
			}
		}
		executions_total += executions_this_iteration;

		// Print out performance Summary
		std::chrono::duration<double> elapsed = finish - start;
		printf("%s Iteration %d Attempts: %s in %f at %.2f MH/s - Total Attempts %s - keys found %llu\n",
			   getTimeStr().c_str(),
			   iter + 1,
			   format_attempts(executions_this_iteration).c_str(),
			   elapsed.count(),
			   executions_this_iteration / elapsed.count() / 1000000.0,
			   format_attempts(executions_total).c_str(),
			   static_cast<unsigned long long>(keys_found_total));

		if (keys_found_total >= options.stop_after_keys_found)
		{
			printf("Enough keys found, Done! \n");
			return true;
		}
	}

	printf("Iterations complete, Done!\n");
	return true;
}

void vanity_cleanup(config &vanity)
{
	for (int gpu = 0; gpu < vanity.gpu_count; ++gpu)
	{
		cudaSetDevice(gpu);
		if (vanity.device_keys_found[gpu]) cudaFree(vanity.device_keys_found[gpu]);
		if (vanity.device_match_counts[gpu]) cudaFree(vanity.device_match_counts[gpu]);
		if (vanity.device_matches[gpu]) cudaFree(vanity.device_matches[gpu]);
		if (vanity.scratch[gpu].buf_Y) cudaFree(vanity.scratch[gpu].buf_Y);
		if (vanity.scratch[gpu].buf_T) cudaFree(vanity.scratch[gpu].buf_T);
		if (vanity.scratch[gpu].buf_P) cudaFree(vanity.scratch[gpu].buf_P);
		vanity_free_signed_table(vanity.signed_tables[gpu]);
	}
}
