#ifndef SEARCH_ED25519_GE256_CUH
#define SEARCH_ED25519_GE256_CUH

#include <stdint.h>
#include <cuda_runtime.h>

#include "ed25519_fe256.cuh"

// 96-byte 16-byte-aligned precomputed point (y+x, y-x, 2*d*x*y)
struct alignas(16) ge256_precomp
{
	fe256 yplusx;
	fe256 yminusx;
	fe256 xy2d;
};

// 96-byte 16-byte-aligned affine top-window point (x, y, x*y) with Z = 1 implicitly
struct alignas(16) ge256_top_point
{
	fe256 X;
	fe256 Y;
	fe256 T;
};

struct ge256_p3
{
	fe256 X;
	fe256 Y;
	fe256 Z;
	fe256 T;
};

struct ge256_p1p1
{
	fe256 X;
	fe256 Y;
	fe256 Z;
	fe256 T;
};

struct ge256_cached
{
	fe256 YplusX;
	fe256 YminusX;
	fe256 Z;
	fe256 T2d;
};

// Table metadata for signed window width W (11 <= W <= 17)
struct signed_window_table_desc
{
	int window_bits;
	int num_windows;        // N = ceil(251 / W)
	int bottom_windows;     // N - 1
	int top_window_bits;    // 251 - (N - 1) * W
	uint32_t bottom_stride; // (1 << (W - 1)) + 1
	uint32_t top_entries;   // (1 << top_window_bits) + 1
	size_t bottom_bytes;
	size_t top_bytes;
};

static inline signed_window_table_desc make_signed_window_desc(int W)
{
	signed_window_table_desc d = {};
	d.window_bits = W;
	d.num_windows = (251 + W - 1) / W;
	d.bottom_windows = d.num_windows - 1;
	d.top_window_bits = 251 - d.bottom_windows * W;
	d.bottom_stride = (1u << (W - 1)) + 1u;
	d.top_entries = (1u << d.top_window_bits) + 1u;
	d.bottom_bytes = static_cast<size_t>(d.bottom_windows) *
					 static_cast<size_t>(d.bottom_stride) * sizeof(ge256_precomp);
	d.top_bytes = static_cast<size_t>(d.top_entries) * sizeof(ge256_top_point);
	return d;
}

#ifdef __CUDA_ARCH__

// Ed25519 constants in canonical little-endian 8x32-bit form
static __device__ __forceinline__ fe256 ed25519_const_d2()
{
	fe256 r = {{0x26b2f159u, 0xebd69b94u, 0x8283b156u, 0x00e0149au,
				0xeef3d130u, 0x198e80f2u, 0x56dffce7u, 0x2406d9dcu}};
	return r;
}

static __device__ __forceinline__ ge256_p3 ed25519_basepoint_p3()
{
	ge256_p3 b;
	b.X = {{0x8f25d51au, 0xc9562d60u, 0x9525a7b2u, 0x692cc760u,
			0xfdd6dc5cu, 0xc0a4e231u, 0xcd6e53feu, 0x216936d3u}};
	b.Y = {{0x66666658u, 0x66666666u, 0x66666666u, 0x66666666u,
			0x66666666u, 0x66666666u, 0x66666666u, 0x66666666u}};
	fe256_one(b.Z);
	b.T = {{0xa5b7dda3u, 0x6dde8ab3u, 0x775152f5u, 0x20f09f80u,
			0x64abe37du, 0x66ea4e8eu, 0xd78b7665u, 0x67875f0fu}};
	return b;
}

static __device__ __forceinline__ void ge256_p3_0(ge256_p3 &h)
{
	fe256_zero(h.X);
	fe256_one(h.Y);
	fe256_one(h.Z);
	fe256_zero(h.T);
}

static __device__ __forceinline__ void fe256_cswap_mask(fe256 &a, fe256 &b, uint32_t mask)
{
	#pragma unroll
	for (int i = 0; i < 8; ++i)
	{
		uint32_t diff = (a.v[i] ^ b.v[i]) & mask;
		a.v[i] ^= diff;
		b.v[i] ^= diff;
	}
}

static __device__ __forceinline__ void fe256_select_mask(
	fe256 &out, const fe256 &a, const fe256 &b, uint32_t mask)
{
	#pragma unroll
	for (int i = 0; i < 8; ++i)
	{
		out.v[i] = (b.v[i] & mask) | (a.v[i] & ~mask);
	}
}

static __device__ __forceinline__ void ge256_p1p1_to_p3(ge256_p3 &r, const ge256_p1p1 &p)
{
	fe256_mul(r.X, p.X, p.T);
	fe256_mul(r.Y, p.Y, p.Z);
	fe256_mul(r.Z, p.Z, p.T);
	fe256_mul(r.T, p.X, p.Y);
}

static __device__ __forceinline__ void ge256_p3_dbl(ge256_p3 &r, const ge256_p3 &p)
{
	ge256_p1p1 t;
	fe256 t0, sumxy;
	fe256_sq(t.X, p.X);
	fe256_sq(t.Z, p.Y);
	fe256_sq(t.T, p.Z);
	fe256_add(t.T, t.T, t.T);
	fe256_add(sumxy, p.X, p.Y);
	fe256_sq(t0, sumxy);
	fe256_add(t.Y, t.Z, t.X);
	fe256_sub(t.Z, t.Z, t.X);
	fe256_sub(t.X, t0, t.Y);
	fe256_sub(t.T, t.T, t.Z);
	ge256_p1p1_to_p3(r, t);
}

static __device__ __forceinline__ void ge256_p3_to_cached(ge256_cached &r, const ge256_p3 &p)
{
	fe256 d2 = ed25519_const_d2();
	fe256_add(r.YplusX, p.Y, p.X);
	fe256_sub(r.YminusX, p.Y, p.X);
	fe256_copy(r.Z, p.Z);
	fe256_mul(r.T2d, p.T, d2);
}

static __device__ __forceinline__ void ge256_add_p3(ge256_p3 &r, const ge256_p3 &p, const ge256_cached &q)
{
	ge256_p1p1 s;
	fe256 t0;
	fe256_add(s.X, p.Y, p.X);
	fe256_sub(s.Y, p.Y, p.X);
	fe256_mul(s.Z, s.X, q.YplusX);
	fe256_mul(s.Y, s.Y, q.YminusX);
	fe256_mul(s.T, q.T2d, p.T);
	fe256_mul(s.X, p.Z, q.Z);
	fe256_add(t0, s.X, s.X);
	fe256_sub(s.X, s.Z, s.Y);
	fe256_add(s.Y, s.Z, s.Y);
	fe256_add(s.Z, t0, s.T);
	fe256_sub(s.T, t0, s.T);
	ge256_p1p1_to_p3(r, s);
}

// 100% branchless signed mixed addition (zero warp divergence, minimized live registers).
// If neg_mask == 0 computes p + q; if neg_mask == 0xFFFFFFFF computes p - q.
static __device__ __forceinline__ void ge256_madd_signed_branchless(
	ge256_p1p1 &r, const ge256_p3 &p, const ge256_precomp *q, uint32_t neg_mask)
{
	fe256 q0, q1, a, b, c, t0;
	fe256_load_ldg(q0, &q->yplusx);
	fe256_load_ldg(q1, &q->yminusx);
	fe256_cswap_mask(q0, q1, neg_mask);

	// Reuse t0 for yp then ym so peak live registers stay minimal.
	fe256_add(t0, p.Y, p.X);
	fe256_mul(a, t0, q0);
	fe256_sub(t0, p.Y, p.X);
	fe256_mul(b, t0, q1);

	// q0, q1, p.X, p.Y are now dead; reuse q0 for q->xy2d!
	fe256_load_ldg(q0, &q->xy2d);
	fe256_mul(c, p.T, q0);
	fe256_add(t0, p.Z, p.Z);

	fe256_sub(r.X, a, b);
	fe256_add(r.Y, a, b);
	fe256_add(r.Z, t0, c);
	fe256_sub(r.T, t0, c);
	fe256_cswap_mask(r.Z, r.T, neg_mask);
}

// 100% branchless final-step signed mixed addition producing ONLY (out_Y, out_T)
// where affine y = out_Y / out_T. Skips ge256_p1p1_to_p3 (saves 4 fe256_mul!).
static __device__ __forceinline__ void ge256_madd_signed_yt_branchless(
	fe256 &out_Y, fe256 &out_T, const ge256_p3 &p, const ge256_precomp *q, uint32_t neg_mask)
{
	fe256 q0, q1, a, b, c, t0;
	fe256_load_ldg(q0, &q->yplusx);
	fe256_load_ldg(q1, &q->yminusx);
	fe256_cswap_mask(q0, q1, neg_mask);

	fe256_add(t0, p.Y, p.X);
	fe256_mul(a, t0, q0);
	fe256_sub(t0, p.Y, p.X);
	fe256_mul(b, t0, q1);

	fe256_load_ldg(q0, &q->xy2d);
	fe256_mul(c, p.T, q0);
	fe256_add(t0, p.Z, p.Z);

	fe256_add(out_Y, a, b);
	fe256_sub(q0, t0, c);
	fe256_add(q1, t0, c);
	fe256_select_mask(out_T, q0, q1, neg_mask);
}

// Shift 8-word unsigned integer right by K bits (1 <= K <= 31) in registers.
template <int K>
static __device__ __forceinline__ void shr_u256(
	uint32_t &s0, uint32_t &s1, uint32_t &s2, uint32_t &s3,
	uint32_t &s4, uint32_t &s5, uint32_t &s6, uint32_t &s7)
{
	s0 = __funnelshift_r(s0, s1, K);
	s1 = __funnelshift_r(s1, s2, K);
	s2 = __funnelshift_r(s2, s3, K);
	s3 = __funnelshift_r(s3, s4, K);
	s4 = __funnelshift_r(s4, s5, K);
	s5 = __funnelshift_r(s5, s6, K);
	s6 = __funnelshift_r(s6, s7, K);
	s7 >>= K;
}

// Fast clamped scalar multiplication returning ONLY (out_Y, out_T) where affine y = out_Y / out_T.
// Uses register-resident streaming shift (zero local-memory arrays) and branchless signed madd.
template <int W>
static __device__ __forceinline__ void ge256_scalarmult_clamped_yt(
	fe256 &out_Y, fe256 &out_T,
	const uint32_t scalar[8],
	const ge256_precomp *__restrict__ bottom_table,
	const ge256_top_point *__restrict__ top_table)
{
	constexpr int N = (251 + W - 1) / W;
	constexpr int BOTTOM_N = N - 1;
	constexpr int TOP_BITS = 251 - BOTTOM_N * W;
	constexpr uint32_t STRIDE = (1u << (W - 1)) + 1u;
	constexpr uint32_t MASK_W = (1u << W) - 1u;
	constexpr uint32_t MASK_TOP = (1u << TOP_BITS) - 1u;
	constexpr int32_t HALF = 1 << (W - 1);

	// Shift off bottom 3 zero bits once -> 251 variable bits sit at bit 0..250.
	uint32_t s0 = scalar[0], s1 = scalar[1], s2 = scalar[2], s3 = scalar[3];
	uint32_t s4 = scalar[4], s5 = scalar[5], s6 = scalar[6], s7 = scalar[7] & 0x3FFFFFFFu;
	shr_u256<3>(s0, s1, s2, s3, s4, s5, s6, s7);

	// Pass 1 (tiny ALU-only scan): find carry into top window & top_digit.
	uint32_t top_digit;
	{
		uint32_t t0 = s0, t1 = s1, t2 = s2, t3 = s3;
		uint32_t t4 = s4, t5 = s5, t6 = s6, t7 = s7;
		int32_t carry_scan = 0;
		#pragma unroll
		for (int i = 0; i < BOTTOM_N; ++i)
		{
			int32_t v = static_cast<int32_t>(t0 & MASK_W) + carry_scan;
			carry_scan = (v + HALF) >> W;
			shr_u256<W>(t0, t1, t2, t3, t4, t5, t6, t7);
		}
		top_digit = (t0 & MASK_TOP) + static_cast<uint32_t>(carry_scan);
	}

	// Initialize accumulator from top_table[top_digit] (has 2^254 * B baked in, Z = 1).
	ge256_p3 h;
	const ge256_top_point *tp = &top_table[top_digit];
	fe256_load_ldg(h.X, &tp->X);
	fe256_load_ldg(h.Y, &tp->Y);
	fe256_one(h.Z);
	fe256_load_ldg(h.T, &tp->T);

	// Pass 2: stream signed bottom digits 0 .. BOTTOM_N - 2 with full p1p1_to_p3.
	int32_t carry = 0;
	ge256_p1p1 sum;
	#pragma unroll 1
	for (int i = 0; i < BOTTOM_N - 1; ++i)
	{
		int32_t v = static_cast<int32_t>(s0 & MASK_W) + carry;
		carry = (v + HALF) >> W;
		int32_t d = v - (carry << W);
		shr_u256<W>(s0, s1, s2, s3, s4, s5, s6, s7);

		uint32_t neg_mask = static_cast<uint32_t>(d >> 31);
		uint32_t idx = (static_cast<uint32_t>(d) ^ neg_mask) - neg_mask;
		const ge256_precomp *q = &bottom_table[static_cast<size_t>(i) * STRIDE + idx];
		ge256_madd_signed_branchless(sum, h, q, neg_mask);
		ge256_p1p1_to_p3(h, sum);
	}

	// Final window (BOTTOM_N - 1): compute ONLY (out_Y, out_T), skipping p1p1_to_p3!
	{
		int32_t v = static_cast<int32_t>(s0 & MASK_W) + carry;
		carry = (v + HALF) >> W;
		int32_t d = v - (carry << W);
		uint32_t neg_mask = static_cast<uint32_t>(d >> 31);
		uint32_t idx = (static_cast<uint32_t>(d) ^ neg_mask) - neg_mask;
		const ge256_precomp *q = &bottom_table[static_cast<size_t>(BOTTOM_N - 1) * STRIDE + idx];
		ge256_madd_signed_yt_branchless(out_Y, out_T, h, q, neg_mask);
	}
}

static __device__ __forceinline__ void shr_u256_dyn(
	uint32_t &s0, uint32_t &s1, uint32_t &s2, uint32_t &s3,
	uint32_t &s4, uint32_t &s5, uint32_t &s6, uint32_t &s7, int K)
{
	s0 = __funnelshift_r(s0, s1, K);
	s1 = __funnelshift_r(s1, s2, K);
	s2 = __funnelshift_r(s2, s3, K);
	s3 = __funnelshift_r(s3, s4, K);
	s4 = __funnelshift_r(s4, s5, K);
	s5 = __funnelshift_r(s5, s6, K);
	s6 = __funnelshift_r(s6, s7, K);
	s7 >>= K;
}

// Exact full clamped scalar mult + Ed25519 32-byte pubkey encoding (rare match path).
// Runtime W avoids instantiating N duplicate slow-path / fe256_invert kernels across universal arches.
static __device__ __noinline__ void ge256_scalarmult_clamped_tobytes(
	unsigned char public_key[32],
	const uint32_t scalar[8],
	int W,
	const ge256_precomp *__restrict__ bottom_table,
	const ge256_top_point *__restrict__ top_table)
{
	const int N = (251 + W - 1) / W;
	const int BOTTOM_N = N - 1;
	const int TOP_BITS = 251 - BOTTOM_N * W;
	const uint32_t STRIDE = (1u << (W - 1)) + 1u;
	const uint32_t MASK_W = (1u << W) - 1u;
	const uint32_t MASK_TOP = (1u << TOP_BITS) - 1u;
	const int32_t HALF = 1 << (W - 1);

	uint32_t s0 = scalar[0], s1 = scalar[1], s2 = scalar[2], s3 = scalar[3];
	uint32_t s4 = scalar[4], s5 = scalar[5], s6 = scalar[6], s7 = scalar[7] & 0x3FFFFFFFu;
	shr_u256<3>(s0, s1, s2, s3, s4, s5, s6, s7);

	uint32_t top_digit;
	{
		uint32_t t0 = s0, t1 = s1, t2 = s2, t3 = s3;
		uint32_t t4 = s4, t5 = s5, t6 = s6, t7 = s7;
		int32_t carry = 0;
		for (int i = 0; i < BOTTOM_N; ++i)
		{
			int32_t v = static_cast<int32_t>(t0 & MASK_W) + carry;
			carry = (v + HALF) >> W;
			shr_u256_dyn(t0, t1, t2, t3, t4, t5, t6, t7, W);
		}
		top_digit = (t0 & MASK_TOP) + static_cast<uint32_t>(carry);
	}

	ge256_p3 h;
	const ge256_top_point *tp = &top_table[top_digit];
	fe256_load_ldg(h.X, &tp->X);
	fe256_load_ldg(h.Y, &tp->Y);
	fe256_one(h.Z);
	fe256_load_ldg(h.T, &tp->T);

	int32_t carry = 0;
	ge256_p1p1 sum;
	for (int i = 0; i < BOTTOM_N; ++i)
	{
		int32_t v = static_cast<int32_t>(s0 & MASK_W) + carry;
		carry = (v + HALF) >> W;
		int32_t d = v - (carry << W);
		shr_u256_dyn(s0, s1, s2, s3, s4, s5, s6, s7, W);

		uint32_t neg_mask = static_cast<uint32_t>(d >> 31);
		uint32_t idx = (static_cast<uint32_t>(d) ^ neg_mask) - neg_mask;
		const ge256_precomp *q = &bottom_table[static_cast<size_t>(i) * STRIDE + idx];
		ge256_madd_signed_branchless(sum, h, q, neg_mask);
		ge256_p1p1_to_p3(h, sum);
	}

	fe256 recip, x, y;
	fe256_invert(recip, h.Z);
	fe256_mul(x, h.X, recip);
	fe256_mul(y, h.Y, recip);
	fe256_tobytes(public_key, y);
	public_key[31] ^= static_cast<unsigned char>(fe256_isnegative(x) << 7);
}

// Compute k * P using simple double-and-add (used only during fast GPU table generation).
static __device__ void ge256_scalarmult_u32(ge256_p3 &out, const ge256_p3 &base, uint32_t k)
{
	ge256_p3_0(out);
	if (k == 0) return;
	ge256_p3 cur = base;
	while (k > 0)
	{
		if (k & 1u)
		{
			ge256_cached c;
			ge256_p3_to_cached(c, cur);
			ge256_add_p3(out, out, c);
		}
		k >>= 1;
		if (k > 0)
		{
			ge256_p3_dbl(cur, cur);
		}
	}
}

#endif // __CUDA_ARCH__

#ifdef VANITY_KERNEL_TU
// GPU kernels to build the signed window tables in < 2 ms directly on each GPU.
static __global__ void build_signed_anchors_kernel(
	ge256_p3 *window_anchors, // N anchors: 2^(3 + i*W) * B
	ge256_p3 *top_offset,     // 2^254 * B
	int W, int N)
{
	if (blockIdx.x != 0 || threadIdx.x != 0) return;
#ifdef __CUDA_ARCH__
	ge256_p3 p = ed25519_basepoint_p3();
	// Advance to 2^3 * B = 8 * B
	for (int b = 0; b < 3; ++b) ge256_p3_dbl(p, p);

	int cur_exp = 3;
	for (int i = 0; i < N; ++i)
	{
		window_anchors[i] = p;
		int target_exp = (i + 1 < N) ? (3 + (i + 1) * W) : 254;
		while (cur_exp < target_exp)
		{
			ge256_p3_dbl(p, p);
			++cur_exp;
		}
	}
	*top_offset = p; // 2^254 * B
#endif
}

// Each thread builds a contiguous chunk [start_k, end_k) for one bottom window using
// Montgomery batch inversion in registers/local scratch (chunk_len <= 256).
static __global__ void build_signed_bottom_table_kernel(
	ge256_precomp *bottom_table,
	const ge256_p3 *window_anchors,
	int bottom_windows,
	uint32_t bottom_stride,
	uint32_t chunk_len)
{
#ifdef __CUDA_ARCH__
	int win = blockIdx.y;
	if (win >= bottom_windows) return;

	uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
	uint32_t start_k = tid * chunk_len;
	if (start_k >= bottom_stride) return;
	uint32_t end_k = start_k + chunk_len;
	if (end_k > bottom_stride) end_k = bottom_stride;

	ge256_precomp *row = bottom_table + static_cast<size_t>(win) * bottom_stride;

	uint32_t k = start_k;
	if (k == 0)
	{
		fe256_one(row[0].yplusx);
		fe256_one(row[0].yminusx);
		fe256_zero(row[0].xy2d);
		++k;
	}
	if (k >= end_k) return;

	uint32_t count = end_k - k;
	ge256_p3 anchor = window_anchors[win];
	ge256_cached cached_anchor;
	ge256_p3_to_cached(cached_anchor, anchor);

	// Step through chunk points, accumulating prefix products of Z.
	ge256_p3 pts[64];
	fe256 pref[64];
	ge256_p3 cur;
	ge256_scalarmult_u32(cur, anchor, k);

	fe256 d2 = ed25519_const_d2();

	uint32_t done = 0;
	while (done < count)
	{
		uint32_t batch = count - done;
		if (batch > 64) batch = 64;

		for (uint32_t j = 0; j < batch; ++j)
		{
			pts[j] = cur;
			if (j == 0)
			{
				fe256_copy(pref[0], cur.Z);
			}
			else
			{
				fe256_mul(pref[j], pref[j - 1], cur.Z);
			}
			if (done + j + 1 < count)
			{
				ge256_add_p3(cur, cur, cached_anchor);
			}
		}

		fe256 inv;
		fe256_invert(inv, pref[batch - 1]);

		for (int j = static_cast<int>(batch) - 1; j >= 0; --j)
		{
			fe256 zinv;
			if (j > 0)
			{
				fe256_mul(zinv, inv, pref[j - 1]);
				fe256_mul(inv, inv, pts[j].Z);
			}
			else
			{
				fe256_copy(zinv, inv);
			}

			fe256 x, y, yp, ym, t, xy2d;
			fe256_mul(x, pts[j].X, zinv);
			fe256_mul(y, pts[j].Y, zinv);
			fe256_add(yp, y, x);
			fe256_sub(ym, y, x);
			fe256_mul(t, pts[j].T, zinv);
			fe256_mul(xy2d, t, d2);
			fe256_canonicalize(row[k + done + j].yplusx, yp);
			fe256_canonicalize(row[k + done + j].yminusx, ym);
			fe256_canonicalize(row[k + done + j].xy2d, xy2d);
		}

		done += batch;
	}
#endif
}

// Build top_table[k] = (2^254 + k * 2^(3 + bottom_windows * W)) * B as affine (X, Y, T).
static __global__ void build_signed_top_table_kernel(
	ge256_top_point *top_table,
	const ge256_p3 *window_anchors,
	const ge256_p3 *top_offset,
	int top_window_idx,
	uint32_t top_entries,
	uint32_t chunk_len)
{
#ifdef __CUDA_ARCH__
	uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
	uint32_t start_k = tid * chunk_len;
	if (start_k >= top_entries) return;
	uint32_t end_k = start_k + chunk_len;
	if (end_k > top_entries) end_k = top_entries;
	uint32_t count = end_k - start_k;

	ge256_p3 anchor = window_anchors[top_window_idx];
	ge256_cached cached_anchor;
	ge256_p3_to_cached(cached_anchor, anchor);

	ge256_p3 cur;
	ge256_scalarmult_u32(cur, anchor, start_k);
	ge256_cached cached_offset;
	ge256_p3_to_cached(cached_offset, *top_offset);
	ge256_add_p3(cur, cur, cached_offset);

	ge256_p3 pts[64];
	fe256 pref[64];

	uint32_t done = 0;
	while (done < count)
	{
		uint32_t batch = count - done;
		if (batch > 64) batch = 64;

		for (uint32_t j = 0; j < batch; ++j)
		{
			pts[j] = cur;
			if (j == 0)
			{
				fe256_copy(pref[0], cur.Z);
			}
			else
			{
				fe256_mul(pref[j], pref[j - 1], cur.Z);
			}
			if (done + j + 1 < count)
			{
				ge256_add_p3(cur, cur, cached_anchor);
			}
		}

		fe256 inv;
		fe256_invert(inv, pref[batch - 1]);

		for (int j = static_cast<int>(batch) - 1; j >= 0; --j)
		{
			fe256 zinv;
			if (j > 0)
			{
				fe256_mul(zinv, inv, pref[j - 1]);
				fe256_mul(inv, inv, pts[j].Z);
			}
			else
			{
				fe256_copy(zinv, inv);
			}

			fe256 x, y, t;
			fe256_mul(x, pts[j].X, zinv);
			fe256_mul(y, pts[j].Y, zinv);
			fe256_mul(t, pts[j].T, zinv);
			fe256_canonicalize(top_table[start_k + done + j].X, x);
			fe256_canonicalize(top_table[start_k + done + j].Y, y);
			fe256_canonicalize(top_table[start_k + done + j].T, t);
		}

		done += batch;
	}
#endif
}
#endif // VANITY_KERNEL_TU

#endif // SEARCH_ED25519_GE256_CUH
