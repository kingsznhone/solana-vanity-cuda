#ifndef SEARCH_ED25519_FE256_CUH
#define SEARCH_ED25519_FE256_CUH

#include <stdint.h>
#include <cuda_runtime.h>

#if defined(__GNUC__) || defined(__clang__)
#define VANITY_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define VANITY_UNLIKELY(x) (x)
#endif

// 8x32-bit unsigned radix-2^32 field element modulo p = 2^255 - 19.
// Elements are kept in redundant form [0, 2^256 - 1] (since 2^256 = 2p + 38 = 38 mod p).
struct alignas(16) fe256
{
	uint32_t v[8];
};

static __device__ __host__ __forceinline__ void fe256_zero(fe256 &r)
{
	r.v[0] = 0; r.v[1] = 0; r.v[2] = 0; r.v[3] = 0;
	r.v[4] = 0; r.v[5] = 0; r.v[6] = 0; r.v[7] = 0;
}

static __device__ __host__ __forceinline__ void fe256_one(fe256 &r)
{
	r.v[0] = 1; r.v[1] = 0; r.v[2] = 0; r.v[3] = 0;
	r.v[4] = 0; r.v[5] = 0; r.v[6] = 0; r.v[7] = 0;
}

static __device__ __host__ __forceinline__ void fe256_copy(fe256 &r, const fe256 &a)
{
	r.v[0] = a.v[0]; r.v[1] = a.v[1]; r.v[2] = a.v[2]; r.v[3] = a.v[3];
	r.v[4] = a.v[4]; r.v[5] = a.v[5]; r.v[6] = a.v[6]; r.v[7] = a.v[7];
}

static __device__ __forceinline__ void fe256_load_ldg(fe256 &r, const fe256 *ptr)
{
	const uint4 *p4 = reinterpret_cast<const uint4 *>(ptr);
	uint4 lo = __ldg(p4);
	uint4 hi = __ldg(p4 + 1);
	r.v[0] = lo.x; r.v[1] = lo.y; r.v[2] = lo.z; r.v[3] = lo.w;
	r.v[4] = hi.x; r.v[5] = hi.y; r.v[6] = hi.z; r.v[7] = hi.w;
}

static __device__ __forceinline__ void fe256_store_u4(fe256 *ptr, const fe256 &a)
{
	uint4 *p4 = reinterpret_cast<uint4 *>(ptr);
	p4[0] = make_uint4(a.v[0], a.v[1], a.v[2], a.v[3]);
	p4[1] = make_uint4(a.v[4], a.v[5], a.v[6], a.v[7]);
}

static __device__ __forceinline__ void fe256_load_u4(fe256 &r, const fe256 *ptr)
{
	const uint4 *p4 = reinterpret_cast<const uint4 *>(ptr);
	uint4 lo = p4[0];
	uint4 hi = p4[1];
	r.v[0] = lo.x; r.v[1] = lo.y; r.v[2] = lo.z; r.v[3] = lo.w;
	r.v[4] = hi.x; r.v[5] = hi.y; r.v[6] = hi.z; r.v[7] = hi.w;
}

#ifdef __CUDA_ARCH__

// r = (a + b) mod (2^255 - 19), result in [0, 2^256 - 1]
static __device__ __forceinline__ void fe256_add(fe256 &r, const fe256 &a, const fe256 &b)
{
	uint32_t r0, r1, r2, r3, r4, r5, r6, r7, c;
	asm(
		"add.cc.u32  %0, %9,  %17;\n\t"
		"addc.cc.u32 %1, %10, %18;\n\t"
		"addc.cc.u32 %2, %11, %19;\n\t"
		"addc.cc.u32 %3, %12, %20;\n\t"
		"addc.cc.u32 %4, %13, %21;\n\t"
		"addc.cc.u32 %5, %14, %22;\n\t"
		"addc.cc.u32 %6, %15, %23;\n\t"
		"addc.cc.u32 %7, %16, %24;\n\t"
		"addc.u32    %8, 0,   0;\n\t"
		: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
		  "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7), "=r"(c)
		: "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]),
		  "r"(a.v[4]), "r"(a.v[5]), "r"(a.v[6]), "r"(a.v[7]),
		  "r"(b.v[0]), "r"(b.v[1]), "r"(b.v[2]), "r"(b.v[3]),
		  "r"(b.v[4]), "r"(b.v[5]), "r"(b.v[6]), "r"(b.v[7]));

	uint32_t fold = c * 38u;
	uint32_t c2;
	asm(
		"add.cc.u32  %0, %0, %9;\n\t"
		"addc.cc.u32 %1, %1, 0;\n\t"
		"addc.cc.u32 %2, %2, 0;\n\t"
		"addc.cc.u32 %3, %3, 0;\n\t"
		"addc.cc.u32 %4, %4, 0;\n\t"
		"addc.cc.u32 %5, %5, 0;\n\t"
		"addc.cc.u32 %6, %6, 0;\n\t"
		"addc.cc.u32 %7, %7, 0;\n\t"
		"addc.u32    %8, 0,  0;\n\t"
		: "+r"(r0), "+r"(r1), "+r"(r2), "+r"(r3),
		  "+r"(r4), "+r"(r5), "+r"(r6), "+r"(r7), "=r"(c2)
		: "r"(fold));

	// If c2 == 1, then r wrapped past 2^256 so r0 < 38; adding 38 cannot carry.
	r0 += c2 * 38u;

	r.v[0] = r0; r.v[1] = r1; r.v[2] = r2; r.v[3] = r3;
	r.v[4] = r4; r.v[5] = r5; r.v[6] = r6; r.v[7] = r7;
}

// r = (a - b) mod (2^255 - 19), result in [0, 2^256 - 1]
static __device__ __forceinline__ void fe256_sub(fe256 &r, const fe256 &a, const fe256 &b)
{
	uint32_t r0, r1, r2, r3, r4, r5, r6, r7, borrow;
	asm(
		"sub.cc.u32  %0, %9,  %17;\n\t"
		"subc.cc.u32 %1, %10, %18;\n\t"
		"subc.cc.u32 %2, %11, %19;\n\t"
		"subc.cc.u32 %3, %12, %20;\n\t"
		"subc.cc.u32 %4, %13, %21;\n\t"
		"subc.cc.u32 %5, %14, %22;\n\t"
		"subc.cc.u32 %6, %15, %23;\n\t"
		"subc.cc.u32 %7, %16, %24;\n\t"
		"subc.u32    %8, 0,   0;\n\t"
		: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
		  "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7), "=r"(borrow)
		: "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]),
		  "r"(a.v[4]), "r"(a.v[5]), "r"(a.v[6]), "r"(a.v[7]),
		  "r"(b.v[0]), "r"(b.v[1]), "r"(b.v[2]), "r"(b.v[3]),
		  "r"(b.v[4]), "r"(b.v[5]), "r"(b.v[6]), "r"(b.v[7]));

	// If borrow == 0xFFFFFFFF, we added 2^256 = 38 mod p, so subtract 38.
	uint32_t fold = borrow & 38u;
	uint32_t borrow2;
	asm(
		"sub.cc.u32  %0, %0, %9;\n\t"
		"subc.cc.u32 %1, %1, 0;\n\t"
		"subc.cc.u32 %2, %2, 0;\n\t"
		"subc.cc.u32 %3, %3, 0;\n\t"
		"subc.cc.u32 %4, %4, 0;\n\t"
		"subc.cc.u32 %5, %5, 0;\n\t"
		"subc.cc.u32 %6, %6, 0;\n\t"
		"subc.cc.u32 %7, %7, 0;\n\t"
		"subc.u32    %8, 0,  0;\n\t"
		: "+r"(r0), "+r"(r1), "+r"(r2), "+r"(r3),
		  "+r"(r4), "+r"(r5), "+r"(r6), "+r"(r7), "=r"(borrow2)
		: "r"(fold));

	// If borrow2 == 0xFFFFFFFF, r wrapped below 0 so r0 >= 2^32 - 38; subtracting 38 cannot borrow.
	r0 -= borrow2 & 38u;

	r.v[0] = r0; r.v[1] = r1; r.v[2] = r2; r.v[3] = r3;
	r.v[4] = r4; r.v[5] = r5; r.v[6] = r6; r.v[7] = r7;
}

static __device__ __forceinline__ void fe256_neg(fe256 &r, const fe256 &a)
{
	fe256 z;
	fe256_zero(z);
	fe256_sub(r, z, a);
}

// Helper macro for one row of 8x8 multiplication: t[off..off+8] += ai * b[0..7]
#define FE256_MUL_ROW(t0, t1, t2, t3, t4, t5, t6, t7, t8, ai, b0, b1, b2, b3, b4, b5, b6, b7) \
	do {                                                                                      \
		uint32_t _c;                                                                          \
		asm(                                                                                  \
			"mad.lo.cc.u32  %0, %9,  %10, %0;\n\t"                                            \
			"madc.lo.cc.u32 %1, %9,  %11, %1;\n\t"                                            \
			"madc.lo.cc.u32 %2, %9,  %12, %2;\n\t"                                            \
			"madc.lo.cc.u32 %3, %9,  %13, %3;\n\t"                                            \
			"madc.lo.cc.u32 %4, %9,  %14, %4;\n\t"                                            \
			"madc.lo.cc.u32 %5, %9,  %15, %5;\n\t"                                            \
			"madc.lo.cc.u32 %6, %9,  %16, %6;\n\t"                                            \
			"madc.lo.cc.u32 %7, %9,  %17, %7;\n\t"                                            \
			"addc.u32       %8, 0,   0;\n\t"                                                  \
			: "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3),                                         \
			  "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7), "=r"(_c)                                \
			: "r"(ai), "r"(b0), "r"(b1), "r"(b2), "r"(b3),                                    \
			  "r"(b4), "r"(b5), "r"(b6), "r"(b7));                                            \
		asm(                                                                                  \
			"mad.hi.cc.u32  %0, %8,  %9,  %0;\n\t"                                            \
			"madc.hi.cc.u32 %1, %8,  %10, %1;\n\t"                                            \
			"madc.hi.cc.u32 %2, %8,  %11, %2;\n\t"                                            \
			"madc.hi.cc.u32 %3, %8,  %12, %3;\n\t"                                            \
			"madc.hi.cc.u32 %4, %8,  %13, %4;\n\t"                                            \
			"madc.hi.cc.u32 %5, %8,  %14, %5;\n\t"                                            \
			"madc.hi.cc.u32 %6, %8,  %15, %6;\n\t"                                            \
			"madc.hi.u32    %7, %8,  %16, %17;\n\t"                                           \
			: "+r"(t1), "+r"(t2), "+r"(t3), "+r"(t4),                                         \
			  "+r"(t5), "+r"(t6), "+r"(t7), "=r"(t8)                                          \
			: "r"(ai), "r"(b0), "r"(b1), "r"(b2), "r"(b3),                                    \
			  "r"(b4), "r"(b5), "r"(b6), "r"(b7), "r"(_c));                                   \
	} while (0)

// Reduce 512-bit t[0..15] modulo p = 2^255 - 19 using 2^256 = 38 mod p
#define FE256_REDUCE_512(r, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15) \
	do {                                                                                          \
		uint32_t _hi_c;                                                                           \
		asm(                                                                                      \
			"mad.lo.cc.u32  %0, %9,  38, %0;\n\t"                                                 \
			"madc.lo.cc.u32 %1, %10, 38, %1;\n\t"                                                 \
			"madc.lo.cc.u32 %2, %11, 38, %2;\n\t"                                                 \
			"madc.lo.cc.u32 %3, %12, 38, %3;\n\t"                                                 \
			"madc.lo.cc.u32 %4, %13, 38, %4;\n\t"                                                 \
			"madc.lo.cc.u32 %5, %14, 38, %5;\n\t"                                                 \
			"madc.lo.cc.u32 %6, %15, 38, %6;\n\t"                                                 \
			"madc.lo.cc.u32 %7, %16, 38, %7;\n\t"                                                 \
			"addc.u32       %8, 0,   0;\n\t"                                                      \
			: "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3),                                             \
			  "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7), "=r"(_hi_c)                                 \
			: "r"(t8), "r"(t9), "r"(t10), "r"(t11),                                               \
			  "r"(t12), "r"(t13), "r"(t14), "r"(t15));                                            \
		asm(                                                                                      \
			"mad.hi.cc.u32  %0, %8,  38, %0;\n\t"                                                 \
			"madc.hi.cc.u32 %1, %9,  38, %1;\n\t"                                                 \
			"madc.hi.cc.u32 %2, %10, 38, %2;\n\t"                                                 \
			"madc.hi.cc.u32 %3, %11, 38, %3;\n\t"                                                 \
			"madc.hi.cc.u32 %4, %12, 38, %4;\n\t"                                                 \
			"madc.hi.cc.u32 %5, %13, 38, %5;\n\t"                                                 \
			"madc.hi.cc.u32 %6, %14, 38, %6;\n\t"                                                 \
			"madc.hi.u32    %7, %15, 38, %7;\n\t"                                                 \
			: "+r"(t1), "+r"(t2), "+r"(t3), "+r"(t4),                                             \
			  "+r"(t5), "+r"(t6), "+r"(t7), "+r"(_hi_c)                                           \
			: "r"(t8), "r"(t9), "r"(t10), "r"(t11),                                               \
			  "r"(t12), "r"(t13), "r"(t14), "r"(t15));                                            \
		uint32_t _fold = _hi_c * 38u;                                                             \
		uint32_t _c2;                                                                             \
		asm(                                                                                      \
			"add.cc.u32  %0, %0, %9;\n\t"                                                         \
			"addc.cc.u32 %1, %1, 0;\n\t"                                                          \
			"addc.cc.u32 %2, %2, 0;\n\t"                                                          \
			"addc.cc.u32 %3, %3, 0;\n\t"                                                          \
			"addc.cc.u32 %4, %4, 0;\n\t"                                                          \
			"addc.cc.u32 %5, %5, 0;\n\t"                                                          \
			"addc.cc.u32 %6, %6, 0;\n\t"                                                          \
			"addc.cc.u32 %7, %7, 0;\n\t"                                                          \
			"addc.u32    %8, 0,  0;\n\t"                                                          \
			: "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3),                                             \
			  "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7), "=r"(_c2)                                   \
			: "r"(_fold));                                                                        \
		t0 += _c2 * 38u;                                                                          \
		(r).v[0] = t0; (r).v[1] = t1; (r).v[2] = t2; (r).v[3] = t3;                               \
		(r).v[4] = t4; (r).v[5] = t5; (r).v[6] = t6; (r).v[7] = t7;                               \
	} while (0)

// r = (a * b) mod (2^255 - 19), result in [0, 2^256 - 1]
static __device__ __forceinline__ void fe256_mul(fe256 &r, const fe256 &a, const fe256 &b)
{
	uint32_t a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3];
	uint32_t a4 = a.v[4], a5 = a.v[5], a6 = a.v[6], a7 = a.v[7];
	uint32_t b0 = b.v[0], b1 = b.v[1], b2 = b.v[2], b3 = b.v[3];
	uint32_t b4 = b.v[4], b5 = b.v[5], b6 = b.v[6], b7 = b.v[7];

	uint32_t t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15;

	// Row 0: a0 * b[0..7] -> t[0..8]
	asm(
		"mul.lo.u32     %0, %9,  %10;\n\t"
		"mul.lo.u32     %1, %9,  %11;\n\t"
		"mul.lo.u32     %2, %9,  %12;\n\t"
		"mul.lo.u32     %3, %9,  %13;\n\t"
		"mul.lo.u32     %4, %9,  %14;\n\t"
		"mul.lo.u32     %5, %9,  %15;\n\t"
		"mul.lo.u32     %6, %9,  %16;\n\t"
		"mul.lo.u32     %7, %9,  %17;\n\t"
		"mad.hi.cc.u32  %1, %9,  %10, %1;\n\t"
		"madc.hi.cc.u32 %2, %9,  %11, %2;\n\t"
		"madc.hi.cc.u32 %3, %9,  %12, %3;\n\t"
		"madc.hi.cc.u32 %4, %9,  %13, %4;\n\t"
		"madc.hi.cc.u32 %5, %9,  %14, %5;\n\t"
		"madc.hi.cc.u32 %6, %9,  %15, %6;\n\t"
		"madc.hi.cc.u32 %7, %9,  %16, %7;\n\t"
		"madc.hi.u32    %8, %9,  %17, 0;\n\t"
		: "=&r"(t0), "=&r"(t1), "=&r"(t2), "=&r"(t3),
		  "=&r"(t4), "=&r"(t5), "=&r"(t6), "=&r"(t7), "=&r"(t8)
		: "r"(a0), "r"(b0), "r"(b1), "r"(b2), "r"(b3),
		  "r"(b4), "r"(b5), "r"(b6), "r"(b7));

	FE256_MUL_ROW(t1, t2, t3, t4, t5, t6, t7, t8, t9, a1, b0, b1, b2, b3, b4, b5, b6, b7);
	FE256_MUL_ROW(t2, t3, t4, t5, t6, t7, t8, t9, t10, a2, b0, b1, b2, b3, b4, b5, b6, b7);
	FE256_MUL_ROW(t3, t4, t5, t6, t7, t8, t9, t10, t11, a3, b0, b1, b2, b3, b4, b5, b6, b7);
	FE256_MUL_ROW(t4, t5, t6, t7, t8, t9, t10, t11, t12, a4, b0, b1, b2, b3, b4, b5, b6, b7);
	FE256_MUL_ROW(t5, t6, t7, t8, t9, t10, t11, t12, t13, a5, b0, b1, b2, b3, b4, b5, b6, b7);
	FE256_MUL_ROW(t6, t7, t8, t9, t10, t11, t12, t13, t14, a6, b0, b1, b2, b3, b4, b5, b6, b7);
	FE256_MUL_ROW(t7, t8, t9, t10, t11, t12, t13, t14, t15, a7, b0, b1, b2, b3, b4, b5, b6, b7);

	FE256_REDUCE_512(r, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15);
}

// r = (a * a) mod (2^255 - 19), symmetric 36-mul squaring, result in [0, 2^256 - 1]
static __device__ __forceinline__ void fe256_sq(fe256 &r, const fe256 &a)
{
	uint32_t a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3];
	uint32_t a4 = a.v[4], a5 = a.v[5], a6 = a.v[6], a7 = a.v[7];

	uint32_t t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15;
	uint32_t c;

	// Off-diagonal products sum_{i < j} a[i]*a[j] into t[1..14]
	// i = 0: a0 * a[1..7] -> t[1..8]
	asm(
		"mul.lo.u32     %0, %8,  %9;\n\t"
		"mul.lo.u32     %1, %8,  %10;\n\t"
		"mul.lo.u32     %2, %8,  %11;\n\t"
		"mul.lo.u32     %3, %8,  %12;\n\t"
		"mul.lo.u32     %4, %8,  %13;\n\t"
		"mul.lo.u32     %5, %8,  %14;\n\t"
		"mul.lo.u32     %6, %8,  %15;\n\t"
		"mad.hi.cc.u32  %1, %8,  %9,  %1;\n\t"
		"madc.hi.cc.u32 %2, %8,  %10, %2;\n\t"
		"madc.hi.cc.u32 %3, %8,  %11, %3;\n\t"
		"madc.hi.cc.u32 %4, %8,  %12, %4;\n\t"
		"madc.hi.cc.u32 %5, %8,  %13, %5;\n\t"
		"madc.hi.cc.u32 %6, %8,  %14, %6;\n\t"
		"madc.hi.u32    %7, %8,  %15, 0;\n\t"
		: "=&r"(t1), "=&r"(t2), "=&r"(t3), "=&r"(t4),
		  "=&r"(t5), "=&r"(t6), "=&r"(t7), "=&r"(t8)
		: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7));

	// i = 1: a1 * a[2..7] -> t[3..9]
	asm(
		"mad.lo.cc.u32  %0, %7,  %8,  %0;\n\t"
		"madc.lo.cc.u32 %1, %7,  %9,  %1;\n\t"
		"madc.lo.cc.u32 %2, %7,  %10, %2;\n\t"
		"madc.lo.cc.u32 %3, %7,  %11, %3;\n\t"
		"madc.lo.cc.u32 %4, %7,  %12, %4;\n\t"
		"madc.lo.cc.u32 %5, %7,  %13, %5;\n\t"
		"addc.u32       %6, 0,   0;\n\t"
		: "+r"(t3), "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7), "+r"(t8), "=r"(c)
		: "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7));
	asm(
		"mad.hi.cc.u32  %0, %6,  %7,  %0;\n\t"
		"madc.hi.cc.u32 %1, %6,  %8,  %1;\n\t"
		"madc.hi.cc.u32 %2, %6,  %9,  %2;\n\t"
		"madc.hi.cc.u32 %3, %6,  %10, %3;\n\t"
		"madc.hi.cc.u32 %4, %6,  %11, %4;\n\t"
		"madc.hi.u32    %5, %6,  %12, %13;\n\t"
		: "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7), "+r"(t8), "=r"(t9)
		: "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7), "r"(c));

	// i = 2: a2 * a[3..7] -> t[5..10]
	asm(
		"mad.lo.cc.u32  %0, %6,  %7,  %0;\n\t"
		"madc.lo.cc.u32 %1, %6,  %8,  %1;\n\t"
		"madc.lo.cc.u32 %2, %6,  %9,  %2;\n\t"
		"madc.lo.cc.u32 %3, %6,  %10, %3;\n\t"
		"madc.lo.cc.u32 %4, %6,  %11, %4;\n\t"
		"addc.u32       %5, 0,   0;\n\t"
		: "+r"(t5), "+r"(t6), "+r"(t7), "+r"(t8), "+r"(t9), "=r"(c)
		: "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7));
	asm(
		"mad.hi.cc.u32  %0, %5,  %6,  %0;\n\t"
		"madc.hi.cc.u32 %1, %5,  %7,  %1;\n\t"
		"madc.hi.cc.u32 %2, %5,  %8,  %2;\n\t"
		"madc.hi.cc.u32 %3, %5,  %9,  %3;\n\t"
		"madc.hi.u32    %4, %5,  %10, %11;\n\t"
		: "+r"(t6), "+r"(t7), "+r"(t8), "+r"(t9), "=r"(t10)
		: "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7), "r"(c));

	// i = 3: a3 * a[4..7] -> t[7..11]
	asm(
		"mad.lo.cc.u32  %0, %5,  %6,  %0;\n\t"
		"madc.lo.cc.u32 %1, %5,  %7,  %1;\n\t"
		"madc.lo.cc.u32 %2, %5,  %8,  %2;\n\t"
		"madc.lo.cc.u32 %3, %5,  %9,  %3;\n\t"
		"addc.u32       %4, 0,   0;\n\t"
		: "+r"(t7), "+r"(t8), "+r"(t9), "+r"(t10), "=r"(c)
		: "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7));
	asm(
		"mad.hi.cc.u32  %0, %4,  %5,  %0;\n\t"
		"madc.hi.cc.u32 %1, %4,  %6,  %1;\n\t"
		"madc.hi.cc.u32 %2, %4,  %7,  %2;\n\t"
		"madc.hi.u32    %3, %4,  %8,  %9;\n\t"
		: "+r"(t8), "+r"(t9), "+r"(t10), "=r"(t11)
		: "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7), "r"(c));

	// i = 4: a4 * a[5..7] -> t[9..12]
	asm(
		"mad.lo.cc.u32  %0, %4,  %5,  %0;\n\t"
		"madc.lo.cc.u32 %1, %4,  %6,  %1;\n\t"
		"madc.lo.cc.u32 %2, %4,  %7,  %2;\n\t"
		"addc.u32       %3, 0,   0;\n\t"
		: "+r"(t9), "+r"(t10), "+r"(t11), "=r"(c)
		: "r"(a4), "r"(a5), "r"(a6), "r"(a7));
	asm(
		"mad.hi.cc.u32  %0, %3,  %4,  %0;\n\t"
		"madc.hi.cc.u32 %1, %3,  %5,  %1;\n\t"
		"madc.hi.u32    %2, %3,  %6,  %7;\n\t"
		: "+r"(t10), "+r"(t11), "=r"(t12)
		: "r"(a4), "r"(a5), "r"(a6), "r"(a7), "r"(c));

	// i = 5: a5 * a[6..7] -> t[11..13]
	asm(
		"mad.lo.cc.u32  %0, %3,  %4,  %0;\n\t"
		"madc.lo.cc.u32 %1, %3,  %5,  %1;\n\t"
		"addc.u32       %2, 0,   0;\n\t"
		: "+r"(t11), "+r"(t12), "=r"(c)
		: "r"(a5), "r"(a6), "r"(a7));
	asm(
		"mad.hi.cc.u32  %0, %2,  %3,  %0;\n\t"
		"madc.hi.u32    %1, %2,  %4,  %5;\n\t"
		: "+r"(t12), "=r"(t13)
		: "r"(a5), "r"(a6), "r"(a7), "r"(c));

	// i = 6: a6 * a7 -> t[13..14]
	asm(
		"mad.lo.cc.u32  %0, %2,  %3,  %0;\n\t"
		"madc.hi.u32    %1, %2,  %3,  0;\n\t"
		: "+r"(t13), "=r"(t14)
		: "r"(a6), "r"(a7));

	// Double t[1..14] -> t[1..15]
	t15 = t14 >> 31;
	t14 = __funnelshift_l(t13, t14, 1);
	t13 = __funnelshift_l(t12, t13, 1);
	t12 = __funnelshift_l(t11, t12, 1);
	t11 = __funnelshift_l(t10, t11, 1);
	t10 = __funnelshift_l(t9, t10, 1);
	t9  = __funnelshift_l(t8, t9, 1);
	t8  = __funnelshift_l(t7, t8, 1);
	t7  = __funnelshift_l(t6, t7, 1);
	t6  = __funnelshift_l(t5, t6, 1);
	t5  = __funnelshift_l(t4, t5, 1);
	t4  = __funnelshift_l(t3, t4, 1);
	t3  = __funnelshift_l(t2, t3, 1);
	t2  = __funnelshift_l(t1, t2, 1);
	t1  = t1 << 1;

	// Add diagonal squares a[i]^2 into t[0..15]
	asm(
		"mul.lo.u32     %0,  %16, %16;\n\t"
		"mad.hi.cc.u32  %1,  %16, %16, %1;\n\t"
		"madc.lo.cc.u32 %2,  %17, %17, %2;\n\t"
		"madc.hi.cc.u32 %3,  %17, %17, %3;\n\t"
		"madc.lo.cc.u32 %4,  %18, %18, %4;\n\t"
		"madc.hi.cc.u32 %5,  %18, %18, %5;\n\t"
		"madc.lo.cc.u32 %6,  %19, %19, %6;\n\t"
		"madc.hi.cc.u32 %7,  %19, %19, %7;\n\t"
		"madc.lo.cc.u32 %8,  %20, %20, %8;\n\t"
		"madc.hi.cc.u32 %9,  %20, %20, %9;\n\t"
		"madc.lo.cc.u32 %10, %21, %21, %10;\n\t"
		"madc.hi.cc.u32 %11, %21, %21, %11;\n\t"
		"madc.lo.cc.u32 %12, %22, %22, %12;\n\t"
		"madc.hi.cc.u32 %13, %22, %22, %13;\n\t"
		"madc.lo.cc.u32 %14, %23, %23, %14;\n\t"
		"madc.hi.u32    %15, %23, %23, %15;\n\t"
		: "=r"(t0), "+r"(t1), "+r"(t2), "+r"(t3),
		  "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7),
		  "+r"(t8), "+r"(t9), "+r"(t10), "+r"(t11),
		  "+r"(t12), "+r"(t13), "+r"(t14), "+r"(t15)
		: "r"(a0), "r"(a1), "r"(a2), "r"(a3),
		  "r"(a4), "r"(a5), "r"(a6), "r"(a7));

	FE256_REDUCE_512(r, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15);
}

#undef FE256_MUL_ROW
#undef FE256_REDUCE_512

// Exact branchless canonicalization into [0, 2^255 - 20]
static __device__ __forceinline__ void fe256_canonicalize(fe256 &r, const fe256 &a)
{
	uint32_t top = a.v[7] >> 31;
	uint32_t y0 = a.v[0], y1 = a.v[1], y2 = a.v[2], y3 = a.v[3];
	uint32_t y4 = a.v[4], y5 = a.v[5], y6 = a.v[6], y7 = a.v[7] & 0x7FFFFFFFu;
	uint32_t fold = top * 19u;
	asm(
		"add.cc.u32  %0, %0, %8;\n\t"
		"addc.cc.u32 %1, %1, 0;\n\t"
		"addc.cc.u32 %2, %2, 0;\n\t"
		"addc.cc.u32 %3, %3, 0;\n\t"
		"addc.cc.u32 %4, %4, 0;\n\t"
		"addc.cc.u32 %5, %5, 0;\n\t"
		"addc.cc.u32 %6, %6, 0;\n\t"
		"addc.u32    %7, %7, 0;\n\t"
		: "+r"(y0), "+r"(y1), "+r"(y2), "+r"(y3),
		  "+r"(y4), "+r"(y5), "+r"(y6), "+r"(y7)
		: "r"(fold));

	// Now y in [0, 2^255 + 18]. Add 19: s = y + 19 has bit 255 set iff y >= 2^255 - 19.
	uint32_t s0, s1, s2, s3, s4, s5, s6, s7;
	asm(
		"add.cc.u32  %0, %8,  19;\n\t"
		"addc.cc.u32 %1, %9,  0;\n\t"
		"addc.cc.u32 %2, %10, 0;\n\t"
		"addc.cc.u32 %3, %11, 0;\n\t"
		"addc.cc.u32 %4, %12, 0;\n\t"
		"addc.cc.u32 %5, %13, 0;\n\t"
		"addc.cc.u32 %6, %14, 0;\n\t"
		"addc.u32    %7, %15, 0;\n\t"
		: "=r"(s0), "=r"(s1), "=r"(s2), "=r"(s3),
		  "=r"(s4), "=r"(s5), "=r"(s6), "=r"(s7)
		: "r"(y0), "r"(y1), "r"(y2), "r"(y3),
		  "r"(y4), "r"(y5), "r"(y6), "r"(y7));

	uint32_t ge_p = s7 >> 31;
	uint32_t mask = 0u - ge_p; // 0xFFFFFFFF if y >= p, else 0
	s7 &= 0x7FFFFFFFu;
	r.v[0] = (s0 & mask) | (y0 & ~mask);
	r.v[1] = (s1 & mask) | (y1 & ~mask);
	r.v[2] = (s2 & mask) | (y2 & ~mask);
	r.v[3] = (s3 & mask) | (y3 & ~mask);
	r.v[4] = (s4 & mask) | (y4 & ~mask);
	r.v[5] = (s5 & mask) | (y5 & ~mask);
	r.v[6] = (s6 & mask) | (y6 & ~mask);
	r.v[7] = (s7 & mask) | (y7 & ~mask);
}

// Ultra-fast extraction of the top 64 big-endian bits of encoded Ed25519 y-coordinate
// (i.e. public_key[0..7] as big-endian uint64_t), with exact canonical reduction.
static __device__ __forceinline__ uint64_t fe256_head64_be(const fe256 &a)
{
	uint32_t top = a.v[7] >> 31;
	uint32_t y0 = a.v[0], y1 = a.v[1], y2 = a.v[2], y3 = a.v[3];
	uint32_t y4 = a.v[4], y5 = a.v[5], y6 = a.v[6], y7 = a.v[7] & 0x7FFFFFFFu;
	uint32_t fold = top * 19u;
	asm(
		"add.cc.u32  %0, %0, %8;\n\t"
		"addc.cc.u32 %1, %1, 0;\n\t"
		"addc.cc.u32 %2, %2, 0;\n\t"
		"addc.cc.u32 %3, %3, 0;\n\t"
		"addc.cc.u32 %4, %4, 0;\n\t"
		"addc.cc.u32 %5, %5, 0;\n\t"
		"addc.cc.u32 %6, %6, 0;\n\t"
		"addc.u32    %7, %7, 0;\n\t"
		: "+r"(y0), "+r"(y1), "+r"(y2), "+r"(y3),
		  "+r"(y4), "+r"(y5), "+r"(y6), "+r"(y7)
		: "r"(fold));

	// Fast check: y >= 2^255 - 19 happens only when y7 >= 0x7FFFFFFF (prob ~ 2^-31).
	if (VANITY_UNLIKELY(y7 >= 0x7FFFFFFFu))
	{
		uint32_t s0, s1, s7;
		asm(
			"add.cc.u32  %0, %4,  19;\n\t"
			"addc.cc.u32 %1, %5,  0;\n\t"
			"addc.cc.u32 %2, %2,  0;\n\t"
			"addc.cc.u32 %2, %6,  0;\n\t"
			"addc.cc.u32 %2, %7,  0;\n\t"
			"addc.cc.u32 %2, %8,  0;\n\t"
			"addc.cc.u32 %2, %9,  0;\n\t"
			"addc.u32    %3, %10, 0;\n\t"
			: "=r"(s0), "=r"(s1), "+r"(y2), "=r"(s7)
			: "r"(y0), "r"(y1), "r"(y3),
			  "r"(y4), "r"(y5), "r"(y6), "r"(y7));
		if (s7 >> 31)
		{
			y0 = s0;
			y1 = s1;
		}
	}

	uint32_t hi = __byte_perm(y0, 0, 0x0123);
	uint32_t lo = __byte_perm(y1, 0, 0x0123);
	return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

static __device__ __forceinline__ void fe256_tobytes(unsigned char out[32], const fe256 &a)
{
	fe256 c;
	fe256_canonicalize(c, a);
	for (int i = 0; i < 8; ++i)
	{
		uint32_t w = c.v[i];
		out[4 * i + 0] = static_cast<unsigned char>(w);
		out[4 * i + 1] = static_cast<unsigned char>(w >> 8);
		out[4 * i + 2] = static_cast<unsigned char>(w >> 16);
		out[4 * i + 3] = static_cast<unsigned char>(w >> 24);
	}
}

static __device__ __forceinline__ unsigned int fe256_isnegative(const fe256 &a)
{
	fe256 c;
	fe256_canonicalize(c, a);
	return c.v[0] & 1u;
}

// Compute out = z^(p - 2) = z^(2^255 - 21) mod p (255 squarings + 11 muls).
static __device__ __noinline__ void fe256_invert(fe256 &out, const fe256 &z)
{
	fe256 t0, t1, t2, t3;
	fe256_sq(t0, z);         // z^2
	fe256_sq(t1, t0);        // z^4
	fe256_sq(t1, t1);        // z^8
	fe256_mul(t1, z, t1);    // z^9
	fe256_mul(t0, t0, t1);   // z^11
	fe256_sq(t2, t0);        // z^22
	fe256_mul(t1, t1, t2);   // z^31 = z^(2^5 - 1)

	fe256_sq(t2, t1);
	for (int i = 1; i < 5; ++i) fe256_sq(t2, t2);
	fe256_mul(t1, t2, t1);   // z^(2^10 - 1)

	fe256_sq(t2, t1);
	for (int i = 1; i < 10; ++i) fe256_sq(t2, t2);
	fe256_mul(t2, t2, t1);   // z^(2^20 - 1)

	fe256_sq(t3, t2);
	for (int i = 1; i < 20; ++i) fe256_sq(t3, t3);
	fe256_mul(t2, t3, t2);   // z^(2^40 - 1)

	fe256_sq(t2, t2);
	for (int i = 1; i < 10; ++i) fe256_sq(t2, t2);
	fe256_mul(t1, t2, t1);   // z^(2^50 - 1)

	fe256_sq(t2, t1);
	for (int i = 1; i < 50; ++i) fe256_sq(t2, t2);
	fe256_mul(t2, t2, t1);   // z^(2^100 - 1)

	fe256_sq(t3, t2);
	for (int i = 1; i < 100; ++i) fe256_sq(t3, t3);
	fe256_mul(t2, t3, t2);   // z^(2^200 - 1)

	fe256_sq(t2, t2);
	for (int i = 1; i < 50; ++i) fe256_sq(t2, t2);
	fe256_mul(t1, t2, t1);   // z^(2^250 - 1)

	fe256_sq(t1, t1);
	for (int i = 1; i < 5; ++i) fe256_sq(t1, t1);
	fe256_mul(out, t1, t0);  // z^(2^255 - 21)
}

#endif // __CUDA_ARCH__

#endif // SEARCH_ED25519_FE256_CUH
