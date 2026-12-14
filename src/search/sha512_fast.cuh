#ifndef SEARCH_SHA512_FAST_CUH
#define SEARCH_SHA512_FAST_CUH

#include <stdint.h>
#include <cuda_runtime.h>

#ifdef __CUDACC__
static __device__ __constant__ uint64_t SHA512_FAST_K[80] = {
	0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
	0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
	0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
	0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
	0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
	0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
	0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
	0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
	0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
	0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
	0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
	0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
	0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
	0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
	0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
	0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
	0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
	0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
	0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
	0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL};
#endif

#ifdef __CUDA_ARCH__

template <unsigned int N>
static __device__ __forceinline__ uint64_t sha512_rotr64(uint64_t x)
{
	uint32_t lo = static_cast<uint32_t>(x);
	uint32_t hi = static_cast<uint32_t>(x >> 32);
	uint32_t rlo, rhi;
	if constexpr (N < 32)
	{
		rlo = __funnelshift_r(lo, hi, N);
		rhi = __funnelshift_r(hi, lo, N);
	}
	else
	{
		rlo = __funnelshift_r(hi, lo, N - 32);
		rhi = __funnelshift_r(lo, hi, N - 32);
	}
	return (static_cast<uint64_t>(rhi) << 32) | static_cast<uint64_t>(rlo);
}

static __device__ __forceinline__ uint64_t sha512_ch(uint64_t x, uint64_t y, uint64_t z)
{
	return (z ^ (x & (y ^ z)));
}

static __device__ __forceinline__ uint64_t sha512_maj(uint64_t x, uint64_t y, uint64_t z)
{
	return (((x | y) & z) | (x & y));
}

static __device__ __forceinline__ uint64_t sha512_Sigma0(uint64_t x)
{
	return sha512_rotr64<28>(x) ^ sha512_rotr64<34>(x) ^ sha512_rotr64<39>(x);
}

static __device__ __forceinline__ uint64_t sha512_Sigma1(uint64_t x)
{
	return sha512_rotr64<14>(x) ^ sha512_rotr64<18>(x) ^ sha512_rotr64<41>(x);
}

static __device__ __forceinline__ uint64_t sha512_gamma0(uint64_t x)
{
	return sha512_rotr64<1>(x) ^ sha512_rotr64<8>(x) ^ (x >> 7);
}

static __device__ __forceinline__ uint64_t sha512_gamma1(uint64_t x)
{
	return sha512_rotr64<19>(x) ^ sha512_rotr64<61>(x) ^ (x >> 6);
}

// Precomputed state after rounds 0, 1, 2 for fixed (W0, W1, W2), reusing across all W3 increments.
struct sha512_prefix_ctx
{
	uint64_t a3, b3, c3, d3, e3, f3, g3, h3;
	uint64_t w2;
	uint64_t w16;
	uint64_t w17;
};

#define SHA512_FAST_ROUND(a, b, c, d, e, f, g, h, k_val, w_val)          \
	do {                                                                 \
		uint64_t _t0 = (h) + sha512_Sigma1(e) + sha512_ch(e, f, g) +     \
					   (k_val) + (w_val);                                \
		uint64_t _t1 = sha512_Sigma0(a) + sha512_maj(a, b, c);           \
		(h) = (g);                                                       \
		(g) = (f);                                                       \
		(f) = (e);                                                       \
		(e) = (d) + _t0;                                                 \
		(d) = (c);                                                       \
		(c) = (b);                                                       \
		(b) = (a);                                                       \
		(a) = _t0 + _t1;                                                 \
	} while (0)

static __device__ __forceinline__ void sha512_prefix_init(
	sha512_prefix_ctx &ctx, uint64_t w0, uint64_t w1, uint64_t w2)
{
	uint64_t a = 0x6a09e667f3bcc908ULL;
	uint64_t b = 0xbb67ae8584caa73bULL;
	uint64_t c = 0x3c6ef372fe94f82bULL;
	uint64_t d = 0xa54ff53a5f1d36f1ULL;
	uint64_t e = 0x510e527fade682d1ULL;
	uint64_t f = 0x9b05688c2b3e6c1fULL;
	uint64_t g = 0x1f83d9abfb41bd6bULL;
	uint64_t h = 0x5be0cd19137e2179ULL;

	SHA512_FAST_ROUND(a, b, c, d, e, f, g, h, SHA512_FAST_K[0], w0);
	SHA512_FAST_ROUND(a, b, c, d, e, f, g, h, SHA512_FAST_K[1], w1);
	SHA512_FAST_ROUND(a, b, c, d, e, f, g, h, SHA512_FAST_K[2], w2);

	ctx.a3 = a; ctx.b3 = b; ctx.c3 = c; ctx.d3 = d;
	ctx.e3 = e; ctx.f3 = f; ctx.g3 = g; ctx.h3 = h;
	ctx.w2 = w2;
	// w[16] = w[0] + gamma0(w[1]) + w[9](=0) + gamma1(w[14]=0)
	ctx.w16 = w0 + sha512_gamma0(w1);
	// w[17] = w[1] + gamma0(w[2]) + w[10](=0) + gamma1(w[15]=256)
	// gamma1(256) = rotr(256,19) ^ rotr(256,61) ^ (256>>6) = 0x0020000000000804ULL
	ctx.w17 = w1 + sha512_gamma0(w2) + 0x0020000000000804ULL;
}

// Compute clamped Ed25519 scalar[8] (little-endian uint32) from precomputed (w0,w1,w2) and w3.
static __device__ __forceinline__ void sha512_32_clamped_scalar(
	const sha512_prefix_ctx &ctx, uint64_t w3, uint32_t scalar[8])
{
	uint64_t a = ctx.a3, b = ctx.b3, c = ctx.c3, d = ctx.d3;
	uint64_t e = ctx.e3, f = ctx.f3, g = ctx.g3, h = ctx.h3;

	uint64_t W[16];
	W[0] = ctx.w16;
	W[1] = ctx.w17;
	W[2] = ctx.w2;
	W[3] = w3;
	W[4] = 0x8000000000000000ULL;
	W[5] = 0; W[6] = 0; W[7] = 0; W[8] = 0; W[9] = 0;
	W[10] = 0; W[11] = 0; W[12] = 0; W[13] = 0; W[14] = 0;
	W[15] = 256ULL;

	// Round 3: w3
	SHA512_FAST_ROUND(a, b, c, d, e, f, g, h, SHA512_FAST_K[3], w3);
	// Round 4: 0x8000000000000000ULL
	SHA512_FAST_ROUND(a, b, c, d, e, f, g, h, SHA512_FAST_K[4], 0x8000000000000000ULL);
	// Rounds 5..14: W[i] == 0
	#pragma unroll
	for (int i = 5; i < 15; ++i)
	{
		SHA512_FAST_ROUND(a, b, c, d, e, f, g, h, SHA512_FAST_K[i], 0ULL);
	}
	// Round 15: 256ULL
	SHA512_FAST_ROUND(a, b, c, d, e, f, g, h, SHA512_FAST_K[15], 256ULL);

	// Round 16: W[0] = w16 (already precomputed)
	SHA512_FAST_ROUND(a, b, c, d, e, f, g, h, SHA512_FAST_K[16], W[0]);
	// Round 17: W[1] = w17 (already precomputed)
	SHA512_FAST_ROUND(a, b, c, d, e, f, g, h, SHA512_FAST_K[17], W[1]);

	// Round 18: W[2] = w2 + gamma0(w3) + 0 + gamma1(w16)
	W[2] = W[2] + sha512_gamma0(W[3]) + sha512_gamma1(W[0]);
	SHA512_FAST_ROUND(a, b, c, d, e, f, g, h, SHA512_FAST_K[18], W[2]);

	// Round 19: W[3] = w3 + gamma0(0x8000000000000000ULL) + 0 + gamma1(w17)
	// gamma0(0x8000000000000000) = rotr(1) ^ rotr(8) ^ (>>7) = 0x4180000000000000ULL
	W[3] = W[3] + 0x4180000000000000ULL + sha512_gamma1(W[1]);
	SHA512_FAST_ROUND(a, b, c, d, e, f, g, h, SHA512_FAST_K[19], W[3]);

	// Rounds 20..79
	#pragma unroll
	for (int i = 20; i < 80; ++i)
	{
		int idx = i & 15;
		W[idx] += sha512_gamma1(W[(i - 2) & 15]) + W[(i - 7) & 15] + sha512_gamma0(W[(i - 15) & 15]);
		SHA512_FAST_ROUND(a, b, c, d, e, f, g, h, SHA512_FAST_K[i], W[idx]);
	}

	uint64_t s0 = 0x6a09e667f3bcc908ULL + a;
	uint64_t s1 = 0xbb67ae8584caa73bULL + b;
	uint64_t s2 = 0x3c6ef372fe94f82bULL + c;
	uint64_t s3 = 0xa54ff53a5f1d36f1ULL + d;

	// Convert big-endian SHA-512 words to little-endian Ed25519 scalar uint32[8]
	scalar[0] = __byte_perm(static_cast<uint32_t>(s0 >> 32), 0, 0x0123) & 0xFFFFFFF8u;
	scalar[1] = __byte_perm(static_cast<uint32_t>(s0),       0, 0x0123);
	scalar[2] = __byte_perm(static_cast<uint32_t>(s1 >> 32), 0, 0x0123);
	scalar[3] = __byte_perm(static_cast<uint32_t>(s1),       0, 0x0123);
	scalar[4] = __byte_perm(static_cast<uint32_t>(s2 >> 32), 0, 0x0123);
	scalar[5] = __byte_perm(static_cast<uint32_t>(s2),       0, 0x0123);
	scalar[6] = __byte_perm(static_cast<uint32_t>(s3 >> 32), 0, 0x0123);
	scalar[7] = (__byte_perm(static_cast<uint32_t>(s3),      0, 0x0123) & 0x3FFFFFFFu) | 0x40000000u;
}

#undef SHA512_FAST_ROUND

static __device__ __forceinline__ void store_seed_be64(
	unsigned char seed[32], uint64_t w0, uint64_t w1, uint64_t w2, uint64_t w3)
{
	uint64_t words[4] = {w0, w1, w2, w3};
	#pragma unroll
	for (int i = 0; i < 4; ++i)
	{
		uint64_t w = words[i];
		seed[8 * i + 0] = static_cast<unsigned char>(w >> 56);
		seed[8 * i + 1] = static_cast<unsigned char>(w >> 48);
		seed[8 * i + 2] = static_cast<unsigned char>(w >> 40);
		seed[8 * i + 3] = static_cast<unsigned char>(w >> 32);
		seed[8 * i + 4] = static_cast<unsigned char>(w >> 24);
		seed[8 * i + 5] = static_cast<unsigned char>(w >> 16);
		seed[8 * i + 6] = static_cast<unsigned char>(w >> 8);
		seed[8 * i + 7] = static_cast<unsigned char>(w);
	}
}

#endif // __CUDA_ARCH__

#endif // SEARCH_SHA512_FAST_CUH
