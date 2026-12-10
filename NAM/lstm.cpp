#include <algorithm>
#include <cassert>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifndef NAM_LSTM_NEON
  #if defined(__aarch64__) || defined(_M_ARM64)
    #define NAM_LSTM_NEON 1
  #else
    #define NAM_LSTM_NEON 0
  #endif
#endif

#if NAM_LSTM_NEON
  #if defined(_MSC_VER) && !defined(__clang__)
    #include <arm64_neon.h>
  #else
    #include <arm_neon.h>
  #endif
#endif

#include "compiler.h"
#include "registry.h"
#include "lstm.h"

#if NAM_LSTM_NEON
namespace
{

// Strip-major packing helper for AArch64 NEON GEMV.
//
// `LSTMCell::_w` has `M = 4 * hidden_size` rows (always a multiple of 4) and
// `K = input_size + hidden_size` columns. Packing into contiguous horizontal
// strips of height `S` in `{64, 48, 32, 16, 8, 4}` guarantees:
//   - Zero scalar tail in the GEMV for every possible hidden_size.
//   - Linear, 16-byte-aligned memory streaming inside each strip (eliminates
//     L1D stride/set-conflict misses on large hidden sizes like H=32/64).
//   - Single-pass execution over `xh` for H <= 16 (H=4, 8, 12, 16).
//   - Zero extra memory (stored directly inside `LSTMCell::_w`).
inline int next_gemv_strip_rows(const int rem_rows)
{
  if (rem_rows >= 64)
    return 64;
  if (rem_rows >= 48)
    return 48;
  if (rem_rows >= 32)
    return 32;
  if (rem_rows >= 16)
    return 16;
  if (rem_rows >= 8)
    return 8;
  return 4;
}

template <int VECS>
inline void gemv_strip_neon(const float* NAM_RESTRICT w_strip, const float* NAM_RESTRICT xh,
                            const float* NAM_RESTRICT bias, float* NAM_RESTRICT out, const int K)
{
  constexpr int S = VECS * 4;
  float32x4_t acc[VECS];
  for (int v = 0; v < VECS; ++v)
    acc[v] = vld1q_f32(bias + v * 4);

  const float* NAM_RESTRICT wp = w_strip;
  int k = 0;
  for (; k + 4 <= K; k += 4)
  {
    const float32x4_t xv = vld1q_f32(xh + k);
    for (int v = 0; v < VECS; ++v)
      acc[v] = vfmaq_laneq_f32(acc[v], vld1q_f32(wp + v * 4), xv, 0);
    wp += S;
    for (int v = 0; v < VECS; ++v)
      acc[v] = vfmaq_laneq_f32(acc[v], vld1q_f32(wp + v * 4), xv, 1);
    wp += S;
    for (int v = 0; v < VECS; ++v)
      acc[v] = vfmaq_laneq_f32(acc[v], vld1q_f32(wp + v * 4), xv, 2);
    wp += S;
    for (int v = 0; v < VECS; ++v)
      acc[v] = vfmaq_laneq_f32(acc[v], vld1q_f32(wp + v * 4), xv, 3);
    wp += S;
  }
  for (; k < K; ++k)
  {
    const float32x4_t sv = vdupq_n_f32(xh[k]);
    for (int v = 0; v < VECS; ++v)
      acc[v] = vfmaq_f32(acc[v], vld1q_f32(wp + v * 4), sv);
    wp += S;
  }
  for (int v = 0; v < VECS; ++v)
    vst1q_f32(out + v * 4, acc[v]);
}

// Multi-accumulator specialization for narrow strips (4 and 8 rows) to hide
// Cortex-A72's 4-cycle FMA latency across the K reduction loop.
template <>
inline void gemv_strip_neon<1>(const float* NAM_RESTRICT w_strip, const float* NAM_RESTRICT xh,
                               const float* NAM_RESTRICT bias, float* NAM_RESTRICT out, const int K)
{
  float32x4_t a0 = vld1q_f32(bias);
  float32x4_t a1 = vdupq_n_f32(0.0f);
  float32x4_t a2 = vdupq_n_f32(0.0f);
  float32x4_t a3 = vdupq_n_f32(0.0f);
  const float* NAM_RESTRICT wp = w_strip;
  int k = 0;
  for (; k + 4 <= K; k += 4)
  {
    const float32x4_t xv = vld1q_f32(xh + k);
    a0 = vfmaq_laneq_f32(a0, vld1q_f32(wp), xv, 0);
    a1 = vfmaq_laneq_f32(a1, vld1q_f32(wp + 4), xv, 1);
    a2 = vfmaq_laneq_f32(a2, vld1q_f32(wp + 8), xv, 2);
    a3 = vfmaq_laneq_f32(a3, vld1q_f32(wp + 12), xv, 3);
    wp += 16;
  }
  a0 = vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
  for (; k < K; ++k)
  {
    a0 = vfmaq_f32(a0, vld1q_f32(wp), vdupq_n_f32(xh[k]));
    wp += 4;
  }
  vst1q_f32(out, a0);
}

template <>
inline void gemv_strip_neon<2>(const float* NAM_RESTRICT w_strip, const float* NAM_RESTRICT xh,
                               const float* NAM_RESTRICT bias, float* NAM_RESTRICT out, const int K)
{
  float32x4_t a0 = vld1q_f32(bias);
  float32x4_t a1 = vld1q_f32(bias + 4);
  float32x4_t b0 = vdupq_n_f32(0.0f);
  float32x4_t b1 = vdupq_n_f32(0.0f);
  const float* NAM_RESTRICT wp = w_strip;
  int k = 0;
  for (; k + 4 <= K; k += 4)
  {
    const float32x4_t xv = vld1q_f32(xh + k);
    a0 = vfmaq_laneq_f32(a0, vld1q_f32(wp), xv, 0);
    a1 = vfmaq_laneq_f32(a1, vld1q_f32(wp + 4), xv, 0);
    b0 = vfmaq_laneq_f32(b0, vld1q_f32(wp + 8), xv, 1);
    b1 = vfmaq_laneq_f32(b1, vld1q_f32(wp + 12), xv, 1);
    a0 = vfmaq_laneq_f32(a0, vld1q_f32(wp + 16), xv, 2);
    a1 = vfmaq_laneq_f32(a1, vld1q_f32(wp + 20), xv, 2);
    b0 = vfmaq_laneq_f32(b0, vld1q_f32(wp + 24), xv, 3);
    b1 = vfmaq_laneq_f32(b1, vld1q_f32(wp + 28), xv, 3);
    wp += 32;
  }
  a0 = vaddq_f32(a0, b0);
  a1 = vaddq_f32(a1, b1);
  for (; k < K; ++k)
  {
    const float32x4_t sv = vdupq_n_f32(xh[k]);
    a0 = vfmaq_f32(a0, vld1q_f32(wp), sv);
    a1 = vfmaq_f32(a1, vld1q_f32(wp + 4), sv);
    wp += 8;
  }
  vst1q_f32(out, a0);
  vst1q_f32(out + 4, a1);
}

inline void gemv_ifgo_neon(const float* NAM_RESTRICT w_packed, const float* NAM_RESTRICT xh,
                           const float* NAM_RESTRICT bias, float* NAM_RESTRICT ifgo, const int M, const int K)
{
  int row = 0;
  while (row < M)
  {
    const int s = next_gemv_strip_rows(M - row);
    const float* wp = w_packed + static_cast<size_t>(row) * static_cast<size_t>(K);
    const float* bp = bias + row;
    float* op = ifgo + row;
    switch (s)
    {
      case 64: gemv_strip_neon<16>(wp, xh, bp, op, K); break;
      case 48: gemv_strip_neon<12>(wp, xh, bp, op, K); break;
      case 32: gemv_strip_neon<8>(wp, xh, bp, op, K); break;
      case 16: gemv_strip_neon<4>(wp, xh, bp, op, K); break;
      case 8: gemv_strip_neon<2>(wp, xh, bp, op, K); break;
      default: gemv_strip_neon<1>(wp, xh, bp, op, K); break;
    }
    row += s;
  }
}

// High-accuracy NEON Estrin degree-6 exp constants (max error ~1.2e-7 on [-ln2/2, ln2/2]).
constexpr float kPolyLog2E = 1.4426950408889634f;
constexpr float kPolyLn2 = 0.6931471805599453f;
constexpr float kPolyExpC2 = 0.5f;
constexpr float kPolyExpC3 = 1.6666667163372e-01f;
constexpr float kPolyExpC4 = 4.1666667908430e-02f;
constexpr float kPolyExpC5 = 8.3333337679505e-03f;
constexpr float kPolyExpC6 = 1.3888889220953e-03f;
constexpr float kSigmoidClamp = 20.0f;
constexpr float kTanhClamp = 10.0f;

// 2-step Newton-Raphson reciprocal (accurate to full 23-24 bit float32 mantissa).
inline float32x4_t neon_recip(const float32x4_t d)
{
  float32x4_t r = vrecpeq_f32(d);
  r = vmulq_f32(r, vrecpsq_f32(d, r));
  r = vmulq_f32(r, vrecpsq_f32(d, r));
  return r;
}

struct NeonCellStep
{
  float32x4_t c;
  float32x4_t sig_o;
};

struct NeonFloat32x4Pair
{
  float32x4_t v0;
  float32x4_t v1;
};

// 4-way interleaved gate evaluation for 4 hidden units (default accuracy mode):
//   sig_f = sigmoid(gf), sig_i = sigmoid(gi), sig_o = sigmoid(go), tanh_g = tanh(gg)
//   new_c = sig_f * old_c + sig_i * tanh_g
// Returns {new_c, sig_o} so pairs of chunks can interleave the final tanh(new_c).
inline NeonCellStep lstm_cell_step_exact_neon(const float32x4_t gf, const float32x4_t gi, const float32x4_t gg,
                                              const float32x4_t go, const float32x4_t old_c)
{
  const float32x4_t sig_lo = vdupq_n_f32(-kSigmoidClamp);
  const float32x4_t sig_hi = vdupq_n_f32(kSigmoidClamp);
  const float32x4_t tanh_lo = vdupq_n_f32(-kTanhClamp);
  const float32x4_t tanh_hi = vdupq_n_f32(kTanhClamp);
  const float32x4_t log2e = vdupq_n_f32(kPolyLog2E);
  const float32x4_t ln2 = vdupq_n_f32(kPolyLn2);
  const float32x4_t one = vdupq_n_f32(1.0f);
  const float32x4_t neg_one = vdupq_n_f32(-1.0f);
  const float32x4_t zero = vdupq_n_f32(0.0f);
  const float32x4_t c2 = vdupq_n_f32(kPolyExpC2);
  const float32x4_t c3 = vdupq_n_f32(kPolyExpC3);
  const float32x4_t c4 = vdupq_n_f32(kPolyExpC4);
  const float32x4_t c5 = vdupq_n_f32(kPolyExpC5);
  const float32x4_t c6 = vdupq_n_f32(kPolyExpC6);
  const int32x4_t bias = vdupq_n_s32(127);

  const float32x4_t af = vnegq_f32(vmaxq_f32(sig_lo, vminq_f32(sig_hi, gf)));
  const float32x4_t ai = vnegq_f32(vmaxq_f32(sig_lo, vminq_f32(sig_hi, gi)));
  const float32x4_t ao = vnegq_f32(vmaxq_f32(sig_lo, vminq_f32(sig_hi, go)));
  const float32x4_t ag = vmaxq_f32(tanh_lo, vminq_f32(tanh_hi, gg));

  const float32x4_t kf = vrndnq_f32(vmulq_f32(af, log2e));
  const float32x4_t ki = vrndnq_f32(vmulq_f32(ai, log2e));
  const float32x4_t ko = vrndnq_f32(vmulq_f32(ao, log2e));
  const float32x4_t kg = vrndnq_f32(vmulq_f32(ag, log2e));

  const float32x4_t rf = vfmsq_f32(af, kf, ln2);
  const float32x4_t ri = vfmsq_f32(ai, ki, ln2);
  const float32x4_t ro = vfmsq_f32(ao, ko, ln2);
  const float32x4_t rg = vfmsq_f32(ag, kg, ln2);

  const float32x4_t r2f = vmulq_f32(rf, rf);
  const float32x4_t r2i = vmulq_f32(ri, ri);
  const float32x4_t r2o = vmulq_f32(ro, ro);
  const float32x4_t r2g = vmulq_f32(rg, rg);

  const float32x4_t p01f = vaddq_f32(one, rf);
  const float32x4_t p01i = vaddq_f32(one, ri);
  const float32x4_t p01o = vaddq_f32(one, ro);
  const float32x4_t p01g = vaddq_f32(one, rg);

  const float32x4_t p23f = vfmaq_f32(c2, c3, rf);
  const float32x4_t p23i = vfmaq_f32(c2, c3, ri);
  const float32x4_t p23o = vfmaq_f32(c2, c3, ro);
  const float32x4_t p23g = vfmaq_f32(c2, c3, rg);

  const float32x4_t p45f = vfmaq_f32(c4, c5, rf);
  const float32x4_t p45i = vfmaq_f32(c4, c5, ri);
  const float32x4_t p45o = vfmaq_f32(c4, c5, ro);
  const float32x4_t p45g = vfmaq_f32(c4, c5, rg);

  const float32x4_t p0123f = vfmaq_f32(p01f, p23f, r2f);
  const float32x4_t p0123i = vfmaq_f32(p01i, p23i, r2i);
  const float32x4_t p0123o = vfmaq_f32(p01o, p23o, r2o);
  const float32x4_t p0123g = vfmaq_f32(p01g, p23g, r2g);

  const float32x4_t p456f = vfmaq_f32(p45f, c6, r2f);
  const float32x4_t p456i = vfmaq_f32(p45i, c6, r2i);
  const float32x4_t p456o = vfmaq_f32(p45o, c6, r2o);
  const float32x4_t p456g = vfmaq_f32(p45g, c6, r2g);

  const float32x4_t r4f = vmulq_f32(r2f, r2f);
  const float32x4_t r4i = vmulq_f32(r2i, r2i);
  const float32x4_t r4o = vmulq_f32(r2o, r2o);
  const float32x4_t r4g = vmulq_f32(r2g, r2g);

  const float32x4_t pf = vfmaq_f32(p0123f, p456f, r4f);
  const float32x4_t pi = vfmaq_f32(p0123i, p456i, r4i);
  const float32x4_t po = vfmaq_f32(p0123o, p456o, r4o);
  const float32x4_t pg = vfmaq_f32(p0123g, p456g, r4g);

  const float32x4_t sf = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(kf), bias), 23));
  const float32x4_t si = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(ki), bias), 23));
  const float32x4_t so = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(ko), bias), 23));
  const float32x4_t sg = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(kg), bias), 23));

  const float32x4_t ef = vmulq_f32(pf, sf);
  const float32x4_t ei = vmulq_f32(pi, si);
  const float32x4_t eo = vmulq_f32(po, so);
  const float32x4_t eg = vmulq_f32(pg, sg);

  const float32x4_t u2g = vmulq_f32(eg, eg);
  const float32x4_t df = vaddq_f32(one, ef);
  const float32x4_t di = vaddq_f32(one, ei);
  const float32x4_t do_ = vaddq_f32(one, eo);
  const float32x4_t dg = vaddq_f32(u2g, one);
  const float32x4_t ng = vsubq_f32(u2g, one);

  float32x4_t rec_f = vrecpeq_f32(df);
  float32x4_t rec_i = vrecpeq_f32(di);
  float32x4_t rec_o = vrecpeq_f32(do_);
  float32x4_t rec_g = vrecpeq_f32(dg);

  rec_f = vmulq_f32(rec_f, vrecpsq_f32(df, rec_f));
  rec_i = vmulq_f32(rec_i, vrecpsq_f32(di, rec_i));
  rec_o = vmulq_f32(rec_o, vrecpsq_f32(do_, rec_o));
  rec_g = vmulq_f32(rec_g, vrecpsq_f32(dg, rec_g));

  rec_f = vmulq_f32(rec_f, vrecpsq_f32(df, rec_f));
  rec_i = vmulq_f32(rec_i, vrecpsq_f32(di, rec_i));
  rec_o = vmulq_f32(rec_o, vrecpsq_f32(do_, rec_o));
  rec_g = vmulq_f32(rec_g, vrecpsq_f32(dg, rec_g));

  const float32x4_t sig_f = vmaxq_f32(zero, vminq_f32(one, rec_f));
  const float32x4_t sig_i = vmaxq_f32(zero, vminq_f32(one, rec_i));
  const float32x4_t sig_o = vmaxq_f32(zero, vminq_f32(one, rec_o));
  const float32x4_t tanh_g = vmaxq_f32(neg_one, vminq_f32(one, vmulq_f32(ng, rec_g)));

  return {vfmaq_f32(vmulq_f32(sig_f, old_c), sig_i, tanh_g), sig_o};
}

inline NeonFloat32x4Pair neon_tanh_poly_x2(const float32x4_t x0, const float32x4_t x1)
{
  const float32x4_t lo = vdupq_n_f32(-kTanhClamp);
  const float32x4_t hi = vdupq_n_f32(kTanhClamp);
  const float32x4_t log2e = vdupq_n_f32(kPolyLog2E);
  const float32x4_t ln2 = vdupq_n_f32(kPolyLn2);
  const float32x4_t one = vdupq_n_f32(1.0f);
  const float32x4_t neg_one = vdupq_n_f32(-1.0f);
  const float32x4_t c2 = vdupq_n_f32(kPolyExpC2);
  const float32x4_t c3 = vdupq_n_f32(kPolyExpC3);
  const float32x4_t c4 = vdupq_n_f32(kPolyExpC4);
  const float32x4_t c5 = vdupq_n_f32(kPolyExpC5);
  const float32x4_t c6 = vdupq_n_f32(kPolyExpC6);
  const int32x4_t bias = vdupq_n_s32(127);

  const float32x4_t a0 = vmaxq_f32(lo, vminq_f32(hi, x0));
  const float32x4_t a1 = vmaxq_f32(lo, vminq_f32(hi, x1));

  const float32x4_t k0 = vrndnq_f32(vmulq_f32(a0, log2e));
  const float32x4_t k1 = vrndnq_f32(vmulq_f32(a1, log2e));

  const float32x4_t r0 = vfmsq_f32(a0, k0, ln2);
  const float32x4_t r1 = vfmsq_f32(a1, k1, ln2);

  const float32x4_t r2_0 = vmulq_f32(r0, r0);
  const float32x4_t r2_1 = vmulq_f32(r1, r1);

  const float32x4_t p01_0 = vaddq_f32(one, r0);
  const float32x4_t p01_1 = vaddq_f32(one, r1);
  const float32x4_t p23_0 = vfmaq_f32(c2, c3, r0);
  const float32x4_t p23_1 = vfmaq_f32(c2, c3, r1);
  const float32x4_t p45_0 = vfmaq_f32(c4, c5, r0);
  const float32x4_t p45_1 = vfmaq_f32(c4, c5, r1);

  const float32x4_t p0123_0 = vfmaq_f32(p01_0, p23_0, r2_0);
  const float32x4_t p0123_1 = vfmaq_f32(p01_1, p23_1, r2_1);
  const float32x4_t p456_0 = vfmaq_f32(p45_0, c6, r2_0);
  const float32x4_t p456_1 = vfmaq_f32(p45_1, c6, r2_1);

  const float32x4_t r4_0 = vmulq_f32(r2_0, r2_0);
  const float32x4_t r4_1 = vmulq_f32(r2_1, r2_1);

  const float32x4_t p0 = vfmaq_f32(p0123_0, p456_0, r4_0);
  const float32x4_t p1 = vfmaq_f32(p0123_1, p456_1, r4_1);

  const float32x4_t s0 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(k0), bias), 23));
  const float32x4_t s1 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(k1), bias), 23));

  const float32x4_t e0 = vmulq_f32(p0, s0);
  const float32x4_t e1 = vmulq_f32(p1, s1);

  const float32x4_t u2_0 = vmulq_f32(e0, e0);
  const float32x4_t u2_1 = vmulq_f32(e1, e1);

  const float32x4_t d0 = vaddq_f32(u2_0, one);
  const float32x4_t d1 = vaddq_f32(u2_1, one);
  const float32x4_t n0 = vsubq_f32(u2_0, one);
  const float32x4_t n1 = vsubq_f32(u2_1, one);

  float32x4_t rec0 = vrecpeq_f32(d0);
  float32x4_t rec1 = vrecpeq_f32(d1);
  rec0 = vmulq_f32(rec0, vrecpsq_f32(d0, rec0));
  rec1 = vmulq_f32(rec1, vrecpsq_f32(d1, rec1));
  rec0 = vmulq_f32(rec0, vrecpsq_f32(d0, rec0));
  rec1 = vmulq_f32(rec1, vrecpsq_f32(d1, rec1));

  return {vmaxq_f32(neg_one, vminq_f32(one, vmulq_f32(n0, rec0))),
          vmaxq_f32(neg_one, vminq_f32(one, vmulq_f32(n1, rec1)))};
}

inline float32x4_t neon_tanh_poly_x1(const float32x4_t x)
{
  const float32x4_t a = vmaxq_f32(vdupq_n_f32(-kTanhClamp), vminq_f32(vdupq_n_f32(kTanhClamp), x));
  const float32x4_t k = vrndnq_f32(vmulq_f32(a, vdupq_n_f32(kPolyLog2E)));
  const float32x4_t r = vfmsq_f32(a, k, vdupq_n_f32(kPolyLn2));
  const float32x4_t r2 = vmulq_f32(r, r);
  const float32x4_t one = vdupq_n_f32(1.0f);
  const float32x4_t p01 = vaddq_f32(one, r);
  const float32x4_t p23 = vfmaq_f32(vdupq_n_f32(kPolyExpC2), vdupq_n_f32(kPolyExpC3), r);
  const float32x4_t p45 = vfmaq_f32(vdupq_n_f32(kPolyExpC4), vdupq_n_f32(kPolyExpC5), r);
  const float32x4_t p0123 = vfmaq_f32(p01, p23, r2);
  const float32x4_t p456 = vfmaq_f32(p45, vdupq_n_f32(kPolyExpC6), r2);
  const float32x4_t p = vfmaq_f32(p0123, p456, vmulq_f32(r2, r2));
  const float32x4_t s = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(k), vdupq_n_s32(127)), 23));
  const float32x4_t e = vmulq_f32(p, s);
  const float32x4_t u2 = vmulq_f32(e, e);
  const float32x4_t d = vaddq_f32(u2, one);
  const float32x4_t n = vsubq_f32(u2, one);
  return vmaxq_f32(vdupq_n_f32(-1.0f), vminq_f32(one, vmulq_f32(n, neon_recip(d))));
}

// Vectorized fast_tanh matching nam::activations::fast_tanh() exactly in formula.
constexpr float kFastTanhN0 = 2.45550750702956f;
constexpr float kFastTanhN2 = 0.893229853513558f;
constexpr float kFastTanhN3 = 0.821226666969744f;
constexpr float kFastTanhD0 = 2.44506634652299f;
constexpr float kFastTanhD1 = 0.814642734961073f;

inline float32x4_t neon_fast_tanh_x1(const float32x4_t x)
{
  const float32x4_t n0 = vdupq_n_f32(kFastTanhN0);
  const float32x4_t n2 = vdupq_n_f32(kFastTanhN2);
  const float32x4_t n3 = vdupq_n_f32(kFastTanhN3);
  const float32x4_t d0 = vdupq_n_f32(kFastTanhD0);
  const float32x4_t d1 = vdupq_n_f32(kFastTanhD1);

  const float32x4_t ax = vabsq_f32(x);
  const float32x4_t x2 = vmulq_f32(x, x);
  const float32x4_t num = vmulq_f32(x, vfmaq_f32(vfmaq_f32(n0, n0, ax), vfmaq_f32(n2, n3, ax), x2));
  const float32x4_t inner = vabsq_f32(vfmaq_f32(x, d1, vmulq_f32(x, ax)));
  const float32x4_t den = vfmaq_f32(d0, vaddq_f32(d0, x2), inner);
  return vmulq_f32(num, neon_recip(den));
}

inline NeonFloat32x4Pair neon_fast_tanh_x2(const float32x4_t x0, const float32x4_t x1)
{
  const float32x4_t n0 = vdupq_n_f32(kFastTanhN0);
  const float32x4_t n2 = vdupq_n_f32(kFastTanhN2);
  const float32x4_t n3 = vdupq_n_f32(kFastTanhN3);
  const float32x4_t d0 = vdupq_n_f32(kFastTanhD0);
  const float32x4_t d1 = vdupq_n_f32(kFastTanhD1);

  const float32x4_t ax0 = vabsq_f32(x0);
  const float32x4_t ax1 = vabsq_f32(x1);
  const float32x4_t x2_0 = vmulq_f32(x0, x0);
  const float32x4_t x2_1 = vmulq_f32(x1, x1);

  const float32x4_t num0 = vmulq_f32(x0, vfmaq_f32(vfmaq_f32(n0, n0, ax0), vfmaq_f32(n2, n3, ax0), x2_0));
  const float32x4_t num1 = vmulq_f32(x1, vfmaq_f32(vfmaq_f32(n0, n0, ax1), vfmaq_f32(n2, n3, ax1), x2_1));

  const float32x4_t in0 = vabsq_f32(vfmaq_f32(x0, d1, vmulq_f32(x0, ax0)));
  const float32x4_t in1 = vabsq_f32(vfmaq_f32(x1, d1, vmulq_f32(x1, ax1)));

  const float32x4_t den0 = vfmaq_f32(d0, vaddq_f32(d0, x2_0), in0);
  const float32x4_t den1 = vfmaq_f32(d0, vaddq_f32(d0, x2_1), in1);

  float32x4_t r0 = vrecpeq_f32(den0);
  float32x4_t r1 = vrecpeq_f32(den1);
  r0 = vmulq_f32(r0, vrecpsq_f32(den0, r0));
  r1 = vmulq_f32(r1, vrecpsq_f32(den1, r1));
  r0 = vmulq_f32(r0, vrecpsq_f32(den0, r0));
  r1 = vmulq_f32(r1, vrecpsq_f32(den1, r1));

  return {vmulq_f32(num0, r0), vmulq_f32(num1, r1)};
}

inline NeonCellStep lstm_cell_step_fast_neon(const float32x4_t gf, const float32x4_t gi, const float32x4_t gg,
                                             const float32x4_t go, const float32x4_t old_c)
{
  const float32x4_t half = vdupq_n_f32(0.5f);
  const float32x4_t n0 = vdupq_n_f32(kFastTanhN0);
  const float32x4_t n2 = vdupq_n_f32(kFastTanhN2);
  const float32x4_t n3 = vdupq_n_f32(kFastTanhN3);
  const float32x4_t d0 = vdupq_n_f32(kFastTanhD0);
  const float32x4_t d1 = vdupq_n_f32(kFastTanhD1);

  // fast_sigmoid(x) = 0.5 * fast_tanh(0.5 * x) + 0.5
  const float32x4_t xf = vmulq_f32(gf, half);
  const float32x4_t xi = vmulq_f32(gi, half);
  const float32x4_t xo = vmulq_f32(go, half);
  const float32x4_t xg = gg;

  const float32x4_t axf = vabsq_f32(xf);
  const float32x4_t axi = vabsq_f32(xi);
  const float32x4_t axo = vabsq_f32(xo);
  const float32x4_t axg = vabsq_f32(xg);

  const float32x4_t x2f = vmulq_f32(xf, xf);
  const float32x4_t x2i = vmulq_f32(xi, xi);
  const float32x4_t x2o = vmulq_f32(xo, xo);
  const float32x4_t x2g = vmulq_f32(xg, xg);

  const float32x4_t numf = vmulq_f32(xf, vfmaq_f32(vfmaq_f32(n0, n0, axf), vfmaq_f32(n2, n3, axf), x2f));
  const float32x4_t numi = vmulq_f32(xi, vfmaq_f32(vfmaq_f32(n0, n0, axi), vfmaq_f32(n2, n3, axi), x2i));
  const float32x4_t numo = vmulq_f32(xo, vfmaq_f32(vfmaq_f32(n0, n0, axo), vfmaq_f32(n2, n3, axo), x2o));
  const float32x4_t numg = vmulq_f32(xg, vfmaq_f32(vfmaq_f32(n0, n0, axg), vfmaq_f32(n2, n3, axg), x2g));

  const float32x4_t inf = vabsq_f32(vfmaq_f32(xf, d1, vmulq_f32(xf, axf)));
  const float32x4_t ini = vabsq_f32(vfmaq_f32(xi, d1, vmulq_f32(xi, axi)));
  const float32x4_t ino = vabsq_f32(vfmaq_f32(xo, d1, vmulq_f32(xo, axo)));
  const float32x4_t ing = vabsq_f32(vfmaq_f32(xg, d1, vmulq_f32(xg, axg)));

  const float32x4_t denf = vfmaq_f32(d0, vaddq_f32(d0, x2f), inf);
  const float32x4_t deni = vfmaq_f32(d0, vaddq_f32(d0, x2i), ini);
  const float32x4_t deno = vfmaq_f32(d0, vaddq_f32(d0, x2o), ino);
  const float32x4_t deng = vfmaq_f32(d0, vaddq_f32(d0, x2g), ing);

  float32x4_t rf = vrecpeq_f32(denf);
  float32x4_t ri = vrecpeq_f32(deni);
  float32x4_t ro = vrecpeq_f32(deno);
  float32x4_t rg = vrecpeq_f32(deng);

  rf = vmulq_f32(rf, vrecpsq_f32(denf, rf));
  ri = vmulq_f32(ri, vrecpsq_f32(deni, ri));
  ro = vmulq_f32(ro, vrecpsq_f32(deno, ro));
  rg = vmulq_f32(rg, vrecpsq_f32(deng, rg));

  rf = vmulq_f32(rf, vrecpsq_f32(denf, rf));
  ri = vmulq_f32(ri, vrecpsq_f32(deni, ri));
  ro = vmulq_f32(ro, vrecpsq_f32(deno, ro));
  rg = vmulq_f32(rg, vrecpsq_f32(deng, rg));

  const float32x4_t sig_f = vfmaq_f32(half, half, vmulq_f32(numf, rf));
  const float32x4_t sig_i = vfmaq_f32(half, half, vmulq_f32(numi, ri));
  const float32x4_t sig_o = vfmaq_f32(half, half, vmulq_f32(numo, ro));
  const float32x4_t tanh_g = vmulq_f32(numg, rg);

  return {vfmaq_f32(vmulq_f32(sig_f, old_c), sig_i, tanh_g), sig_o};
}

inline float dot_product_neon(const float* NAM_RESTRICT a, const float* NAM_RESTRICT b, const int n)
{
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  int i = 0;
  for (; i + 8 <= n; i += 8)
  {
    acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
  }
  for (; i + 4 <= n; i += 4)
  {
    acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
  }
  float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
  for (; i < n; ++i)
    sum += a[i] * b[i];
  return sum;
}

} // namespace
#endif // NAM_LSTM_NEON

nam::lstm::LSTMCell::LSTMCell(const int input_size, const int hidden_size, std::vector<float>::iterator& weights)
{
  // Resize arrays
  this->_w.resize(4 * hidden_size, input_size + hidden_size);
  this->_b.resize(4 * hidden_size);
  this->_xh.resize(input_size + hidden_size);
  this->_ifgo.resize(4 * hidden_size);
  this->_c.resize(hidden_size);

  // Assign in row-major because that's how PyTorch goes.
#if NAM_LSTM_NEON
  {
    const int M = 4 * hidden_size;
    const int K = input_size + hidden_size;
    float* const w_data = this->_w.data();
    int row = 0;
    while (row < M)
    {
      const int s = next_gemv_strip_rows(M - row);
      float* const strip = w_data + static_cast<size_t>(row) * static_cast<size_t>(K);
      for (int r = 0; r < s; ++r)
        for (int c = 0; c < K; ++c)
          strip[static_cast<size_t>(c) * static_cast<size_t>(s) + static_cast<size_t>(r)] = *(weights++);
      row += s;
    }
  }
#else
  for (int i = 0; i < this->_w.rows(); i++)
    for (int j = 0; j < this->_w.cols(); j++)
      this->_w(i, j) = *(weights++);
#endif
  for (int i = 0; i < this->_b.size(); i++)
    this->_b[i] = *(weights++);
  const int h_offset = input_size;
  for (int i = 0; i < hidden_size; i++)
    this->_xh[i + h_offset] = *(weights++);
  for (int i = 0; i < hidden_size; i++)
    this->_c[i] = *(weights++);
}

void nam::lstm::LSTMCell::process_(const Eigen::Ref<const Eigen::VectorXf>& x)
{
  const long hidden_size = this->_get_hidden_size();
  const long input_size = this->_get_input_size();
#if NAM_LSTM_NEON
  const int H = static_cast<int>(hidden_size);
  const int in_sz = static_cast<int>(input_size);
  if (H <= 0)
    return;
  const int K = in_sz + H;
  float* NAM_RESTRICT xh_ptr = this->_xh.data();
  if (in_sz > 0)
    std::memcpy(xh_ptr, x.data(), static_cast<size_t>(in_sz) * sizeof(float));

  float* NAM_RESTRICT ifgo_ptr = this->_ifgo.data();
  gemv_ifgo_neon(this->_w.data(), xh_ptr, this->_b.data(), ifgo_ptr, 4 * H, K);

  const float* NAM_RESTRICT i_ptr = ifgo_ptr;
  const float* NAM_RESTRICT f_ptr = ifgo_ptr + H;
  const float* NAM_RESTRICT g_ptr = ifgo_ptr + 2 * H;
  const float* NAM_RESTRICT o_ptr = ifgo_ptr + 3 * H;
  float* NAM_RESTRICT c_ptr = this->_c.data();
  float* NAM_RESTRICT h_ptr = xh_ptr + in_sz;

  int h = 0;
  if (activations::Activation::using_fast_tanh)
  {
    for (; h + 8 <= H; h += 8)
    {
      const NeonCellStep s0 = lstm_cell_step_fast_neon(
        vld1q_f32(f_ptr + h), vld1q_f32(i_ptr + h), vld1q_f32(g_ptr + h), vld1q_f32(o_ptr + h), vld1q_f32(c_ptr + h));
      const NeonCellStep s1 = lstm_cell_step_fast_neon(vld1q_f32(f_ptr + h + 4), vld1q_f32(i_ptr + h + 4),
                                                       vld1q_f32(g_ptr + h + 4), vld1q_f32(o_ptr + h + 4),
                                                       vld1q_f32(c_ptr + h + 4));
      vst1q_f32(c_ptr + h, s0.c);
      vst1q_f32(c_ptr + h + 4, s1.c);

      const NeonFloat32x4Pair tc = neon_fast_tanh_x2(s0.c, s1.c);
      vst1q_f32(h_ptr + h, vmulq_f32(s0.sig_o, tc.v0));
      vst1q_f32(h_ptr + h + 4, vmulq_f32(s1.sig_o, tc.v1));
    }
    for (; h + 4 <= H; h += 4)
    {
      const NeonCellStep s = lstm_cell_step_fast_neon(
        vld1q_f32(f_ptr + h), vld1q_f32(i_ptr + h), vld1q_f32(g_ptr + h), vld1q_f32(o_ptr + h), vld1q_f32(c_ptr + h));
      vst1q_f32(c_ptr + h, s.c);
      vst1q_f32(h_ptr + h, vmulq_f32(s.sig_o, neon_fast_tanh_x1(s.c)));
    }
    for (; h < H; ++h)
    {
      const float new_c = activations::fast_sigmoid(f_ptr[h]) * c_ptr[h]
                          + activations::fast_sigmoid(i_ptr[h]) * activations::fast_tanh(g_ptr[h]);
      c_ptr[h] = new_c;
      h_ptr[h] = activations::fast_sigmoid(o_ptr[h]) * activations::fast_tanh(new_c);
    }
  }
  else
  {
    for (; h + 8 <= H; h += 8)
    {
      const NeonCellStep s0 = lstm_cell_step_exact_neon(
        vld1q_f32(f_ptr + h), vld1q_f32(i_ptr + h), vld1q_f32(g_ptr + h), vld1q_f32(o_ptr + h), vld1q_f32(c_ptr + h));
      const NeonCellStep s1 = lstm_cell_step_exact_neon(vld1q_f32(f_ptr + h + 4), vld1q_f32(i_ptr + h + 4),
                                                        vld1q_f32(g_ptr + h + 4), vld1q_f32(o_ptr + h + 4),
                                                        vld1q_f32(c_ptr + h + 4));
      vst1q_f32(c_ptr + h, s0.c);
      vst1q_f32(c_ptr + h + 4, s1.c);

      const NeonFloat32x4Pair tc = neon_tanh_poly_x2(s0.c, s1.c);
      vst1q_f32(h_ptr + h, vmulq_f32(s0.sig_o, tc.v0));
      vst1q_f32(h_ptr + h + 4, vmulq_f32(s1.sig_o, tc.v1));
    }
    for (; h + 4 <= H; h += 4)
    {
      const NeonCellStep s = lstm_cell_step_exact_neon(
        vld1q_f32(f_ptr + h), vld1q_f32(i_ptr + h), vld1q_f32(g_ptr + h), vld1q_f32(o_ptr + h), vld1q_f32(c_ptr + h));
      vst1q_f32(c_ptr + h, s.c);
      vst1q_f32(h_ptr + h, vmulq_f32(s.sig_o, neon_tanh_poly_x1(s.c)));
    }
    for (; h < H; ++h)
    {
      const float new_c =
        activations::sigmoid(f_ptr[h]) * c_ptr[h] + activations::sigmoid(i_ptr[h]) * tanhf(g_ptr[h]);
      c_ptr[h] = new_c;
      h_ptr[h] = activations::sigmoid(o_ptr[h]) * tanhf(new_c);
    }
  }
#else
  // Assign inputs
  this->_xh(Eigen::seq(0, input_size - 1)) = x;
  // The matmul. Use noalias() and a separate bias add so Eigen evaluates the
  // matrix-vector product directly into the pre-allocated _ifgo without a temporary.
  this->_ifgo.noalias() = this->_w * this->_xh;
  this->_ifgo += this->_b;
  // Elementwise updates (apply nonlinearities here)
  const long i_offset = 0;
  const long f_offset = hidden_size;
  const long g_offset = 2 * hidden_size;
  const long o_offset = 3 * hidden_size;
  const long h_offset = input_size;

  if (activations::Activation::using_fast_tanh)
  {
    for (auto i = 0; i < hidden_size; i++)
      this->_c[i] =
        activations::fast_sigmoid(this->_ifgo[i + f_offset]) * this->_c[i]
        + activations::fast_sigmoid(this->_ifgo[i + i_offset]) * activations::fast_tanh(this->_ifgo[i + g_offset]);

    for (int i = 0; i < hidden_size; i++)
      this->_xh[i + h_offset] =
        activations::fast_sigmoid(this->_ifgo[i + o_offset]) * activations::fast_tanh(this->_c[i]);
  }
  else
  {
    for (auto i = 0; i < hidden_size; i++)
      this->_c[i] = activations::sigmoid(this->_ifgo[i + f_offset]) * this->_c[i]
                    + activations::sigmoid(this->_ifgo[i + i_offset]) * tanhf(this->_ifgo[i + g_offset]);

    for (int i = 0; i < hidden_size; i++)
      this->_xh[i + h_offset] = activations::sigmoid(this->_ifgo[i + o_offset]) * tanhf(this->_c[i]);
  }
#endif
}

nam::lstm::LSTM::LSTM(const int in_channels, const int out_channels, const int num_layers, const int input_size,
                      const int hidden_size, std::vector<float>& weights, const double expected_sample_rate)
: DSP(in_channels, out_channels, expected_sample_rate)
{
  // Allocate input and output vectors
  this->_input.resize(input_size);
  this->_output.resize(out_channels);

  std::vector<float>::iterator it = weights.begin();
  for (int i = 0; i < num_layers; i++)
    this->_layers.push_back(LSTMCell(i == 0 ? input_size : hidden_size, hidden_size, it));

  // Load head weight as matrix (out_channels x hidden_size)
  // Weights are stored row-major: first row (output 0), then row 1 (output 1), etc.
  this->_head_weight.resize(out_channels, hidden_size);
  for (int out_ch = 0; out_ch < out_channels; out_ch++)
  {
    for (int h = 0; h < hidden_size; h++)
    {
      this->_head_weight(out_ch, h) = *(it++);
    }
  }

  // Load head bias as vector (out_channels)
  this->_head_bias.resize(out_channels);
  for (int out_ch = 0; out_ch < out_channels; out_ch++)
  {
    this->_head_bias(out_ch) = *(it++);
  }

  assert(it == weights.end());
}

void nam::lstm::LSTM::process(NAM_SAMPLE** input, NAM_SAMPLE** output, const int num_frames)
{
  const int in_channels = NumInputChannels();
  const int out_channels = NumOutputChannels();

#if NAM_LSTM_NEON
  if (in_channels == 1 && out_channels == 1 && this->_input.size() == 1 && !this->_layers.empty())
  {
    // Note: in0 and out0 may alias when the host processes in-place; do not mark restrict.
    const NAM_SAMPLE* in0 = input[0];
    NAM_SAMPLE* out0 = output[0];
    const size_t num_layers = this->_layers.size();
    const float* NAM_RESTRICT head_w = this->_head_weight.data();
    const float head_b = this->_head_bias[0];
    const int hidden_size = static_cast<int>(this->_head_weight.cols());
    for (int i = 0; i < num_frames; i++)
    {
      this->_input[0] = static_cast<float>(in0[i]);
      this->_layers[0].process_(this->_input);
      for (size_t l = 1; l < num_layers; l++)
        this->_layers[l].process_(this->_layers[l - 1].get_hidden_state());
      const Eigen::Ref<const Eigen::VectorXf> hidden_state = this->_layers[num_layers - 1].get_hidden_state();
      assert(hidden_size == static_cast<int>(hidden_state.size()));
      const float y = dot_product_neon(head_w, hidden_state.data(), hidden_size) + head_b;
      this->_output[0] = y;
      out0[i] = static_cast<NAM_SAMPLE>(y);
    }
    return;
  }
#endif

  for (int i = 0; i < num_frames; i++)
  {
    // Copy multi-channel input to _input vector
    for (int ch = 0; ch < in_channels; ch++)
    {
      this->_input(ch) = input[ch][i];
    }

    // Process sample (stores result in _output)
    this->_process_sample();

    // Copy multi-channel output from _output to output arrays
    for (int ch = 0; ch < out_channels; ch++)
    {
      output[ch][i] = this->_output(ch);
    }
  }
}

int nam::lstm::LSTM::GetPrewarmSamples()
{
  // Hacky, but a half-second seems to work for most models.
  int result = (int)(0.5 * mExpectedSampleRate);
  // If the expected sample rate wasn't provided, it'll be -1.
  // Make sure something still happens.
  return result <= 0 ? 1 : result;
}

void nam::lstm::LSTM::_process_sample()
{
  const int in_channels = NumInputChannels();
  const int out_channels = NumOutputChannels();

  if (this->_layers.size() == 0)
  {
    // No layers - pass input through to output (using first in_channels of output)
    const int channels_to_copy = std::min(in_channels, out_channels);
    for (int ch = 0; ch < channels_to_copy; ch++)
      this->_output(ch) = this->_input(ch);
    // Zero-fill remaining output channels if in_channels < out_channels
    for (int ch = channels_to_copy; ch < out_channels; ch++)
      this->_output(ch) = 0.0f;
    return;
  }

  this->_layers[0].process_(this->_input);
  for (size_t i = 1; i < this->_layers.size(); i++)
    this->_layers[i].process_(this->_layers[i - 1].get_hidden_state());

  // Compute output using head weight matrix and bias vector
  // _output = _head_weight * hidden_state + _head_bias
  // Bind to an Eigen::Ref (a non-owning view) so reading the hidden state does not allocate.
  const Eigen::Ref<const Eigen::VectorXf> hidden_state = this->_layers[this->_layers.size() - 1].get_hidden_state();

#if NAM_LSTM_NEON
  if (out_channels == 1)
  {
    this->_output[0] =
      dot_product_neon(this->_head_weight.data(), hidden_state.data(), static_cast<int>(hidden_state.size()))
      + this->_head_bias[0];
    return;
  }
#endif

  // Compute matrix-vector product: (out_channels x hidden_size) * (hidden_size) = (out_channels)
  // Store directly in _output (which is already sized correctly in constructor)
  this->_output.noalias() = this->_head_weight * hidden_state;

  // Add bias: (out_channels) += (out_channels)
  this->_output.noalias() += this->_head_bias;
}

// Config parser
nam::lstm::LSTMConfig nam::lstm::parse_config_json(const nlohmann::json& config)
{
  LSTMConfig c;
  c.num_layers = config["num_layers"];
  c.input_size = config["input_size"];
  c.hidden_size = config["hidden_size"];
  // Default to 1 channel in/out for backward compatibility
  c.in_channels = config.value("in_channels", 1);
  c.out_channels = config.value("out_channels", 1);
  return c;
}

// LSTMConfig::create()
std::unique_ptr<nam::DSP> nam::lstm::LSTMConfig::create(std::vector<float> weights, double sampleRate)
{
  return std::make_unique<nam::lstm::LSTM>(
    in_channels, out_channels, num_layers, input_size, hidden_size, weights, sampleRate);
}

// Config parser for ConfigParserRegistry
std::unique_ptr<nam::ModelConfig> nam::lstm::create_config(const nlohmann::json& config, double sampleRate)
{
  (void)sampleRate;
  auto c = std::make_unique<LSTMConfig>();
  auto parsed = parse_config_json(config);
  *c = parsed;
  return c;
}

// Register the config parser
namespace
{
static nam::ConfigParserHelper _register_LSTM("LSTM", nam::lstm::create_config);
}
