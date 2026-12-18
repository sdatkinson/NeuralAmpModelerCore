#include "activations.h"

#ifndef NAM_ACTIVATIONS_NEON
  #if defined(__aarch64__) || defined(_M_ARM64)
    #define NAM_ACTIVATIONS_NEON 1
  #else
    #define NAM_ACTIVATIONS_NEON 0
  #endif
#endif

#if NAM_ACTIVATIONS_NEON
  #if defined(_MSC_VER) && !defined(__clang__)
    #include <arm64_neon.h>
  #else
    #include <arm_neon.h>
  #endif
#endif

namespace
{

#if NAM_ACTIVATIONS_NEON
// High-accuracy NEON Estrin degree-6 exp(x) with Cody-Waite 2-part ln(2)
// range reduction. Valid for x in [-80, 80] (no overflow or subnormal risk),
// max error ~1.2e-7 (~1 ULP) across the entire range.
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kLn2Hi = 0.693145751953125f; // exact upper 16 mantissa bits
constexpr float kLn2Lo = 1.428606765330187e-6f;
constexpr float kExpC2 = 0.5f;
constexpr float kExpC3 = 1.6666667163372e-01f;
constexpr float kExpC4 = 4.1666667908430e-02f;
constexpr float kExpC5 = 8.3333337679505e-03f;
constexpr float kExpC6 = 1.3888889220953e-03f;
constexpr float kSigmoidClamp = 80.0f;
constexpr float kTanhClamp = 10.0f;

// 2-step Newton-Raphson reciprocal (accurate to full 23-24 bit float32 mantissa).
inline float32x4_t neon_recip(const float32x4_t d)
{
  float32x4_t r = vrecpeq_f32(d);
  r = vmulq_f32(r, vrecpsq_f32(d, r));
  r = vmulq_f32(r, vrecpsq_f32(d, r));
  return r;
}

// Evaluates exp(x) for 4 floats with x already clamped to [-80, 80].
inline float32x4_t neon_exp_clamped(const float32x4_t x)
{
  const float32x4_t log2e = vdupq_n_f32(kLog2E);
  const float32x4_t ln2_hi = vdupq_n_f32(kLn2Hi);
  const float32x4_t ln2_lo = vdupq_n_f32(kLn2Lo);
  const float32x4_t one = vdupq_n_f32(1.0f);
  const float32x4_t c2 = vdupq_n_f32(kExpC2);
  const float32x4_t c3 = vdupq_n_f32(kExpC3);
  const float32x4_t c4 = vdupq_n_f32(kExpC4);
  const float32x4_t c5 = vdupq_n_f32(kExpC5);
  const float32x4_t c6 = vdupq_n_f32(kExpC6);
  const int32x4_t bias = vdupq_n_s32(127);

  const float32x4_t k = vrndnq_f32(vmulq_f32(x, log2e));
  float32x4_t r = vfmsq_f32(x, k, ln2_hi);
  r = vfmsq_f32(r, k, ln2_lo);

  const float32x4_t r2 = vmulq_f32(r, r);
  const float32x4_t p01 = vaddq_f32(one, r);
  const float32x4_t p23 = vfmaq_f32(c2, c3, r);
  const float32x4_t p45 = vfmaq_f32(c4, c5, r);
  const float32x4_t p456 = vfmaq_f32(p45, c6, r2);
  const float32x4_t poly = vfmaq_f32(p01, r2, vfmaq_f32(p23, r2, p456));

  const int32x4_t ki = vcvtq_s32_f32(k);
  const float32x4_t scale = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(ki, bias), 23));
  return vmulq_f32(poly, scale);
}

struct NeonVecPair
{
  float32x4_t v0;
  float32x4_t v1;
};

// 2-way interleaved exp(x) for two 4-wide vectors (hides Cortex-A72 4-cycle FMA latency).
inline NeonVecPair neon_exp_clamped_x2(const float32x4_t x0, const float32x4_t x1)
{
  const float32x4_t log2e = vdupq_n_f32(kLog2E);
  const float32x4_t ln2_hi = vdupq_n_f32(kLn2Hi);
  const float32x4_t ln2_lo = vdupq_n_f32(kLn2Lo);
  const float32x4_t one = vdupq_n_f32(1.0f);
  const float32x4_t c2 = vdupq_n_f32(kExpC2);
  const float32x4_t c3 = vdupq_n_f32(kExpC3);
  const float32x4_t c4 = vdupq_n_f32(kExpC4);
  const float32x4_t c5 = vdupq_n_f32(kExpC5);
  const float32x4_t c6 = vdupq_n_f32(kExpC6);
  const int32x4_t bias = vdupq_n_s32(127);

  const float32x4_t k0 = vrndnq_f32(vmulq_f32(x0, log2e));
  const float32x4_t k1 = vrndnq_f32(vmulq_f32(x1, log2e));

  float32x4_t r0 = vfmsq_f32(x0, k0, ln2_hi);
  float32x4_t r1 = vfmsq_f32(x1, k1, ln2_hi);
  r0 = vfmsq_f32(r0, k0, ln2_lo);
  r1 = vfmsq_f32(r1, k1, ln2_lo);

  const float32x4_t r2_0 = vmulq_f32(r0, r0);
  const float32x4_t r2_1 = vmulq_f32(r1, r1);
  const float32x4_t p01_0 = vaddq_f32(one, r0);
  const float32x4_t p01_1 = vaddq_f32(one, r1);
  const float32x4_t p23_0 = vfmaq_f32(c2, c3, r0);
  const float32x4_t p23_1 = vfmaq_f32(c2, c3, r1);
  const float32x4_t p45_0 = vfmaq_f32(c4, c5, r0);
  const float32x4_t p45_1 = vfmaq_f32(c4, c5, r1);
  const float32x4_t p456_0 = vfmaq_f32(p45_0, c6, r2_0);
  const float32x4_t p456_1 = vfmaq_f32(p45_1, c6, r2_1);
  const float32x4_t poly0 = vfmaq_f32(p01_0, r2_0, vfmaq_f32(p23_0, r2_0, p456_0));
  const float32x4_t poly1 = vfmaq_f32(p01_1, r2_1, vfmaq_f32(p23_1, r2_1, p456_1));

  const int32x4_t ki0 = vcvtq_s32_f32(k0);
  const int32x4_t ki1 = vcvtq_s32_f32(k1);
  const float32x4_t s0 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(ki0, bias), 23));
  const float32x4_t s1 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(ki1, bias), 23));
  return {vmulq_f32(poly0, s0), vmulq_f32(poly1, s1)};
}

inline NeonVecPair neon_recip_x2(const float32x4_t d0, const float32x4_t d1)
{
  float32x4_t r0 = vrecpeq_f32(d0);
  float32x4_t r1 = vrecpeq_f32(d1);
  r0 = vmulq_f32(r0, vrecpsq_f32(d0, r0));
  r1 = vmulq_f32(r1, vrecpsq_f32(d1, r1));
  r0 = vmulq_f32(r0, vrecpsq_f32(d0, r0));
  r1 = vmulq_f32(r1, vrecpsq_f32(d1, r1));
  return {r0, r1};
}

inline float32x4_t neon_tanh_vec(const float32x4_t x)
{
  const float32x4_t one = vdupq_n_f32(1.0f);
  const float32x4_t ax = vminq_f32(vabsq_f32(x), vdupq_n_f32(kTanhClamp));
  const float32x4_t e = neon_exp_clamped(vnegq_f32(vaddq_f32(ax, ax)));
  const float32x4_t y = vmulq_f32(vsubq_f32(one, e), neon_recip(vaddq_f32(one, e)));
  const uint32x4_t sign_mask = vdupq_n_u32(0x80000000u);
  const uint32x4_t sign_bits = vandq_u32(vreinterpretq_u32_f32(x), sign_mask);
  return vreinterpretq_f32_u32(vorrq_u32(sign_bits, vreinterpretq_u32_f32(y)));
}

inline NeonVecPair neon_tanh_x2(const float32x4_t x0, const float32x4_t x1)
{
  const float32x4_t one = vdupq_n_f32(1.0f);
  const float32x4_t clamp = vdupq_n_f32(kTanhClamp);
  const float32x4_t ax0 = vminq_f32(vabsq_f32(x0), clamp);
  const float32x4_t ax1 = vminq_f32(vabsq_f32(x1), clamp);
  const NeonVecPair e = neon_exp_clamped_x2(vnegq_f32(vaddq_f32(ax0, ax0)), vnegq_f32(vaddq_f32(ax1, ax1)));
  const NeonVecPair inv = neon_recip_x2(vaddq_f32(one, e.v0), vaddq_f32(one, e.v1));
  const float32x4_t y0 = vmulq_f32(vsubq_f32(one, e.v0), inv.v0);
  const float32x4_t y1 = vmulq_f32(vsubq_f32(one, e.v1), inv.v1);
  const uint32x4_t sign_mask = vdupq_n_u32(0x80000000u);
  const uint32x4_t s0 = vandq_u32(vreinterpretq_u32_f32(x0), sign_mask);
  const uint32x4_t s1 = vandq_u32(vreinterpretq_u32_f32(x1), sign_mask);
  return {vreinterpretq_f32_u32(vorrq_u32(s0, vreinterpretq_u32_f32(y0))),
          vreinterpretq_f32_u32(vorrq_u32(s1, vreinterpretq_u32_f32(y1)))};
}

inline float32x4_t neon_sigmoid_vec(const float32x4_t x)
{
  const float32x4_t one = vdupq_n_f32(1.0f);
  const float32x4_t neg_x = vmaxq_f32(vdupq_n_f32(-kSigmoidClamp), vminq_f32(vdupq_n_f32(kSigmoidClamp), vnegq_f32(x)));
  const float32x4_t e = neon_exp_clamped(neg_x);
  return neon_recip(vaddq_f32(one, e));
}

inline NeonVecPair neon_sigmoid_x2(const float32x4_t x0, const float32x4_t x1)
{
  const float32x4_t one = vdupq_n_f32(1.0f);
  const float32x4_t lo = vdupq_n_f32(-kSigmoidClamp);
  const float32x4_t hi = vdupq_n_f32(kSigmoidClamp);
  const float32x4_t nx0 = vmaxq_f32(lo, vminq_f32(hi, vnegq_f32(x0)));
  const float32x4_t nx1 = vmaxq_f32(lo, vminq_f32(hi, vnegq_f32(x1)));
  const NeonVecPair e = neon_exp_clamped_x2(nx0, nx1);
  return neon_recip_x2(vaddq_f32(one, e.v0), vaddq_f32(one, e.v1));
}

inline float32x4_t neon_hardswish_vec(const float32x4_t x)
{
  const float32x4_t zero = vdupq_n_f32(0.0f);
  const float32x4_t three = vdupq_n_f32(3.0f);
  const float32x4_t six = vdupq_n_f32(6.0f);
  const float32x4_t inv_six = vdupq_n_f32(1.0f / 6.0f);
  const float32x4_t clamped = vminq_f32(vmaxq_f32(vaddq_f32(x, three), zero), six);
  return vmulq_f32(vmulq_f32(x, clamped), inv_six);
}

inline float32x4_t neon_softsign_vec(const float32x4_t x)
{
  const float32x4_t one = vdupq_n_f32(1.0f);
  return vmulq_f32(x, neon_recip(vaddq_f32(one, vabsq_f32(x))));
}

inline NeonVecPair neon_softsign_x2(const float32x4_t x0, const float32x4_t x1)
{
  const float32x4_t one = vdupq_n_f32(1.0f);
  const NeonVecPair inv = neon_recip_x2(vaddq_f32(one, vabsq_f32(x0)), vaddq_f32(one, vabsq_f32(x1)));
  return {vmulq_f32(x0, inv.v0), vmulq_f32(x1, inv.v1)};
}
#endif // NAM_ACTIVATIONS_NEON

} // namespace

void nam::activations::ActivationTanh::apply(float* data, long size)
{
  long pos = 0;
#if NAM_ACTIVATIONS_NEON
  for (; pos + 8 <= size; pos += 8)
  {
    const NeonVecPair y = neon_tanh_x2(vld1q_f32(data + pos), vld1q_f32(data + pos + 4));
    vst1q_f32(data + pos, y.v0);
    vst1q_f32(data + pos + 4, y.v1);
  }
  for (; pos + 4 <= size; pos += 4)
  {
    vst1q_f32(data + pos, neon_tanh_vec(vld1q_f32(data + pos)));
  }
#endif
  for (; pos < size; pos++)
  {
    data[pos] = std::tanh(data[pos]);
  }
}

void nam::activations::ActivationLeakyHardTanh::apply(float* data, long size)
{
  long pos = 0;
#if NAM_ACTIVATIONS_NEON
  const float32x4_t vmin = vdupq_n_f32(min_val);
  const float32x4_t vmax = vdupq_n_f32(max_val);
  const float32x4_t smin = vdupq_n_f32(min_slope);
  const float32x4_t smax = vdupq_n_f32(max_slope);
  for (; pos + 8 <= size; pos += 8)
  {
    const float32x4_t x0 = vld1q_f32(data + pos);
    const float32x4_t x1 = vld1q_f32(data + pos + 4);
    const float32x4_t lo0 = vfmaq_f32(vmin, vsubq_f32(x0, vmin), smin);
    const float32x4_t hi0 = vfmaq_f32(vmax, vsubq_f32(x0, vmax), smax);
    const float32x4_t lo1 = vfmaq_f32(vmin, vsubq_f32(x1, vmin), smin);
    const float32x4_t hi1 = vfmaq_f32(vmax, vsubq_f32(x1, vmax), smax);
    const float32x4_t r0 = vbslq_f32(vcltq_f32(x0, vmin), lo0, vbslq_f32(vcgtq_f32(x0, vmax), hi0, x0));
    const float32x4_t r1 = vbslq_f32(vcltq_f32(x1, vmin), lo1, vbslq_f32(vcgtq_f32(x1, vmax), hi1, x1));
    vst1q_f32(data + pos, r0);
    vst1q_f32(data + pos + 4, r1);
  }
  for (; pos + 4 <= size; pos += 4)
  {
    const float32x4_t x = vld1q_f32(data + pos);
    const float32x4_t lo = vfmaq_f32(vmin, vsubq_f32(x, vmin), smin);
    const float32x4_t hi = vfmaq_f32(vmax, vsubq_f32(x, vmax), smax);
    vst1q_f32(data + pos, vbslq_f32(vcltq_f32(x, vmin), lo, vbslq_f32(vcgtq_f32(x, vmax), hi, x)));
  }
#endif
  for (; pos < size; pos++)
  {
    data[pos] = leaky_hardtanh(data[pos], min_val, max_val, min_slope, max_slope);
  }
}

void nam::activations::ActivationPReLU::apply(float* data, long size)
{
  // Assume column-major (this is brittle)
  const std::size_t num_channels = negative_slopes.size();
#ifndef NDEBUG
  if (num_channels == 0 || (size > 0 && static_cast<std::size_t>(size) % num_channels != 0))
  {
    throw std::invalid_argument("PReLU.apply(*data, size) was given an array of size " + std::to_string(size)
                                + " but the activation has " + std::to_string(num_channels)
                                + " channels, which doesn't divide evenly.");
  }
#endif
  if (size <= 0 || num_channels == 0)
    return;
  if (num_channels == 1)
  {
    const float slope = negative_slopes[0];
    for (long pos = 0; pos < size; pos++)
    {
      data[pos] = leaky_relu(data[pos], slope);
    }
    return;
  }

  const float* slopes = negative_slopes.data();
  const long ch = static_cast<long>(num_channels);
#if NAM_ACTIVATIONS_NEON
  const float32x4_t zero = vdupq_n_f32(0.0f);
#endif
  long base = 0;
  for (; base + ch <= size; base += ch)
  {
    float* frame = data + base;
    long c = 0;
#if NAM_ACTIVATIONS_NEON
    for (; c + 4 <= ch; c += 4)
    {
      const float32x4_t v = vld1q_f32(frame + c);
      const float32x4_t s = vld1q_f32(slopes + c);
      vst1q_f32(frame + c, vbslq_f32(vcgtq_f32(v, zero), v, vmulq_f32(v, s)));
    }
#endif
    for (; c < ch; ++c)
    {
      frame[c] = leaky_relu(frame[c], slopes[c]);
    }
  }
  for (long c = 0; base + c < size; ++c)
  {
    data[base + c] = leaky_relu(data[base + c], slopes[c]);
  }
}

void nam::activations::ActivationPReLU::apply(Eigen::MatrixXf& matrix)
{
  // Matrix is organized as (channels, time_steps)
  const unsigned long actual_channels = static_cast<unsigned long>(matrix.rows());

  // Fail loudly if input has different channels than activation
#ifndef NDEBUG
  if (actual_channels != negative_slopes.size())
  {
    throw std::invalid_argument("PReLU: Received " + std::to_string(actual_channels)
                                + " channels, but activation has " + std::to_string(negative_slopes.size())
                                + " channels");
  }
#endif

  apply(matrix.data(), matrix.rows() * matrix.cols());
}

void nam::activations::ActivationSigmoid::apply(float* data, long size)
{
  long pos = 0;
#if NAM_ACTIVATIONS_NEON
  for (; pos + 8 <= size; pos += 8)
  {
    const NeonVecPair y = neon_sigmoid_x2(vld1q_f32(data + pos), vld1q_f32(data + pos + 4));
    vst1q_f32(data + pos, y.v0);
    vst1q_f32(data + pos + 4, y.v1);
  }
  for (; pos + 4 <= size; pos += 4)
  {
    vst1q_f32(data + pos, neon_sigmoid_vec(vld1q_f32(data + pos)));
  }
#endif
  for (; pos < size; pos++)
  {
    data[pos] = sigmoid(data[pos]);
  }
}

void nam::activations::ActivationSwish::apply(float* data, long size)
{
  long pos = 0;
#if NAM_ACTIVATIONS_NEON
  for (; pos + 8 <= size; pos += 8)
  {
    const float32x4_t x0 = vld1q_f32(data + pos);
    const float32x4_t x1 = vld1q_f32(data + pos + 4);
    const NeonVecPair s = neon_sigmoid_x2(x0, x1);
    vst1q_f32(data + pos, vmulq_f32(x0, s.v0));
    vst1q_f32(data + pos + 4, vmulq_f32(x1, s.v1));
  }
  for (; pos + 4 <= size; pos += 4)
  {
    const float32x4_t x = vld1q_f32(data + pos);
    vst1q_f32(data + pos, vmulq_f32(x, neon_sigmoid_vec(x)));
  }
#endif
  for (; pos < size; pos++)
  {
    data[pos] = swish(data[pos]);
  }
}

void nam::activations::ActivationHardSwish::apply(float* data, long size)
{
  long pos = 0;
#if NAM_ACTIVATIONS_NEON
  for (; pos + 8 <= size; pos += 8)
  {
    const float32x4_t x0 = vld1q_f32(data + pos);
    const float32x4_t x1 = vld1q_f32(data + pos + 4);
    vst1q_f32(data + pos, neon_hardswish_vec(x0));
    vst1q_f32(data + pos + 4, neon_hardswish_vec(x1));
  }
  for (; pos + 4 <= size; pos += 4)
  {
    vst1q_f32(data + pos, neon_hardswish_vec(vld1q_f32(data + pos)));
  }
#endif
  for (; pos < size; pos++)
  {
    data[pos] = hardswish(data[pos]);
  }
}

void nam::activations::ActivationSoftsign::apply(float* data, long size)
{
  long pos = 0;
#if NAM_ACTIVATIONS_NEON
  for (; pos + 8 <= size; pos += 8)
  {
    const NeonVecPair y = neon_softsign_x2(vld1q_f32(data + pos), vld1q_f32(data + pos + 4));
    vst1q_f32(data + pos, y.v0);
    vst1q_f32(data + pos + 4, y.v1);
  }
  for (; pos + 4 <= size; pos += 4)
  {
    vst1q_f32(data + pos, neon_softsign_vec(vld1q_f32(data + pos)));
  }
#endif
  for (; pos < size; pos++)
  {
    data[pos] = softsign(data[pos]);
  }
}

// Global singleton instances (statically allocated, never deleted)
static nam::activations::ActivationTanh _TANH;
static nam::activations::ActivationFastTanh _FAST_TANH;
static nam::activations::ActivationHardTanh _HARD_TANH;
static nam::activations::ActivationReLU _RELU;
static nam::activations::ActivationLeakyReLU _LEAKY_RELU(0.01); // FIXME does not parameterize LeakyReLU
static nam::activations::ActivationPReLU _PRELU(0.01); // Same as leaky ReLU by default
static nam::activations::ActivationSigmoid _SIGMOID;
static nam::activations::ActivationSwish _SWISH;
static nam::activations::ActivationHardSwish _HARD_SWISH;
static nam::activations::ActivationLeakyHardTanh _LEAKY_HARD_TANH;
static nam::activations::ActivationSoftsign _SOFTSIGN;

bool nam::activations::Activation::using_fast_tanh = false;

// Helper to create a non-owning shared_ptr (no-op deleter) for singletons
template <typename T>
nam::activations::Activation::Ptr make_singleton_ptr(T& singleton)
{
  return nam::activations::Activation::Ptr(&singleton, [](nam::activations::Activation*) {});
}

std::unordered_map<std::string, nam::activations::Activation::Ptr> nam::activations::Activation::_activations = {
  {"Tanh", make_singleton_ptr(_TANH)},
  {"Hardtanh", make_singleton_ptr(_HARD_TANH)},
  {"Fasttanh", make_singleton_ptr(_FAST_TANH)},
  {"ReLU", make_singleton_ptr(_RELU)},
  {"LeakyReLU", make_singleton_ptr(_LEAKY_RELU)},
  {"Sigmoid", make_singleton_ptr(_SIGMOID)},
  {"SiLU", make_singleton_ptr(_SWISH)},
  {"Hardswish", make_singleton_ptr(_HARD_SWISH)},
  {"LeakyHardtanh", make_singleton_ptr(_LEAKY_HARD_TANH)},
  {"PReLU", make_singleton_ptr(_PRELU)},
  {"Softsign", make_singleton_ptr(_SOFTSIGN)}};

// Variables to hold previous instances of activations when we replace them with fast or LUT implementations
nam::activations::Activation::Ptr tanh_bak = nullptr;
nam::activations::Activation::Ptr sigmoid_bak = nullptr;
nam::activations::Activation::Ptr silu_bak = nullptr;

nam::activations::Activation::Ptr nam::activations::Activation::get_activation(const std::string name)
{
  if (_activations.find(name) == _activations.end())
    return nullptr;

  return _activations[name];
}

// ActivationConfig implementation
nam::activations::ActivationConfig nam::activations::ActivationConfig::simple(ActivationType t)
{
  ActivationConfig config;
  config.type = t;
  return config;
}

nam::activations::ActivationConfig nam::activations::ActivationConfig::from_json(const nlohmann::json& j)
{
  ActivationConfig config;

  // Map from string to ActivationType
  static const std::unordered_map<std::string, ActivationType> type_map = {
    {"Tanh", ActivationType::Tanh},
    {"Hardtanh", ActivationType::Hardtanh},
    {"Fasttanh", ActivationType::Fasttanh},
    {"ReLU", ActivationType::ReLU},
    {"LeakyReLU", ActivationType::LeakyReLU},
    {"PReLU", ActivationType::PReLU},
    {"Sigmoid", ActivationType::Sigmoid},
    {"SiLU", ActivationType::SiLU},
    {"Hardswish", ActivationType::Hardswish},
    {"LeakyHardtanh", ActivationType::LeakyHardtanh},
    {"LeakyHardTanh", ActivationType::LeakyHardtanh}, // Support both casings
    {"Softsign", ActivationType::Softsign}};

  // If it's a string, simple lookup
  if (j.is_string())
  {
    std::string name = j.get<std::string>();
    auto it = type_map.find(name);
    if (it == type_map.end())
    {
      throw std::runtime_error("Unknown activation type: " + name);
    }
    config.type = it->second;
    return config;
  }

  // If it's an object, parse type and parameters
  if (j.is_object())
  {
    std::string type_str = j["type"].get<std::string>();
    auto it = type_map.find(type_str);
    if (it == type_map.end())
    {
      throw std::runtime_error("Unknown activation type: " + type_str);
    }
    config.type = it->second;

    // Parse optional parameters based on activation type
    if (config.type == ActivationType::PReLU)
    {
      if (j.find("negative_slope") != j.end())
      {
        config.negative_slope = j["negative_slope"].get<float>();
      }
      else if (j.find("negative_slopes") != j.end())
      {
        config.negative_slopes = j["negative_slopes"].get<std::vector<float>>();
      }
    }
    else if (config.type == ActivationType::LeakyReLU)
    {
      config.negative_slope = j.value("negative_slope", 0.01f);
    }
    else if (config.type == ActivationType::LeakyHardtanh)
    {
      config.min_val = j.value("min_val", -1.0f);
      config.max_val = j.value("max_val", 1.0f);
      config.min_slope = j.value("min_slope", 0.01f);
      config.max_slope = j.value("max_slope", 0.01f);
    }

    return config;
  }

  throw std::runtime_error("Invalid activation config: expected string or object");
}

nam::activations::Activation::Ptr nam::activations::Activation::get_activation(const ActivationConfig& config)
{
  switch (config.type)
  {
    case ActivationType::Tanh: return _activations["Tanh"];
    case ActivationType::Hardtanh: return _activations["Hardtanh"];
    case ActivationType::Fasttanh: return _activations["Fasttanh"];
    case ActivationType::ReLU: return _activations["ReLU"];
    case ActivationType::Sigmoid: return _activations["Sigmoid"];
    case ActivationType::SiLU: return _activations["SiLU"];
    case ActivationType::Hardswish: return _activations["Hardswish"];
    case ActivationType::LeakyReLU:
      if (config.negative_slope.has_value())
      {
        return std::make_shared<ActivationLeakyReLU>(config.negative_slope.value());
      }
      return _activations["LeakyReLU"];
    case ActivationType::PReLU:
      if (config.negative_slopes.has_value())
      {
        return std::make_shared<ActivationPReLU>(config.negative_slopes.value());
      }
      else if (config.negative_slope.has_value())
      {
        return std::make_shared<ActivationPReLU>(config.negative_slope.value());
      }
      return std::make_shared<ActivationPReLU>(0.01f);
    case ActivationType::LeakyHardtanh:
      return std::make_shared<ActivationLeakyHardTanh>(config.min_val.value_or(-1.0f), config.max_val.value_or(1.0f),
                                                       config.min_slope.value_or(0.01f),
                                                       config.max_slope.value_or(0.01f));
    case ActivationType::Softsign: return _activations["Softsign"];
    default: return nullptr;
  }
}

void nam::activations::Activation::enable_fast_tanh()
{
  nam::activations::Activation::using_fast_tanh = true;

  if (_activations["Tanh"] != _activations["Fasttanh"])
  {
    tanh_bak = _activations["Tanh"];
    _activations["Tanh"] = _activations["Fasttanh"];
  }
}

void nam::activations::Activation::disable_fast_tanh()
{
  nam::activations::Activation::using_fast_tanh = false;

  if (_activations["Tanh"] == _activations["Fasttanh"])
  {
    _activations["Tanh"] = tanh_bak;
  }
}

void nam::activations::Activation::enable_lut(std::string function_name, float min, float max, std::size_t n_points)
{
  std::function<float(float)> fn;
  if (function_name == "Tanh")
  {
    fn = [](float x) { return std::tanh(x); };
    tanh_bak = _activations["Tanh"];
  }
  else if (function_name == "Sigmoid")
  {
    fn = sigmoid;
    sigmoid_bak = _activations["Sigmoid"];
  }
  else if (function_name == "SiLU")
  {
    fn = swish;
    silu_bak = _activations["SiLU"];
  }
  else
  {
    throw std::runtime_error("Tried to enable LUT for a function other than Tanh, Sigmoid, or SiLU");
  }
  _activations[function_name] = std::make_shared<FastLUTActivation>(min, max, n_points, fn);
}

void nam::activations::Activation::disable_lut(std::string function_name)
{
  if (function_name == "Tanh")
  {
    _activations["Tanh"] = tanh_bak;
  }
  else if (function_name == "Sigmoid")
  {
    _activations["Sigmoid"] = sigmoid_bak;
  }
  else if (function_name == "SiLU")
  {
    _activations["SiLU"] = silu_bak;
  }
  else
  {
    throw std::runtime_error("Tried to disable LUT for a function other than Tanh, Sigmoid, or SiLU");
  }
}
