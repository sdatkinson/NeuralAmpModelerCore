#pragma once

#include <algorithm>
#include <cassert>
#include <cmath> // expf
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <Eigen/Dense>
#include "activations.h"
#include "compiler.h"

#ifndef NAM_GATING_NEON
  #if defined(__aarch64__) || defined(_M_ARM64)
    #define NAM_GATING_NEON 1
  #else
    #define NAM_GATING_NEON 0
  #endif
#endif

#if NAM_GATING_NEON
  #if defined(_MSC_VER) && !defined(__clang__)
    #include <arm64_neon.h>
  #else
    #include <arm_neon.h>
  #endif
#endif

namespace nam
{
namespace gating_activations
{

namespace detail
{
constexpr int kMaxChunkFrames = 64;
// Keep each chunk scratch plane <= 1 KiB (256 floats) so input, gate, and
// pre-activation planes stay hot in L1D without 2-way set conflicts on
// embedded ARM cores (e.g. Cortex-A72 32 KiB 2-way L1D).
constexpr int kTargetChunkElements = 256;

inline int compute_chunk_frames(const int num_channels)
{
  const int by_budget = kTargetChunkElements / num_channels;
  return std::max(1, std::min(kMaxChunkFrames, by_budget));
}

inline void copy_floats(float* NAM_RESTRICT dst, const float* NAM_RESTRICT src, const int n)
{
  int i = 0;
#if NAM_GATING_NEON
  for (; i + 8 <= n; i += 8)
  {
    vst1q_f32(dst + i, vld1q_f32(src + i));
    vst1q_f32(dst + i + 4, vld1q_f32(src + i + 4));
  }
  for (; i + 4 <= n; i += 4)
    vst1q_f32(dst + i, vld1q_f32(src + i));
#endif
  for (; i < n; ++i)
    dst[i] = src[i];
}

inline void copy_floats_x2(float* NAM_RESTRICT dst0, float* NAM_RESTRICT dst1, const float* NAM_RESTRICT src,
                           const int n)
{
  int i = 0;
#if NAM_GATING_NEON
  for (; i + 4 <= n; i += 4)
  {
    const float32x4_t v = vld1q_f32(src + i);
    vst1q_f32(dst0 + i, v);
    vst1q_f32(dst1 + i, v);
  }
#endif
  for (; i < n; ++i)
  {
    const float v = src[i];
    dst0[i] = v;
    dst1[i] = v;
  }
}

inline void mul_floats(float* NAM_RESTRICT dst, const float* NAM_RESTRICT a, const float* NAM_RESTRICT b, const int n)
{
  int i = 0;
#if NAM_GATING_NEON
  for (; i + 8 <= n; i += 8)
  {
    vst1q_f32(dst + i, vmulq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    vst1q_f32(dst + i + 4, vmulq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4)));
  }
  for (; i + 4 <= n; i += 4)
    vst1q_f32(dst + i, vmulq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
#endif
  for (; i < n; ++i)
    dst[i] = a[i] * b[i];
}

inline void blend_floats(float* NAM_RESTRICT dst, const float* NAM_RESTRICT alpha, const float* NAM_RESTRICT act,
                         const float* NAM_RESTRICT pre, const int n)
{
  int i = 0;
#if NAM_GATING_NEON
  const float32x4_t one = vdupq_n_f32(1.0f);
  for (; i + 4 <= n; i += 4)
  {
    const float32x4_t a = vld1q_f32(alpha + i);
    const float32x4_t x = vld1q_f32(act + i);
    const float32x4_t p = vld1q_f32(pre + i);
    const float32x4_t out = vaddq_f32(vmulq_f32(a, x), vmulq_f32(vsubq_f32(one, a), p));
    vst1q_f32(dst + i, out);
  }
#endif
  for (; i < n; ++i)
  {
    const float a = alpha[i];
    dst[i] = a * act[i] + (1.0f - a) * pre[i];
  }
}

inline void blend_floats_inplace(float* NAM_RESTRICT dst_and_pre, const float* NAM_RESTRICT alpha,
                                 const float* NAM_RESTRICT act, const int n)
{
  int i = 0;
#if NAM_GATING_NEON
  const float32x4_t one = vdupq_n_f32(1.0f);
  for (; i + 4 <= n; i += 4)
  {
    const float32x4_t a = vld1q_f32(alpha + i);
    const float32x4_t x = vld1q_f32(act + i);
    const float32x4_t p = vld1q_f32(dst_and_pre + i);
    const float32x4_t out = vaddq_f32(vmulq_f32(a, x), vmulq_f32(vsubq_f32(one, a), p));
    vst1q_f32(dst_and_pre + i, out);
  }
#endif
  for (; i < n; ++i)
  {
    const float a = alpha[i];
    dst_and_pre[i] = a * act[i] + (1.0f - a) * dst_and_pre[i];
  }
}

inline bool ranges_disjoint(const float* a, const size_t a_len, const float* b, const size_t b_len)
{
  const auto a_start = reinterpret_cast<std::uintptr_t>(a);
  const auto a_end = a_start + a_len * sizeof(float);
  const auto b_start = reinterpret_cast<std::uintptr_t>(b);
  const auto b_end = b_start + b_len * sizeof(float);
  return (a_end <= b_start) || (b_end <= a_start);
}
} // namespace detail

// Default linear activation (identity function)
class IdentityActivation : public nam::activations::Activation
{
public:
  IdentityActivation() = default;
  ~IdentityActivation() = default;
  // Inherit the default apply methods which do nothing (linear/identity)
};

class GatingActivation
{
public:
  /**
   * Constructor for GatingActivation
   * @param input_act Activation function for input channels
   * @param gating_act Activation function for gating channels
   * @param input_channels Number of input channels (default: 1)
   * @param gating_channels Number of gating channels (default: 1)
   */
  GatingActivation(activations::Activation::Ptr input_act, activations::Activation::Ptr gating_act,
                   int input_channels = 1)
  : input_activation(input_act)
  , gating_activation(gating_act)
  , num_channels(input_channels)
  , chunk_frames(input_channels > 0 ? detail::compute_chunk_frames(input_channels) : 1)
  , input_buffer()
  , gating_buffer()
  {
    if (num_channels <= 0)
    {
      throw std::invalid_argument("GatingActivation: number of input channels must be positive");
    }
    // Pre-allocate chunked scratch buffers so apply() batches activations across
    // frames without per-call heap allocations.
    input_buffer.resize(num_channels, chunk_frames);
    gating_buffer.resize(num_channels, chunk_frames);
  }

  ~GatingActivation() = default;

  /**
   * Apply gating activation to input matrix
   * @param input Input matrix with shape (input_channels + gating_channels) x num_samples
   * @param output Output matrix with shape input_channels x num_samples
   */
  template <typename InputDerived, typename OutputDerived>
  void apply(const Eigen::MatrixBase<InputDerived>& input, Eigen::MatrixBase<OutputDerived>& output)
  {
    // Validate input dimensions (assert for real-time performance)
    assert(input.rows() == 2 * num_channels);
    assert(output.rows() == num_channels);
    assert(output.cols() == input.cols());

    const int num_samples = static_cast<int>(input.cols());
    if (num_samples <= 0)
      return;

    constexpr bool kDirectAccess = (InputDerived::Flags & Eigen::DirectAccessBit) != 0
                                   && (OutputDerived::Flags & Eigen::DirectAccessBit) != 0
                                   && !InputDerived::IsRowMajor
                                   && !OutputDerived::IsRowMajor
                                   && InputDerived::InnerStrideAtCompileTime == 1
                                   && OutputDerived::InnerStrideAtCompileTime == 1
                                   && std::is_same<typename InputDerived::Scalar, float>::value
                                   && std::is_same<typename OutputDerived::Scalar, float>::value;

    float* NAM_RESTRICT in_buf = input_buffer.data();
    float* NAM_RESTRICT gate_buf = gating_buffer.data();

    if constexpr (kDirectAccess)
    {
      // Note: input and output may alias in-place (e.g. WaveNet _z.topRows(bottleneck)),
      // so do not mark input_ptr/output_ptr restrict. Reading the full chunk into private
      // scratch buffers before writing output keeps aliased calls safe.
      const float* input_ptr = input.derived().data();
      const int input_stride = static_cast<int>(input.outerStride());
      float* output_ptr = output.derived().data();
      const int output_stride = static_cast<int>(output.outerStride());

      for (int f0 = 0; f0 < num_samples; f0 += chunk_frames)
      {
        const int chunk = std::min(chunk_frames, num_samples - f0);
        const int total = num_channels * chunk;

        for (int f = 0; f < chunk; ++f)
        {
          const float* in_col = input_ptr + static_cast<size_t>(f0 + f) * static_cast<size_t>(input_stride);
          const size_t dst_off = static_cast<size_t>(f) * static_cast<size_t>(num_channels);
          detail::copy_floats(in_buf + dst_off, in_col, num_channels);
          detail::copy_floats(gate_buf + dst_off, in_col + num_channels, num_channels);
        }

        input_activation->apply(in_buf, static_cast<long>(total));
        gating_activation->apply(gate_buf, static_cast<long>(total));

        if (output_stride == num_channels)
        {
          float* out_chunk = output_ptr + static_cast<size_t>(f0) * static_cast<size_t>(output_stride);
          detail::mul_floats(out_chunk, in_buf, gate_buf, total);
        }
        else
        {
          for (int f = 0; f < chunk; ++f)
          {
            float* out_col = output_ptr + static_cast<size_t>(f0 + f) * static_cast<size_t>(output_stride);
            const size_t src_off = static_cast<size_t>(f) * static_cast<size_t>(num_channels);
            detail::mul_floats(out_col, in_buf + src_off, gate_buf + src_off, num_channels);
          }
        }
      }
    }
    else
    {
      for (int f0 = 0; f0 < num_samples; f0 += chunk_frames)
      {
        const int chunk = std::min(chunk_frames, num_samples - f0);
        const long total = static_cast<long>(num_channels) * static_cast<long>(chunk);

        input_buffer.leftCols(chunk) = input.block(0, f0, num_channels, chunk);
        gating_buffer.leftCols(chunk) = input.block(num_channels, f0, num_channels, chunk);

        input_activation->apply(in_buf, total);
        gating_activation->apply(gate_buf, total);

        output.block(0, f0, num_channels, chunk) =
          input_buffer.leftCols(chunk).array() * gating_buffer.leftCols(chunk).array();
      }
    }
  }

  /**
   * Get the total number of input channels required
   */
  int get_input_channels() const { return 2 * num_channels; }

  /**
   * Get the number of output channels
   */
  int get_output_channels() const { return num_channels; }

private:
  activations::Activation::Ptr input_activation;
  activations::Activation::Ptr gating_activation;
  int num_channels;
  int chunk_frames;
  Eigen::MatrixXf input_buffer;
  Eigen::MatrixXf gating_buffer;
};

class BlendingActivation
{
public:
  /**
   * Constructor for BlendingActivation
   * @param input_act Activation function for input channels
   * @param blend_act Activation function for blending channels
   * @param input_channels Number of input channels
   */
  BlendingActivation(activations::Activation::Ptr input_act, activations::Activation::Ptr blend_act,
                     int input_channels = 1)
  : input_activation(input_act)
  , blending_activation(blend_act)
  , num_channels(input_channels)
  , chunk_frames(input_channels > 0 ? detail::compute_chunk_frames(input_channels) : 1)
  , pre_activation_buffer()
  , input_buffer()
  , blend_buffer()
  {
    assert(num_channels > 0);

    // Pre-allocate chunked scratch buffers so apply() batches activations across
    // frames without per-call heap allocations.
    pre_activation_buffer.resize(num_channels, chunk_frames);
    input_buffer.resize(num_channels, chunk_frames);
    blend_buffer.resize(num_channels, chunk_frames);
  }

  ~BlendingActivation() = default;

  /**
   * Apply blending activation to input matrix
   * @param input Input matrix with shape (input_channels + blend_channels) x num_samples
   * @param output Output matrix with shape input_channels x num_samples
   */
  template <typename InputDerived, typename OutputDerived>
  void apply(const Eigen::MatrixBase<InputDerived>& input, Eigen::MatrixBase<OutputDerived>& output)
  {
    // Validate input dimensions (assert for real-time performance)
    assert(input.rows() == num_channels * 2);
    assert(output.rows() == num_channels);
    assert(output.cols() == input.cols());

    const int num_samples = static_cast<int>(input.cols());
    if (num_samples <= 0)
      return;

    constexpr bool kDirectAccess = (InputDerived::Flags & Eigen::DirectAccessBit) != 0
                                   && (OutputDerived::Flags & Eigen::DirectAccessBit) != 0
                                   && !InputDerived::IsRowMajor
                                   && !OutputDerived::IsRowMajor
                                   && InputDerived::InnerStrideAtCompileTime == 1
                                   && OutputDerived::InnerStrideAtCompileTime == 1
                                   && std::is_same<typename InputDerived::Scalar, float>::value
                                   && std::is_same<typename OutputDerived::Scalar, float>::value;

    float* NAM_RESTRICT pre_buf = pre_activation_buffer.data();
    float* NAM_RESTRICT in_buf = input_buffer.data();
    float* NAM_RESTRICT blend_buf = blend_buffer.data();

    if constexpr (kDirectAccess)
    {
      // Note: input and output may alias in-place (e.g. WaveNet _z.topRows(bottleneck)),
      // so do not mark input_ptr/output_ptr restrict. Reading the full chunk into private
      // scratch buffers before writing output keeps aliased calls safe.
      const float* input_ptr = input.derived().data();
      const int input_stride = static_cast<int>(input.outerStride());
      float* output_ptr = output.derived().data();
      const int output_stride = static_cast<int>(output.outerStride());

      // When output is identical to input's top rows (WaveNet in-place pattern) or
      // completely disjoint from input, pre-activation values stay intact in `input`
      // until each element is blended directly into `output`, avoiding a third scratch
      // buffer copy. Any partial shifted overlap falls back to `pre_activation_buffer`.
      const size_t in_span = static_cast<size_t>(num_samples - 1) * static_cast<size_t>(input_stride)
                             + static_cast<size_t>(2 * num_channels);
      const size_t out_span = static_cast<size_t>(num_samples - 1) * static_cast<size_t>(output_stride)
                              + static_cast<size_t>(num_channels);
      const bool exact_inplace = (output_ptr == input_ptr) && (output_stride == input_stride);
      const bool disjoint = detail::ranges_disjoint(input_ptr, in_span, output_ptr, out_span);

      for (int f0 = 0; f0 < num_samples; f0 += chunk_frames)
      {
        const int chunk = std::min(chunk_frames, num_samples - f0);
        const int total = num_channels * chunk;

        if (exact_inplace || disjoint)
        {
          for (int f = 0; f < chunk; ++f)
          {
            const float* in_col = input_ptr + static_cast<size_t>(f0 + f) * static_cast<size_t>(input_stride);
            const size_t dst_off = static_cast<size_t>(f) * static_cast<size_t>(num_channels);
            detail::copy_floats(in_buf + dst_off, in_col, num_channels);
            detail::copy_floats(blend_buf + dst_off, in_col + num_channels, num_channels);
          }

          input_activation->apply(in_buf, static_cast<long>(total));
          blending_activation->apply(blend_buf, static_cast<long>(total));

          if (exact_inplace)
          {
            for (int f = 0; f < chunk; ++f)
            {
              float* col = output_ptr + static_cast<size_t>(f0 + f) * static_cast<size_t>(output_stride);
              const size_t src_off = static_cast<size_t>(f) * static_cast<size_t>(num_channels);
              detail::blend_floats_inplace(col, blend_buf + src_off, in_buf + src_off, num_channels);
            }
          }
          else
          {
            for (int f = 0; f < chunk; ++f)
            {
              const float* pre_col = input_ptr + static_cast<size_t>(f0 + f) * static_cast<size_t>(input_stride);
              float* out_col = output_ptr + static_cast<size_t>(f0 + f) * static_cast<size_t>(output_stride);
              const size_t src_off = static_cast<size_t>(f) * static_cast<size_t>(num_channels);
              detail::blend_floats(out_col, blend_buf + src_off, in_buf + src_off, pre_col, num_channels);
            }
          }
        }
        else
        {
          for (int f = 0; f < chunk; ++f)
          {
            const float* in_col = input_ptr + static_cast<size_t>(f0 + f) * static_cast<size_t>(input_stride);
            const size_t dst_off = static_cast<size_t>(f) * static_cast<size_t>(num_channels);
            detail::copy_floats_x2(pre_buf + dst_off, in_buf + dst_off, in_col, num_channels);
            detail::copy_floats(blend_buf + dst_off, in_col + num_channels, num_channels);
          }

          input_activation->apply(in_buf, static_cast<long>(total));
          blending_activation->apply(blend_buf, static_cast<long>(total));

          for (int f = 0; f < chunk; ++f)
          {
            float* out_col = output_ptr + static_cast<size_t>(f0 + f) * static_cast<size_t>(output_stride);
            const size_t src_off = static_cast<size_t>(f) * static_cast<size_t>(num_channels);
            detail::blend_floats(out_col, blend_buf + src_off, in_buf + src_off, pre_buf + src_off, num_channels);
          }
        }
      }
    }
    else
    {
      for (int f0 = 0; f0 < num_samples; f0 += chunk_frames)
      {
        const int chunk = std::min(chunk_frames, num_samples - f0);
        const long total = static_cast<long>(num_channels) * static_cast<long>(chunk);

        pre_activation_buffer.leftCols(chunk) = input.block(0, f0, num_channels, chunk);
        input_buffer.leftCols(chunk) = pre_activation_buffer.leftCols(chunk);
        blend_buffer.leftCols(chunk) = input.block(num_channels, f0, num_channels, chunk);

        input_activation->apply(in_buf, total);
        blending_activation->apply(blend_buf, total);

        output.block(0, f0, num_channels, chunk) =
          blend_buffer.leftCols(chunk).array() * input_buffer.leftCols(chunk).array()
          + (1.0f - blend_buffer.leftCols(chunk).array()) * pre_activation_buffer.leftCols(chunk).array();
      }
    }
  }

  /**
   * Get the total number of input channels required
   */
  int get_input_channels() const { return 2 * num_channels; }

  /**
   * Get the number of output channels
   */
  int get_output_channels() const { return num_channels; }

private:
  activations::Activation::Ptr input_activation;
  activations::Activation::Ptr blending_activation;
  int num_channels;
  int chunk_frames;
  Eigen::MatrixXf pre_activation_buffer;
  Eigen::MatrixXf input_buffer;
  Eigen::MatrixXf blend_buffer;
};


}; // namespace gating_activations
}; // namespace nam
