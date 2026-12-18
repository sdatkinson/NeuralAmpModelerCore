#include "conv1d.h"
#include "compiler.h"
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <stdexcept>

#ifndef NAM_CONV1D_NEON
  #if defined(__aarch64__) || defined(_M_ARM64)
    #define NAM_CONV1D_NEON 1
  #else
    #define NAM_CONV1D_NEON 0
  #endif
#endif

#if NAM_CONV1D_NEON
  #if defined(_MSC_VER) && !defined(__clang__)
    #include <arm64_neon.h>
  #else
    #include <arm_neon.h>
  #endif
#endif

#if NAM_CONV1D_NEON
namespace
{

constexpr int kNeonMaxTapChunk = 32;

// Fused depthwise Conv1D pass over a chunk of kernel taps (all taps in one pass
// for kernel_size <= 32). First chunk seeds with bias (or zero), subsequent chunks
// accumulate into out_ptr.
void conv1d_depthwise_neon(const float* const* in_ptrs, const float* const* w_ptrs, const float* bias_ptr,
                           float* NAM_RESTRICT out_ptr, const int channels, const int num_frames, const int num_taps,
                           const bool first_chunk)
{
  const bool has_bias = first_chunk && (bias_ptr != nullptr);
  int f0 = 0;
  for (; f0 + 4 <= num_frames; f0 += 4)
  {
    float* o0 = out_ptr + static_cast<size_t>(f0) * channels;
    float* o1 = o0 + channels;
    float* o2 = o1 + channels;
    float* o3 = o2 + channels;

    int c = 0;
    for (; c + 4 <= channels; c += 4)
    {
      float32x4_t a0, a1, a2, a3;
      if (first_chunk)
      {
        const float32x4_t init = has_bias ? vld1q_f32(bias_ptr + c) : vdupq_n_f32(0.0f);
        a0 = init;
        a1 = init;
        a2 = init;
        a3 = init;
      }
      else
      {
        a0 = vld1q_f32(o0 + c);
        a1 = vld1q_f32(o1 + c);
        a2 = vld1q_f32(o2 + c);
        a3 = vld1q_f32(o3 + c);
      }

      for (int k = 0; k < num_taps; ++k)
      {
        const float32x4_t w = vld1q_f32(w_ptrs[k] + c);
        const float* inp = in_ptrs[k] + static_cast<size_t>(f0) * channels + c;
        a0 = vfmaq_f32(a0, w, vld1q_f32(inp));
        a1 = vfmaq_f32(a1, w, vld1q_f32(inp + channels));
        a2 = vfmaq_f32(a2, w, vld1q_f32(inp + 2 * channels));
        a3 = vfmaq_f32(a3, w, vld1q_f32(inp + 3 * channels));
      }

      vst1q_f32(o0 + c, a0);
      vst1q_f32(o1 + c, a1);
      vst1q_f32(o2 + c, a2);
      vst1q_f32(o3 + c, a3);
    }

    for (; c < channels; ++c)
    {
      float a0, a1, a2, a3;
      if (first_chunk)
      {
        const float init = has_bias ? bias_ptr[c] : 0.0f;
        a0 = init;
        a1 = init;
        a2 = init;
        a3 = init;
      }
      else
      {
        a0 = o0[c];
        a1 = o1[c];
        a2 = o2[c];
        a3 = o3[c];
      }
      for (int k = 0; k < num_taps; ++k)
      {
        const float w = w_ptrs[k][c];
        const float* inp = in_ptrs[k] + static_cast<size_t>(f0) * channels + c;
        a0 += w * inp[0];
        a1 += w * inp[channels];
        a2 += w * inp[2 * channels];
        a3 += w * inp[3 * channels];
      }
      o0[c] = a0;
      o1[c] = a1;
      o2[c] = a2;
      o3[c] = a3;
    }
  }

  for (; f0 < num_frames; ++f0)
  {
    float* of = out_ptr + static_cast<size_t>(f0) * channels;
    int c = 0;
    for (; c + 4 <= channels; c += 4)
    {
      float32x4_t a = first_chunk ? (has_bias ? vld1q_f32(bias_ptr + c) : vdupq_n_f32(0.0f)) : vld1q_f32(of + c);
      for (int k = 0; k < num_taps; ++k)
      {
        const float32x4_t w = vld1q_f32(w_ptrs[k] + c);
        const float* inp = in_ptrs[k] + static_cast<size_t>(f0) * channels + c;
        a = vfmaq_f32(a, w, vld1q_f32(inp));
      }
      vst1q_f32(of + c, a);
    }
    for (; c < channels; ++c)
    {
      float a = first_chunk ? (has_bias ? bias_ptr[c] : 0.0f) : of[c];
      for (int k = 0; k < num_taps; ++k)
        a += w_ptrs[k][c] * in_ptrs[k][static_cast<size_t>(f0) * channels + c];
      of[c] = a;
    }
  }
}

// 16 output channels x 4 frames NEON register-blocked microkernel across all taps.
inline void conv1d_strip16_4f_neon(const float* const* in_ptrs, const float* const* w_ptrs, const float* bias_ptr,
                                   float* NAM_RESTRICT out_ptr, const int out_ch, const int in_ch, const int o0,
                                   const int i_base, const int in_per_group, const int f0, const int num_taps,
                                   const bool first_chunk)
{
  float* out0 = out_ptr + static_cast<size_t>(f0) * out_ch + o0;
  float* out1 = out0 + out_ch;
  float* out2 = out1 + out_ch;
  float* out3 = out2 + out_ch;

  float32x4_t a00, a01, a02, a03;
  float32x4_t a10, a11, a12, a13;
  float32x4_t a20, a21, a22, a23;
  float32x4_t a30, a31, a32, a33;

  if (first_chunk)
  {
    const bool has_bias = (bias_ptr != nullptr);
    const float32x4_t b0 = has_bias ? vld1q_f32(bias_ptr + o0) : vdupq_n_f32(0.0f);
    const float32x4_t b1 = has_bias ? vld1q_f32(bias_ptr + o0 + 4) : vdupq_n_f32(0.0f);
    const float32x4_t b2 = has_bias ? vld1q_f32(bias_ptr + o0 + 8) : vdupq_n_f32(0.0f);
    const float32x4_t b3 = has_bias ? vld1q_f32(bias_ptr + o0 + 12) : vdupq_n_f32(0.0f);
    a00 = a10 = a20 = a30 = b0;
    a01 = a11 = a21 = a31 = b1;
    a02 = a12 = a22 = a32 = b2;
    a03 = a13 = a23 = a33 = b3;
  }
  else
  {
    a00 = vld1q_f32(out0);
    a01 = vld1q_f32(out0 + 4);
    a02 = vld1q_f32(out0 + 8);
    a03 = vld1q_f32(out0 + 12);
    a10 = vld1q_f32(out1);
    a11 = vld1q_f32(out1 + 4);
    a12 = vld1q_f32(out1 + 8);
    a13 = vld1q_f32(out1 + 12);
    a20 = vld1q_f32(out2);
    a21 = vld1q_f32(out2 + 4);
    a22 = vld1q_f32(out2 + 8);
    a23 = vld1q_f32(out2 + 12);
    a30 = vld1q_f32(out3);
    a31 = vld1q_f32(out3 + 4);
    a32 = vld1q_f32(out3 + 8);
    a33 = vld1q_f32(out3 + 12);
  }

  for (int k = 0; k < num_taps; ++k)
  {
    const float* wk = w_ptrs[k] + static_cast<size_t>(i_base) * out_ch + o0;
    const float* x0 = in_ptrs[k] + static_cast<size_t>(f0) * in_ch + i_base;
    const float* x1 = x0 + in_ch;
    const float* x2 = x1 + in_ch;
    const float* x3 = x2 + in_ch;

    int j = 0;
    for (; j + 4 <= in_per_group; j += 4)
    {
      const float32x4_t xv0 = vld1q_f32(x0 + j);
      const float32x4_t xv1 = vld1q_f32(x1 + j);
      const float32x4_t xv2 = vld1q_f32(x2 + j);
      const float32x4_t xv3 = vld1q_f32(x3 + j);

      const float* wj = wk + static_cast<size_t>(j) * out_ch;
#define NAM_CONV1D_MAC16_LANE(LANE)                                     \
  do                                                                    \
  {                                                                     \
    const float32x4_t w0 = vld1q_f32(wj);                               \
    const float32x4_t w1 = vld1q_f32(wj + 4);                           \
    const float32x4_t w2 = vld1q_f32(wj + 8);                           \
    const float32x4_t w3 = vld1q_f32(wj + 12);                          \
    a00 = vfmaq_laneq_f32(a00, w0, xv0, LANE);                          \
    a01 = vfmaq_laneq_f32(a01, w1, xv0, LANE);                          \
    a02 = vfmaq_laneq_f32(a02, w2, xv0, LANE);                          \
    a03 = vfmaq_laneq_f32(a03, w3, xv0, LANE);                          \
    a10 = vfmaq_laneq_f32(a10, w0, xv1, LANE);                          \
    a11 = vfmaq_laneq_f32(a11, w1, xv1, LANE);                          \
    a12 = vfmaq_laneq_f32(a12, w2, xv1, LANE);                          \
    a13 = vfmaq_laneq_f32(a13, w3, xv1, LANE);                          \
    a20 = vfmaq_laneq_f32(a20, w0, xv2, LANE);                          \
    a21 = vfmaq_laneq_f32(a21, w1, xv2, LANE);                          \
    a22 = vfmaq_laneq_f32(a22, w2, xv2, LANE);                          \
    a23 = vfmaq_laneq_f32(a23, w3, xv2, LANE);                          \
    a30 = vfmaq_laneq_f32(a30, w0, xv3, LANE);                          \
    a31 = vfmaq_laneq_f32(a31, w1, xv3, LANE);                          \
    a32 = vfmaq_laneq_f32(a32, w2, xv3, LANE);                          \
    a33 = vfmaq_laneq_f32(a33, w3, xv3, LANE);                          \
    wj += out_ch;                                                       \
  } while (0)
      NAM_CONV1D_MAC16_LANE(0);
      NAM_CONV1D_MAC16_LANE(1);
      NAM_CONV1D_MAC16_LANE(2);
      NAM_CONV1D_MAC16_LANE(3);
#undef NAM_CONV1D_MAC16_LANE
    }
    for (; j < in_per_group; ++j)
    {
      const float* wj = wk + static_cast<size_t>(j) * out_ch;
      const float32x4_t w0 = vld1q_f32(wj);
      const float32x4_t w1 = vld1q_f32(wj + 4);
      const float32x4_t w2 = vld1q_f32(wj + 8);
      const float32x4_t w3 = vld1q_f32(wj + 12);
      const float s0 = x0[j], s1 = x1[j], s2 = x2[j], s3 = x3[j];
      a00 = vfmaq_n_f32(a00, w0, s0);
      a01 = vfmaq_n_f32(a01, w1, s0);
      a02 = vfmaq_n_f32(a02, w2, s0);
      a03 = vfmaq_n_f32(a03, w3, s0);
      a10 = vfmaq_n_f32(a10, w0, s1);
      a11 = vfmaq_n_f32(a11, w1, s1);
      a12 = vfmaq_n_f32(a12, w2, s1);
      a13 = vfmaq_n_f32(a13, w3, s1);
      a20 = vfmaq_n_f32(a20, w0, s2);
      a21 = vfmaq_n_f32(a21, w1, s2);
      a22 = vfmaq_n_f32(a22, w2, s2);
      a23 = vfmaq_n_f32(a23, w3, s2);
      a30 = vfmaq_n_f32(a30, w0, s3);
      a31 = vfmaq_n_f32(a31, w1, s3);
      a32 = vfmaq_n_f32(a32, w2, s3);
      a33 = vfmaq_n_f32(a33, w3, s3);
    }
  }

  vst1q_f32(out0, a00);
  vst1q_f32(out0 + 4, a01);
  vst1q_f32(out0 + 8, a02);
  vst1q_f32(out0 + 12, a03);
  vst1q_f32(out1, a10);
  vst1q_f32(out1 + 4, a11);
  vst1q_f32(out1 + 8, a12);
  vst1q_f32(out1 + 12, a13);
  vst1q_f32(out2, a20);
  vst1q_f32(out2 + 4, a21);
  vst1q_f32(out2 + 8, a22);
  vst1q_f32(out2 + 12, a23);
  vst1q_f32(out3, a30);
  vst1q_f32(out3 + 4, a31);
  vst1q_f32(out3 + 8, a32);
  vst1q_f32(out3 + 12, a33);
}

// 8 output channels x 4 frames NEON register-blocked microkernel across all taps.
inline void conv1d_strip8_4f_neon(const float* const* in_ptrs, const float* const* w_ptrs, const float* bias_ptr,
                                  float* NAM_RESTRICT out_ptr, const int out_ch, const int in_ch, const int o0,
                                  const int i_base, const int in_per_group, const int f0, const int num_taps,
                                  const bool first_chunk)
{
  float* out0 = out_ptr + static_cast<size_t>(f0) * out_ch + o0;
  float* out1 = out0 + out_ch;
  float* out2 = out1 + out_ch;
  float* out3 = out2 + out_ch;

  float32x4_t a00, a01, a10, a11, a20, a21, a30, a31;
  if (first_chunk)
  {
    const bool has_bias = (bias_ptr != nullptr);
    const float32x4_t b0 = has_bias ? vld1q_f32(bias_ptr + o0) : vdupq_n_f32(0.0f);
    const float32x4_t b1 = has_bias ? vld1q_f32(bias_ptr + o0 + 4) : vdupq_n_f32(0.0f);
    a00 = a10 = a20 = a30 = b0;
    a01 = a11 = a21 = a31 = b1;
  }
  else
  {
    a00 = vld1q_f32(out0);
    a01 = vld1q_f32(out0 + 4);
    a10 = vld1q_f32(out1);
    a11 = vld1q_f32(out1 + 4);
    a20 = vld1q_f32(out2);
    a21 = vld1q_f32(out2 + 4);
    a30 = vld1q_f32(out3);
    a31 = vld1q_f32(out3 + 4);
  }

  for (int k = 0; k < num_taps; ++k)
  {
    const float* wk = w_ptrs[k] + static_cast<size_t>(i_base) * out_ch + o0;
    const float* x0 = in_ptrs[k] + static_cast<size_t>(f0) * in_ch + i_base;
    const float* x1 = x0 + in_ch;
    const float* x2 = x1 + in_ch;
    const float* x3 = x2 + in_ch;

    int j = 0;
    for (; j + 4 <= in_per_group; j += 4)
    {
      const float32x4_t xv0 = vld1q_f32(x0 + j);
      const float32x4_t xv1 = vld1q_f32(x1 + j);
      const float32x4_t xv2 = vld1q_f32(x2 + j);
      const float32x4_t xv3 = vld1q_f32(x3 + j);

      const float* wj = wk + static_cast<size_t>(j) * out_ch;
#define NAM_CONV1D_MAC8_LANE(LANE)                                      \
  do                                                                    \
  {                                                                     \
    const float32x4_t w0 = vld1q_f32(wj);                               \
    const float32x4_t w1 = vld1q_f32(wj + 4);                           \
    a00 = vfmaq_laneq_f32(a00, w0, xv0, LANE);                          \
    a01 = vfmaq_laneq_f32(a01, w1, xv0, LANE);                          \
    a10 = vfmaq_laneq_f32(a10, w0, xv1, LANE);                          \
    a11 = vfmaq_laneq_f32(a11, w1, xv1, LANE);                          \
    a20 = vfmaq_laneq_f32(a20, w0, xv2, LANE);                          \
    a21 = vfmaq_laneq_f32(a21, w1, xv2, LANE);                          \
    a30 = vfmaq_laneq_f32(a30, w0, xv3, LANE);                          \
    a31 = vfmaq_laneq_f32(a31, w1, xv3, LANE);                          \
    wj += out_ch;                                                       \
  } while (0)
      NAM_CONV1D_MAC8_LANE(0);
      NAM_CONV1D_MAC8_LANE(1);
      NAM_CONV1D_MAC8_LANE(2);
      NAM_CONV1D_MAC8_LANE(3);
#undef NAM_CONV1D_MAC8_LANE
    }
    for (; j < in_per_group; ++j)
    {
      const float* wj = wk + static_cast<size_t>(j) * out_ch;
      const float32x4_t w0 = vld1q_f32(wj);
      const float32x4_t w1 = vld1q_f32(wj + 4);
      const float s0 = x0[j], s1 = x1[j], s2 = x2[j], s3 = x3[j];
      a00 = vfmaq_n_f32(a00, w0, s0);
      a01 = vfmaq_n_f32(a01, w1, s0);
      a10 = vfmaq_n_f32(a10, w0, s1);
      a11 = vfmaq_n_f32(a11, w1, s1);
      a20 = vfmaq_n_f32(a20, w0, s2);
      a21 = vfmaq_n_f32(a21, w1, s2);
      a30 = vfmaq_n_f32(a30, w0, s3);
      a31 = vfmaq_n_f32(a31, w1, s3);
    }
  }

  vst1q_f32(out0, a00);
  vst1q_f32(out0 + 4, a01);
  vst1q_f32(out1, a10);
  vst1q_f32(out1 + 4, a11);
  vst1q_f32(out2, a20);
  vst1q_f32(out2 + 4, a21);
  vst1q_f32(out3, a30);
  vst1q_f32(out3 + 4, a31);
}

// 4 output channels x 4 frames NEON register-blocked microkernel across all taps.
inline void conv1d_strip4_4f_neon(const float* const* in_ptrs, const float* const* w_ptrs, const float* bias_ptr,
                                  float* NAM_RESTRICT out_ptr, const int out_ch, const int in_ch, const int o0,
                                  const int i_base, const int in_per_group, const int f0, const int num_taps,
                                  const bool first_chunk)
{
  float* out0 = out_ptr + static_cast<size_t>(f0) * out_ch + o0;
  float* out1 = out0 + out_ch;
  float* out2 = out1 + out_ch;
  float* out3 = out2 + out_ch;

  float32x4_t a0, a1, a2, a3;
  if (first_chunk)
  {
    const float32x4_t b0 = (bias_ptr != nullptr) ? vld1q_f32(bias_ptr + o0) : vdupq_n_f32(0.0f);
    a0 = a1 = a2 = a3 = b0;
  }
  else
  {
    a0 = vld1q_f32(out0);
    a1 = vld1q_f32(out1);
    a2 = vld1q_f32(out2);
    a3 = vld1q_f32(out3);
  }

  for (int k = 0; k < num_taps; ++k)
  {
    const float* wk = w_ptrs[k] + static_cast<size_t>(i_base) * out_ch + o0;
    const float* x0 = in_ptrs[k] + static_cast<size_t>(f0) * in_ch + i_base;
    const float* x1 = x0 + in_ch;
    const float* x2 = x1 + in_ch;
    const float* x3 = x2 + in_ch;

    int j = 0;
    for (; j + 4 <= in_per_group; j += 4)
    {
      const float32x4_t xv0 = vld1q_f32(x0 + j);
      const float32x4_t xv1 = vld1q_f32(x1 + j);
      const float32x4_t xv2 = vld1q_f32(x2 + j);
      const float32x4_t xv3 = vld1q_f32(x3 + j);

      const float* wj = wk + static_cast<size_t>(j) * out_ch;
#define NAM_CONV1D_MAC4_LANE(LANE)                                      \
  do                                                                    \
  {                                                                     \
    const float32x4_t w0 = vld1q_f32(wj);                               \
    a0 = vfmaq_laneq_f32(a0, w0, xv0, LANE);                            \
    a1 = vfmaq_laneq_f32(a1, w0, xv1, LANE);                            \
    a2 = vfmaq_laneq_f32(a2, w0, xv2, LANE);                            \
    a3 = vfmaq_laneq_f32(a3, w0, xv3, LANE);                            \
    wj += out_ch;                                                       \
  } while (0)
      NAM_CONV1D_MAC4_LANE(0);
      NAM_CONV1D_MAC4_LANE(1);
      NAM_CONV1D_MAC4_LANE(2);
      NAM_CONV1D_MAC4_LANE(3);
#undef NAM_CONV1D_MAC4_LANE
    }
    for (; j < in_per_group; ++j)
    {
      const float32x4_t w0 = vld1q_f32(wk + static_cast<size_t>(j) * out_ch);
      a0 = vfmaq_n_f32(a0, w0, x0[j]);
      a1 = vfmaq_n_f32(a1, w0, x1[j]);
      a2 = vfmaq_n_f32(a2, w0, x2[j]);
      a3 = vfmaq_n_f32(a3, w0, x3[j]);
    }
  }

  vst1q_f32(out0, a0);
  vst1q_f32(out1, a1);
  vst1q_f32(out2, a2);
  vst1q_f32(out3, a3);
}

// Single-frame strip helpers for num_frames % 4 tail.
inline void conv1d_strip8_1f_neon(const float* const* in_ptrs, const float* const* w_ptrs, const float* bias_ptr,
                                  float* NAM_RESTRICT out_ptr, const int out_ch, const int in_ch, const int o0,
                                  const int i_base, const int in_per_group, const int f0, const int num_taps,
                                  const bool first_chunk)
{
  float* out0 = out_ptr + static_cast<size_t>(f0) * out_ch + o0;
  float32x4_t a0, a1;
  if (first_chunk)
  {
    const bool has_bias = (bias_ptr != nullptr);
    a0 = has_bias ? vld1q_f32(bias_ptr + o0) : vdupq_n_f32(0.0f);
    a1 = has_bias ? vld1q_f32(bias_ptr + o0 + 4) : vdupq_n_f32(0.0f);
  }
  else
  {
    a0 = vld1q_f32(out0);
    a1 = vld1q_f32(out0 + 4);
  }
  for (int k = 0; k < num_taps; ++k)
  {
    const float* wk = w_ptrs[k] + static_cast<size_t>(i_base) * out_ch + o0;
    const float* x0 = in_ptrs[k] + static_cast<size_t>(f0) * in_ch + i_base;
    int j = 0;
    for (; j + 4 <= in_per_group; j += 4)
    {
      const float32x4_t xv = vld1q_f32(x0 + j);
      const float* wj = wk + static_cast<size_t>(j) * out_ch;
      a0 = vfmaq_laneq_f32(a0, vld1q_f32(wj), xv, 0);
      a1 = vfmaq_laneq_f32(a1, vld1q_f32(wj + 4), xv, 0);
      wj += out_ch;
      a0 = vfmaq_laneq_f32(a0, vld1q_f32(wj), xv, 1);
      a1 = vfmaq_laneq_f32(a1, vld1q_f32(wj + 4), xv, 1);
      wj += out_ch;
      a0 = vfmaq_laneq_f32(a0, vld1q_f32(wj), xv, 2);
      a1 = vfmaq_laneq_f32(a1, vld1q_f32(wj + 4), xv, 2);
      wj += out_ch;
      a0 = vfmaq_laneq_f32(a0, vld1q_f32(wj), xv, 3);
      a1 = vfmaq_laneq_f32(a1, vld1q_f32(wj + 4), xv, 3);
    }
    for (; j < in_per_group; ++j)
    {
      const float* wj = wk + static_cast<size_t>(j) * out_ch;
      const float s = x0[j];
      a0 = vfmaq_n_f32(a0, vld1q_f32(wj), s);
      a1 = vfmaq_n_f32(a1, vld1q_f32(wj + 4), s);
    }
  }
  vst1q_f32(out0, a0);
  vst1q_f32(out0 + 4, a1);
}

inline void conv1d_strip4_1f_neon(const float* const* in_ptrs, const float* const* w_ptrs, const float* bias_ptr,
                                  float* NAM_RESTRICT out_ptr, const int out_ch, const int in_ch, const int o0,
                                  const int i_base, const int in_per_group, const int f0, const int num_taps,
                                  const bool first_chunk)
{
  float* out0 = out_ptr + static_cast<size_t>(f0) * out_ch + o0;
  float32x4_t a0 =
    first_chunk ? ((bias_ptr != nullptr) ? vld1q_f32(bias_ptr + o0) : vdupq_n_f32(0.0f)) : vld1q_f32(out0);
  for (int k = 0; k < num_taps; ++k)
  {
    const float* wk = w_ptrs[k] + static_cast<size_t>(i_base) * out_ch + o0;
    const float* x0 = in_ptrs[k] + static_cast<size_t>(f0) * in_ch + i_base;
    int j = 0;
    for (; j + 4 <= in_per_group; j += 4)
    {
      const float32x4_t xv = vld1q_f32(x0 + j);
      const float* wj = wk + static_cast<size_t>(j) * out_ch;
      a0 = vfmaq_laneq_f32(a0, vld1q_f32(wj), xv, 0);
      wj += out_ch;
      a0 = vfmaq_laneq_f32(a0, vld1q_f32(wj), xv, 1);
      wj += out_ch;
      a0 = vfmaq_laneq_f32(a0, vld1q_f32(wj), xv, 2);
      wj += out_ch;
      a0 = vfmaq_laneq_f32(a0, vld1q_f32(wj), xv, 3);
    }
    for (; j < in_per_group; ++j)
      a0 = vfmaq_n_f32(a0, vld1q_f32(wk + static_cast<size_t>(j) * out_ch), x0[j]);
  }
  vst1q_f32(out0, a0);
}

// Fast path for out_ch == 1 (e.g. WaveNet head rechannel Conv1D: in_ch -> 1, K=16).
// When out_ch == 1, column-major weight[k] is contiguous along in_ch!
void conv1d_out1_neon(const float* const* in_ptrs, const float* const* w_ptrs, const float* bias_ptr,
                      float* NAM_RESTRICT out_ptr, const int in_ch, const int num_frames, const int num_taps,
                      const bool first_chunk)
{
  const float bias_val = (first_chunk && bias_ptr != nullptr) ? bias_ptr[0] : 0.0f;
  int f0 = 0;
  for (; f0 + 4 <= num_frames; f0 += 4)
  {
    float32x4_t v0 = vdupq_n_f32(0.0f);
    float32x4_t v1 = vdupq_n_f32(0.0f);
    float32x4_t v2 = vdupq_n_f32(0.0f);
    float32x4_t v3 = vdupq_n_f32(0.0f);
    float s0 = first_chunk ? bias_val : out_ptr[f0];
    float s1 = first_chunk ? bias_val : out_ptr[f0 + 1];
    float s2 = first_chunk ? bias_val : out_ptr[f0 + 2];
    float s3 = first_chunk ? bias_val : out_ptr[f0 + 3];

    for (int k = 0; k < num_taps; ++k)
    {
      const float* wk = w_ptrs[k];
      const float* x0 = in_ptrs[k] + static_cast<size_t>(f0) * in_ch;
      const float* x1 = x0 + in_ch;
      const float* x2 = x1 + in_ch;
      const float* x3 = x2 + in_ch;
      int j = 0;
      for (; j + 4 <= in_ch; j += 4)
      {
        const float32x4_t w = vld1q_f32(wk + j);
        v0 = vfmaq_f32(v0, w, vld1q_f32(x0 + j));
        v1 = vfmaq_f32(v1, w, vld1q_f32(x1 + j));
        v2 = vfmaq_f32(v2, w, vld1q_f32(x2 + j));
        v3 = vfmaq_f32(v3, w, vld1q_f32(x3 + j));
      }
      for (; j < in_ch; ++j)
      {
        const float w = wk[j];
        s0 += w * x0[j];
        s1 += w * x1[j];
        s2 += w * x2[j];
        s3 += w * x3[j];
      }
    }
    out_ptr[f0] = s0 + vaddvq_f32(v0);
    out_ptr[f0 + 1] = s1 + vaddvq_f32(v1);
    out_ptr[f0 + 2] = s2 + vaddvq_f32(v2);
    out_ptr[f0 + 3] = s3 + vaddvq_f32(v3);
  }
  for (; f0 < num_frames; ++f0)
  {
    float32x4_t v = vdupq_n_f32(0.0f);
    float s = first_chunk ? bias_val : out_ptr[f0];
    for (int k = 0; k < num_taps; ++k)
    {
      const float* wk = w_ptrs[k];
      const float* x = in_ptrs[k] + static_cast<size_t>(f0) * in_ch;
      int j = 0;
      for (; j + 4 <= in_ch; j += 4)
        v = vfmaq_f32(v, vld1q_f32(wk + j), vld1q_f32(x + j));
      for (; j < in_ch; ++j)
        s += wk[j] * x[j];
    }
    out_ptr[f0] = s + vaddvq_f32(v);
  }
}

// Fast path for out_ch == 3 && in_ch == 3 using NEON vld3q/vst3q deinterleave
// across 4 frames (works for any kernel_size, e.g. K=3, K=6, K=15).
void conv1d_3x3_neon(const float* const* in_ptrs, const float* const* w_ptrs, const float* bias_ptr,
                     float* NAM_RESTRICT out_ptr, const int num_frames, const int num_taps, const bool first_chunk)
{
  const bool has_bias = first_chunk && (bias_ptr != nullptr);
  const float32x4_t b0 = has_bias ? vdupq_n_f32(bias_ptr[0]) : vdupq_n_f32(0.0f);
  const float32x4_t b1 = has_bias ? vdupq_n_f32(bias_ptr[1]) : vdupq_n_f32(0.0f);
  const float32x4_t b2 = has_bias ? vdupq_n_f32(bias_ptr[2]) : vdupq_n_f32(0.0f);

  int f0 = 0;
  for (; f0 + 4 <= num_frames; f0 += 4)
  {
    float* dst = out_ptr + static_cast<size_t>(f0) * 3;
    float32x4_t o0, o1, o2;
    if (first_chunk)
    {
      o0 = b0;
      o1 = b1;
      o2 = b2;
    }
    else
    {
      const float32x4x3_t prev = vld3q_f32(dst);
      o0 = prev.val[0];
      o1 = prev.val[1];
      o2 = prev.val[2];
    }

    for (int k = 0; k < num_taps; ++k)
    {
      const float* wk = w_ptrs[k];
      const float32x4x3_t x = vld3q_f32(in_ptrs[k] + static_cast<size_t>(f0) * 3);
      o0 = vfmaq_n_f32(o0, x.val[0], wk[0]);
      o1 = vfmaq_n_f32(o1, x.val[0], wk[1]);
      o2 = vfmaq_n_f32(o2, x.val[0], wk[2]);
      o0 = vfmaq_n_f32(o0, x.val[1], wk[3]);
      o1 = vfmaq_n_f32(o1, x.val[1], wk[4]);
      o2 = vfmaq_n_f32(o2, x.val[1], wk[5]);
      o0 = vfmaq_n_f32(o0, x.val[2], wk[6]);
      o1 = vfmaq_n_f32(o1, x.val[2], wk[7]);
      o2 = vfmaq_n_f32(o2, x.val[2], wk[8]);
    }

    float32x4x3_t res;
    res.val[0] = o0;
    res.val[1] = o1;
    res.val[2] = o2;
    vst3q_f32(dst, res);
  }

  for (; f0 < num_frames; ++f0)
  {
    float* dst = out_ptr + static_cast<size_t>(f0) * 3;
    float o0 = first_chunk ? (has_bias ? bias_ptr[0] : 0.0f) : dst[0];
    float o1 = first_chunk ? (has_bias ? bias_ptr[1] : 0.0f) : dst[1];
    float o2 = first_chunk ? (has_bias ? bias_ptr[2] : 0.0f) : dst[2];
    for (int k = 0; k < num_taps; ++k)
    {
      const float* wk = w_ptrs[k];
      const float* x = in_ptrs[k] + static_cast<size_t>(f0) * 3;
      o0 += wk[0] * x[0] + wk[3] * x[1] + wk[6] * x[2];
      o1 += wk[1] * x[0] + wk[4] * x[1] + wk[7] * x[2];
      o2 += wk[2] * x[0] + wk[5] * x[1] + wk[8] * x[2];
    }
    dst[0] = o0;
    dst[1] = o1;
    dst[2] = o2;
  }
}

// Fast path for out_ch == 4 && in_ch == 4 && num_taps == 3:
// hoists all 12 NEON weight vectors into registers outside the frame loop.
void conv1d_4x4_k3_neon(const float* const* in_ptrs, const float* const* w_ptrs, const float* bias_ptr,
                        float* NAM_RESTRICT out_ptr, const int num_frames)
{
  const float32x4_t b0 = (bias_ptr != nullptr) ? vld1q_f32(bias_ptr) : vdupq_n_f32(0.0f);
  const float* w0 = w_ptrs[0];
  const float* w1 = w_ptrs[1];
  const float* w2 = w_ptrs[2];

  const float32x4_t w0_0 = vld1q_f32(w0), w0_1 = vld1q_f32(w0 + 4);
  const float32x4_t w0_2 = vld1q_f32(w0 + 8), w0_3 = vld1q_f32(w0 + 12);
  const float32x4_t w1_0 = vld1q_f32(w1), w1_1 = vld1q_f32(w1 + 4);
  const float32x4_t w1_2 = vld1q_f32(w1 + 8), w1_3 = vld1q_f32(w1 + 12);
  const float32x4_t w2_0 = vld1q_f32(w2), w2_1 = vld1q_f32(w2 + 4);
  const float32x4_t w2_2 = vld1q_f32(w2 + 8), w2_3 = vld1q_f32(w2 + 12);

  const float* in0 = in_ptrs[0];
  const float* in1 = in_ptrs[1];
  const float* in2 = in_ptrs[2];

  int f0 = 0;
  for (; f0 + 4 <= num_frames; f0 += 4)
  {
    const size_t off = static_cast<size_t>(f0) * 4;
    float32x4_t a0 = b0, a1 = b0, a2 = b0, a3 = b0;

    const float32x4_t x00 = vld1q_f32(in0 + off);
    const float32x4_t x01 = vld1q_f32(in0 + off + 4);
    const float32x4_t x02 = vld1q_f32(in0 + off + 8);
    const float32x4_t x03 = vld1q_f32(in0 + off + 12);
    a0 = vfmaq_laneq_f32(a0, w0_0, x00, 0);
    a1 = vfmaq_laneq_f32(a1, w0_0, x01, 0);
    a2 = vfmaq_laneq_f32(a2, w0_0, x02, 0);
    a3 = vfmaq_laneq_f32(a3, w0_0, x03, 0);
    a0 = vfmaq_laneq_f32(a0, w0_1, x00, 1);
    a1 = vfmaq_laneq_f32(a1, w0_1, x01, 1);
    a2 = vfmaq_laneq_f32(a2, w0_1, x02, 1);
    a3 = vfmaq_laneq_f32(a3, w0_1, x03, 1);
    a0 = vfmaq_laneq_f32(a0, w0_2, x00, 2);
    a1 = vfmaq_laneq_f32(a1, w0_2, x01, 2);
    a2 = vfmaq_laneq_f32(a2, w0_2, x02, 2);
    a3 = vfmaq_laneq_f32(a3, w0_2, x03, 2);
    a0 = vfmaq_laneq_f32(a0, w0_3, x00, 3);
    a1 = vfmaq_laneq_f32(a1, w0_3, x01, 3);
    a2 = vfmaq_laneq_f32(a2, w0_3, x02, 3);
    a3 = vfmaq_laneq_f32(a3, w0_3, x03, 3);

    const float32x4_t x10 = vld1q_f32(in1 + off);
    const float32x4_t x11 = vld1q_f32(in1 + off + 4);
    const float32x4_t x12 = vld1q_f32(in1 + off + 8);
    const float32x4_t x13 = vld1q_f32(in1 + off + 12);
    a0 = vfmaq_laneq_f32(a0, w1_0, x10, 0);
    a1 = vfmaq_laneq_f32(a1, w1_0, x11, 0);
    a2 = vfmaq_laneq_f32(a2, w1_0, x12, 0);
    a3 = vfmaq_laneq_f32(a3, w1_0, x13, 0);
    a0 = vfmaq_laneq_f32(a0, w1_1, x10, 1);
    a1 = vfmaq_laneq_f32(a1, w1_1, x11, 1);
    a2 = vfmaq_laneq_f32(a2, w1_1, x12, 1);
    a3 = vfmaq_laneq_f32(a3, w1_1, x13, 1);
    a0 = vfmaq_laneq_f32(a0, w1_2, x10, 2);
    a1 = vfmaq_laneq_f32(a1, w1_2, x11, 2);
    a2 = vfmaq_laneq_f32(a2, w1_2, x12, 2);
    a3 = vfmaq_laneq_f32(a3, w1_2, x13, 2);
    a0 = vfmaq_laneq_f32(a0, w1_3, x10, 3);
    a1 = vfmaq_laneq_f32(a1, w1_3, x11, 3);
    a2 = vfmaq_laneq_f32(a2, w1_3, x12, 3);
    a3 = vfmaq_laneq_f32(a3, w1_3, x13, 3);

    const float32x4_t x20 = vld1q_f32(in2 + off);
    const float32x4_t x21 = vld1q_f32(in2 + off + 4);
    const float32x4_t x22 = vld1q_f32(in2 + off + 8);
    const float32x4_t x23 = vld1q_f32(in2 + off + 12);
    a0 = vfmaq_laneq_f32(a0, w2_0, x20, 0);
    a1 = vfmaq_laneq_f32(a1, w2_0, x21, 0);
    a2 = vfmaq_laneq_f32(a2, w2_0, x22, 0);
    a3 = vfmaq_laneq_f32(a3, w2_0, x23, 0);
    a0 = vfmaq_laneq_f32(a0, w2_1, x20, 1);
    a1 = vfmaq_laneq_f32(a1, w2_1, x21, 1);
    a2 = vfmaq_laneq_f32(a2, w2_1, x22, 1);
    a3 = vfmaq_laneq_f32(a3, w2_1, x23, 1);
    a0 = vfmaq_laneq_f32(a0, w2_2, x20, 2);
    a1 = vfmaq_laneq_f32(a1, w2_2, x21, 2);
    a2 = vfmaq_laneq_f32(a2, w2_2, x22, 2);
    a3 = vfmaq_laneq_f32(a3, w2_2, x23, 2);
    a0 = vfmaq_laneq_f32(a0, w2_3, x20, 3);
    a1 = vfmaq_laneq_f32(a1, w2_3, x21, 3);
    a2 = vfmaq_laneq_f32(a2, w2_3, x22, 3);
    a3 = vfmaq_laneq_f32(a3, w2_3, x23, 3);

    vst1q_f32(out_ptr + off, a0);
    vst1q_f32(out_ptr + off + 4, a1);
    vst1q_f32(out_ptr + off + 8, a2);
    vst1q_f32(out_ptr + off + 12, a3);
  }
  for (; f0 < num_frames; ++f0)
  {
    const size_t off = static_cast<size_t>(f0) * 4;
    float32x4_t a0 = b0;
    const float32x4_t x0 = vld1q_f32(in0 + off);
    const float32x4_t x1 = vld1q_f32(in1 + off);
    const float32x4_t x2 = vld1q_f32(in2 + off);
    a0 = vfmaq_laneq_f32(a0, w0_0, x0, 0);
    a0 = vfmaq_laneq_f32(a0, w0_1, x0, 1);
    a0 = vfmaq_laneq_f32(a0, w0_2, x0, 2);
    a0 = vfmaq_laneq_f32(a0, w0_3, x0, 3);
    a0 = vfmaq_laneq_f32(a0, w1_0, x1, 0);
    a0 = vfmaq_laneq_f32(a0, w1_1, x1, 1);
    a0 = vfmaq_laneq_f32(a0, w1_2, x1, 2);
    a0 = vfmaq_laneq_f32(a0, w1_3, x1, 3);
    a0 = vfmaq_laneq_f32(a0, w2_0, x2, 0);
    a0 = vfmaq_laneq_f32(a0, w2_1, x2, 1);
    a0 = vfmaq_laneq_f32(a0, w2_2, x2, 2);
    a0 = vfmaq_laneq_f32(a0, w2_3, x2, 3);
    vst1q_f32(out_ptr + off, a0);
  }
}

// Tail output rows (1..3 remaining rows in a group), compile-time specialized
// on RemRows so inner loops stay fully unrolled in registers across 4 frames.
template <int RemRows>
void conv1d_tail_rows_neon(const float* const* in_ptrs, const float* const* w_ptrs, const float* bias_ptr,
                           float* NAM_RESTRICT out_ptr, const int out_ch, const int in_ch, const int o0,
                           const int i_base, const int in_per_group, const int num_frames, const int num_taps,
                           const bool first_chunk)
{
  const bool has_bias = first_chunk && (bias_ptr != nullptr);
  int f0 = 0;
  for (; f0 + 4 <= num_frames; f0 += 4)
  {
    float* out0 = out_ptr + static_cast<size_t>(f0) * out_ch + o0;
    float* out1 = out0 + out_ch;
    float* out2 = out1 + out_ch;
    float* out3 = out2 + out_ch;

    float a0[RemRows], a1[RemRows], a2[RemRows], a3[RemRows];
    for (int r = 0; r < RemRows; ++r)
    {
      if (first_chunk)
      {
        const float init = has_bias ? bias_ptr[o0 + r] : 0.0f;
        a0[r] = a1[r] = a2[r] = a3[r] = init;
      }
      else
      {
        a0[r] = out0[r];
        a1[r] = out1[r];
        a2[r] = out2[r];
        a3[r] = out3[r];
      }
    }

    for (int k = 0; k < num_taps; ++k)
    {
      const float* wk = w_ptrs[k] + static_cast<size_t>(i_base) * out_ch + o0;
      const float* x0 = in_ptrs[k] + static_cast<size_t>(f0) * in_ch + i_base;
      const float* x1 = x0 + in_ch;
      const float* x2 = x1 + in_ch;
      const float* x3 = x2 + in_ch;
      for (int j = 0; j < in_per_group; ++j)
      {
        const float* wj = wk + static_cast<size_t>(j) * out_ch;
        const float s0 = x0[j], s1 = x1[j], s2 = x2[j], s3 = x3[j];
        for (int r = 0; r < RemRows; ++r)
        {
          const float wr = wj[r];
          a0[r] += wr * s0;
          a1[r] += wr * s1;
          a2[r] += wr * s2;
          a3[r] += wr * s3;
        }
      }
    }

    for (int r = 0; r < RemRows; ++r)
    {
      out0[r] = a0[r];
      out1[r] = a1[r];
      out2[r] = a2[r];
      out3[r] = a3[r];
    }
  }
  for (; f0 < num_frames; ++f0)
  {
    float* out0 = out_ptr + static_cast<size_t>(f0) * out_ch + o0;
    float a0[RemRows];
    for (int r = 0; r < RemRows; ++r)
      a0[r] = first_chunk ? (has_bias ? bias_ptr[o0 + r] : 0.0f) : out0[r];
    for (int k = 0; k < num_taps; ++k)
    {
      const float* wk = w_ptrs[k] + static_cast<size_t>(i_base) * out_ch + o0;
      const float* x0 = in_ptrs[k] + static_cast<size_t>(f0) * in_ch + i_base;
      for (int j = 0; j < in_per_group; ++j)
      {
        const float* wj = wk + static_cast<size_t>(j) * out_ch;
        const float s0 = x0[j];
        for (int r = 0; r < RemRows; ++r)
          a0[r] += wj[r] * s0;
      }
    }
    for (int r = 0; r < RemRows; ++r)
      out0[r] = a0[r];
  }
}

void conv1d_dense_or_grouped_neon(const float* const* in_ptrs, const float* const* w_ptrs, const float* bias_ptr,
                                  float* NAM_RESTRICT out_ptr, const int out_ch, const int in_ch, const int num_groups,
                                  const int num_frames, const int num_taps, const bool first_chunk)
{
  if (num_groups == 1)
  {
    if (out_ch == 1)
    {
      conv1d_out1_neon(in_ptrs, w_ptrs, bias_ptr, out_ptr, in_ch, num_frames, num_taps, first_chunk);
      return;
    }
    if (out_ch == 3 && in_ch == 3)
    {
      conv1d_3x3_neon(in_ptrs, w_ptrs, bias_ptr, out_ptr, num_frames, num_taps, first_chunk);
      return;
    }
    if (out_ch == 4 && in_ch == 4 && num_taps == 3 && first_chunk)
    {
      conv1d_4x4_k3_neon(in_ptrs, w_ptrs, bias_ptr, out_ptr, num_frames);
      return;
    }
  }

  const int out_per_group = out_ch / num_groups;
  const int in_per_group = in_ch / num_groups;

  for (int g = 0; g < num_groups; ++g)
  {
    const int o_base = g * out_per_group;
    const int i_base = g * in_per_group;
    int o = 0;

    for (; o + 16 <= out_per_group; o += 16)
    {
      const int o0 = o_base + o;
      int f0 = 0;
      for (; f0 + 4 <= num_frames; f0 += 4)
      {
        conv1d_strip16_4f_neon(in_ptrs, w_ptrs, bias_ptr, out_ptr, out_ch, in_ch, o0, i_base, in_per_group, f0,
                               num_taps, first_chunk);
      }
      for (; f0 < num_frames; ++f0)
      {
        conv1d_strip8_1f_neon(in_ptrs, w_ptrs, bias_ptr, out_ptr, out_ch, in_ch, o0, i_base, in_per_group, f0, num_taps,
                              first_chunk);
        conv1d_strip8_1f_neon(in_ptrs, w_ptrs, bias_ptr, out_ptr, out_ch, in_ch, o0 + 8, i_base, in_per_group, f0,
                              num_taps, first_chunk);
      }
    }

    for (; o + 8 <= out_per_group; o += 8)
    {
      const int o0 = o_base + o;
      int f0 = 0;
      for (; f0 + 4 <= num_frames; f0 += 4)
      {
        conv1d_strip8_4f_neon(in_ptrs, w_ptrs, bias_ptr, out_ptr, out_ch, in_ch, o0, i_base, in_per_group, f0, num_taps,
                              first_chunk);
      }
      for (; f0 < num_frames; ++f0)
      {
        conv1d_strip8_1f_neon(in_ptrs, w_ptrs, bias_ptr, out_ptr, out_ch, in_ch, o0, i_base, in_per_group, f0, num_taps,
                              first_chunk);
      }
    }

    for (; o + 4 <= out_per_group; o += 4)
    {
      const int o0 = o_base + o;
      int f0 = 0;
      for (; f0 + 4 <= num_frames; f0 += 4)
      {
        conv1d_strip4_4f_neon(in_ptrs, w_ptrs, bias_ptr, out_ptr, out_ch, in_ch, o0, i_base, in_per_group, f0, num_taps,
                              first_chunk);
      }
      for (; f0 < num_frames; ++f0)
      {
        conv1d_strip4_1f_neon(in_ptrs, w_ptrs, bias_ptr, out_ptr, out_ch, in_ch, o0, i_base, in_per_group, f0, num_taps,
                              first_chunk);
      }
    }

    const int rem = out_per_group - o;
    if (rem == 1)
    {
      conv1d_tail_rows_neon<1>(in_ptrs, w_ptrs, bias_ptr, out_ptr, out_ch, in_ch, o_base + o, i_base, in_per_group,
                               num_frames, num_taps, first_chunk);
    }
    else if (rem == 2)
    {
      conv1d_tail_rows_neon<2>(in_ptrs, w_ptrs, bias_ptr, out_ptr, out_ch, in_ch, o_base + o, i_base, in_per_group,
                               num_frames, num_taps, first_chunk);
    }
    else if (rem == 3)
    {
      conv1d_tail_rows_neon<3>(in_ptrs, w_ptrs, bias_ptr, out_ptr, out_ch, in_ch, o_base + o, i_base, in_per_group,
                               num_frames, num_taps, first_chunk);
    }
  }
}

} // namespace
#endif // NAM_CONV1D_NEON

namespace nam
{
// Conv1D =====================================================================

void Conv1D::set_weights_(std::vector<float>::iterator& weights)
{
  _has_cached_prewarm_state = false;
  if (this->_is_depthwise)
  {
    // Depthwise convolution: one weight per channel per kernel tap
    // Weight layout: for each channel c, for each kernel position k
    const int channels = this->_channels;
    const size_t kernel_size = this->_depthwise_weight.size();
    for (int c = 0; c < channels; c++)
    {
      for (size_t k = 0; k < kernel_size; k++)
      {
        this->_depthwise_weight[k](c) = *(weights++);
      }
    }
  }
  else if (this->_weight.size() > 0)
  {
    const long out_channels = this->_weight[0].rows();
    const long in_channels = this->_weight[0].cols();
    const int numGroups = this->_num_groups;
    const long out_per_group = out_channels / numGroups;
    const long in_per_group = in_channels / numGroups;

    // For grouped convolutions, weights are organized per group
    // Weight layout: for each kernel position k, weights are [group0, group1, ..., groupN-1]
    // Each group's weight matrix is (out_channels/numGroups, in_channels/numGroups)
    // Crazy ordering because that's how it gets flattened.
    for (int g = 0; g < numGroups; g++)
    {
      for (auto i = 0; i < out_per_group; i++)
      {
        for (auto j = 0; j < in_per_group; j++)
        {
          for (size_t k = 0; k < this->_weight.size(); k++)
          {
            this->_weight[k](g * out_per_group + i, g * in_per_group + j) = *(weights++);
          }
        }
      }
    }
  }
  for (long i = 0; i < this->_bias.size(); i++)
    this->_bias(i) = *(weights++);
}

void Conv1D::set_size_(const int in_channels, const int out_channels, const int kernel_size, const bool do_bias,
                       const int _dilation, const int groups)
{
  // Validate that channels divide evenly by groups
  if (in_channels % groups != 0)
  {
    throw std::runtime_error("in_channels (" + std::to_string(in_channels) + ") must be divisible by numGroups ("
                             + std::to_string(groups) + ")");
  }
  if (out_channels % groups != 0)
  {
    throw std::runtime_error("out_channels (" + std::to_string(out_channels) + ") must be divisible by numGroups ("
                             + std::to_string(groups) + ")");
  }

  this->_num_groups = groups;
  this->_dilation = _dilation;

  // Check for depthwise convolution: groups == in_channels == out_channels
  // In this case, each channel is processed independently with a single weight per kernel tap,
  // so we can use efficient element-wise multiplication instead of matrix multiplication.
  this->_is_depthwise = (groups == in_channels && in_channels == out_channels);

  if (this->_is_depthwise)
  {
    // Depthwise: store one weight vector per kernel tap
    this->_channels = in_channels;
    this->_depthwise_weight.resize(kernel_size);
    for (int i = 0; i < kernel_size; i++)
    {
      this->_depthwise_weight[i].resize(in_channels);
      this->_depthwise_weight[i].setZero();
    }
    this->_weight.clear(); // Not used for depthwise
  }
  else
  {
    // Non-depthwise: store full weight matrices (block-diagonal for grouped convolutions)
    this->_weight.resize(kernel_size);
    for (int i = 0; i < kernel_size; i++)
    {
      this->_weight[i].resize(out_channels,
                              in_channels); // y = Ax, input array (C,L)
      this->_weight[i].setZero();
    }
    this->_depthwise_weight.clear(); // Not used for non-depthwise
    this->_channels = 0;
  }

  if (do_bias)
  {
    this->_bias.resize(out_channels);
    this->_bias.setZero();
  }
  else
    this->_bias.resize(0);

  _cached_prewarm_state.resize(in_channels);
  _cached_prewarm_state.setZero();
  _has_cached_prewarm_state = false;
}

void Conv1D::set_size_and_weights_(const int in_channels, const int out_channels, const int kernel_size,
                                   const int _dilation, const bool do_bias, const int groups,
                                   std::vector<float>::iterator& weights)
{
  this->set_size_(in_channels, out_channels, kernel_size, do_bias, _dilation, groups);
  this->set_weights_(weights);
}

void Conv1D::SetMaxBufferSize(const int maxBufferSize)
{
  _max_buffer_size = maxBufferSize;

  // Calculate receptive field (maximum lookback needed)
  const long kernel_size = get_kernel_size();
  const long dilation = get_dilation();
  const long receptive_field = kernel_size > 0 ? (kernel_size - 1) * dilation : 0;

  const long in_channels = get_in_channels();

  // Initialize input ring buffer
  // Set max lookback before Reset so that Reset() can use it to calculate storage size
  // Reset() will calculate storage size as: 2 * max_lookback + max_buffer_size
  _input_buffer.SetMaxLookback(receptive_field);
  _input_buffer.Reset(in_channels, maxBufferSize);

  // Pre-allocate output matrix
  const long out_channels = get_out_channels();
  _output.resize(out_channels, maxBufferSize);
  _output.setZero();
}

void Conv1D::FillHistory(const Eigen::Ref<const Eigen::VectorXf>& sample)
{
  _input_buffer.FillWithSample(sample);
}

void Conv1D::PrewarmFromCache()
{
  assert(HasCachedPrewarmState());
  FillHistory(_cached_prewarm_state);
}

void Conv1D::CacheStateAsPrewarmed()
{
  _input_buffer.CacheLastWrittenSample(_cached_prewarm_state);
  _has_cached_prewarm_state = true;
}

void Conv1D::Process(const Eigen::MatrixXf& input, const int num_frames)
{
  // Write input to ring buffer
  _input_buffer.Write(input, num_frames);

#if NAM_CONV1D_NEON
  if (num_frames <= 0)
  {
    _input_buffer.Advance(num_frames);
    return;
  }

  const float* bias_ptr = (this->_bias.size() > 0) ? this->_bias.data() : nullptr;
  float* NAM_RESTRICT output_ptr = _output.data();

  if (this->_is_depthwise)
  {
    const size_t kernel_size = this->_depthwise_weight.size();
    if (kernel_size == 0)
    {
      if (bias_ptr != nullptr)
        _output.leftCols(num_frames).colwise() = this->_bias;
      else
        _output.leftCols(num_frames).setZero();
    }
    else
    {
      for (size_t k0 = 0; k0 < kernel_size; k0 += kNeonMaxTapChunk)
      {
        const int chunk_taps = static_cast<int>(std::min(static_cast<size_t>(kNeonMaxTapChunk), kernel_size - k0));
        const float* in_ptrs[kNeonMaxTapChunk];
        const float* w_ptrs[kNeonMaxTapChunk];
        for (int t = 0; t < chunk_taps; ++t)
        {
          const size_t k = k0 + static_cast<size_t>(t);
          const long offset = this->_dilation * (static_cast<long>(k) + 1 - static_cast<long>(kernel_size));
          in_ptrs[t] = _input_buffer.Read(num_frames, -offset).data();
          w_ptrs[t] = this->_depthwise_weight[k].data();
        }
        conv1d_depthwise_neon(in_ptrs, w_ptrs, bias_ptr, output_ptr, this->_channels, num_frames, chunk_taps,
                              k0 == 0);
      }
    }
    _input_buffer.Advance(num_frames);
    return;
  }

  const size_t kernel_size = this->_weight.size();
  const int out_ch = static_cast<int>(get_out_channels());
  const int in_ch = static_cast<int>(get_in_channels());
  if (kernel_size > 0 && out_ch > 0 && in_ch > 0)
  {
    for (size_t k0 = 0; k0 < kernel_size; k0 += kNeonMaxTapChunk)
    {
      const int chunk_taps = static_cast<int>(std::min(static_cast<size_t>(kNeonMaxTapChunk), kernel_size - k0));
      const float* in_ptrs[kNeonMaxTapChunk];
      const float* w_ptrs[kNeonMaxTapChunk];
      for (int t = 0; t < chunk_taps; ++t)
      {
        const size_t k = k0 + static_cast<size_t>(t);
        const long offset = this->_dilation * (static_cast<long>(k) + 1 - static_cast<long>(kernel_size));
        in_ptrs[t] = _input_buffer.Read(num_frames, -offset).data();
        w_ptrs[t] = this->_weight[k].data();
      }
      conv1d_dense_or_grouped_neon(in_ptrs, w_ptrs, bias_ptr, output_ptr, out_ch, in_ch, this->_num_groups, num_frames,
                                   chunk_taps, k0 == 0);
    }
    _input_buffer.Advance(num_frames);
    return;
  }
#endif

  // Note: setZero is deferred - only called for paths that need it (those using +=)
  // Fused kernel paths use direct assignment (=) and skip setZero

  // Process from ring buffer with dilation lookback
  // After Write(), data is at positions [_write_pos, _write_pos+num_frames-1]
  // For kernel tap k with offset, we need to read from _write_pos + offset
  // The offset is negative (looking back), so _write_pos + offset reads from earlier positions

  if (this->_is_depthwise)
  {
    // Depthwise convolution uses += accumulation, so needs setZero
    _output.leftCols(num_frames).setZero();

    // Depthwise convolution: use efficient element-wise multiplication
    // Each channel is processed independently with a single weight per kernel tap.
    // output[c, t] = sum_k(weight[k, c] * input[c, t - k*dilation])
    const size_t kernel_size = this->_depthwise_weight.size();
#ifdef NAM_USE_INLINE_GEMM
    const int channels = this->_channels;
    float* NAM_RESTRICT output_ptr = _output.data();

    for (size_t k = 0; k < kernel_size; k++)
    {
      const long offset = this->_dilation * (k + 1 - (long)kernel_size);
      const long lookback = -offset;
      auto input_block = _input_buffer.Read(num_frames, lookback);
      const float* NAM_RESTRICT input_ptr = input_block.data();
      const float* NAM_RESTRICT weight_ptr = this->_depthwise_weight[k].data();

      // Specialized paths for common channel counts
      if (channels == 4)
      {
        const float w0 = weight_ptr[0], w1 = weight_ptr[1];
        const float w2 = weight_ptr[2], w3 = weight_ptr[3];
        for (int f = 0; f < num_frames; f++)
        {
          const int off = f * 4;
          output_ptr[off] += w0 * input_ptr[off];
          output_ptr[off + 1] += w1 * input_ptr[off + 1];
          output_ptr[off + 2] += w2 * input_ptr[off + 2];
          output_ptr[off + 3] += w3 * input_ptr[off + 3];
        }
      }
      else if (channels == 8)
      {
        const float w0 = weight_ptr[0], w1 = weight_ptr[1], w2 = weight_ptr[2], w3 = weight_ptr[3];
        const float w4 = weight_ptr[4], w5 = weight_ptr[5], w6 = weight_ptr[6], w7 = weight_ptr[7];
        for (int f = 0; f < num_frames; f++)
        {
          const int off = f * 8;
          output_ptr[off] += w0 * input_ptr[off];
          output_ptr[off + 1] += w1 * input_ptr[off + 1];
          output_ptr[off + 2] += w2 * input_ptr[off + 2];
          output_ptr[off + 3] += w3 * input_ptr[off + 3];
          output_ptr[off + 4] += w4 * input_ptr[off + 4];
          output_ptr[off + 5] += w5 * input_ptr[off + 5];
          output_ptr[off + 6] += w6 * input_ptr[off + 6];
          output_ptr[off + 7] += w7 * input_ptr[off + 7];
        }
      }
      else if (channels == 3)
      {
        const float w0 = weight_ptr[0], w1 = weight_ptr[1], w2 = weight_ptr[2];
        for (int f = 0; f < num_frames; f++)
        {
          const int off = f * 3;
          output_ptr[off] += w0 * input_ptr[off];
          output_ptr[off + 1] += w1 * input_ptr[off + 1];
          output_ptr[off + 2] += w2 * input_ptr[off + 2];
        }
      }
      else
      {
        // General depthwise path with loop unrolling
        for (int f = 0; f < num_frames; f++)
        {
          const int off = f * channels;
          int c = 0;
          for (; c + 3 < channels; c += 4)
          {
            output_ptr[off + c] += weight_ptr[c] * input_ptr[off + c];
            output_ptr[off + c + 1] += weight_ptr[c + 1] * input_ptr[off + c + 1];
            output_ptr[off + c + 2] += weight_ptr[c + 2] * input_ptr[off + c + 2];
            output_ptr[off + c + 3] += weight_ptr[c + 3] * input_ptr[off + c + 3];
          }
          for (; c < channels; c++)
          {
            output_ptr[off + c] += weight_ptr[c] * input_ptr[off + c];
          }
        }
      }
    }
#else
    for (size_t k = 0; k < kernel_size; k++)
    {
      const long offset = this->_dilation * (k + 1 - (long)kernel_size);
      const long lookback = -offset;
      auto input_block = _input_buffer.Read(num_frames, lookback);
      // Element-wise multiply: each row of input_block is multiplied by corresponding weight
      _output.leftCols(num_frames).noalias() +=
        this->_depthwise_weight[k].asDiagonal() * input_block.leftCols(num_frames);
    }
#endif
  }
  else
  {
#ifdef NAM_USE_INLINE_GEMM
    // Hand-optimized inline GEMM for small matrices
    // For output(out_ch, frames) += weight(out_ch, in_ch) * input(in_ch, frames)
    //
    // Column-major layout means:
    //   output(o, f) is at output_ptr[f * out_ch + o]
    //   weight(o, i) is at weight_ptr[i * out_ch + o]
    //   input(i, f) is at input_ptr[f * in_ch + i]
    const int out_ch = (int)get_out_channels();
    const int in_ch = (int)get_in_channels();
    const size_t kernel_size = this->_weight.size();

    // Fused kernel optimization for kernel_size=3
    // Instead of 3 separate passes over output, fuse into single pass
    if (kernel_size == 3 && out_ch == 4 && in_ch == 4)
    {
      // Fused 4x4 kernel_size=3: read all 3 input blocks and compute in one pass
      const long dil = this->_dilation;
      auto in0 = _input_buffer.Read(num_frames, 2 * dil); // oldest (k=0)
      auto in1 = _input_buffer.Read(num_frames, dil); // middle (k=1)
      auto in2 = _input_buffer.Read(num_frames, 0); // newest (k=2)

      const float* NAM_RESTRICT in0_ptr = in0.data();
      const float* NAM_RESTRICT in1_ptr = in1.data();
      const float* NAM_RESTRICT in2_ptr = in2.data();
      float* NAM_RESTRICT output_ptr = _output.data();

      // Get weight pointers for all 3 taps
      const float* NAM_RESTRICT w0 = this->_weight[0].data();
      const float* NAM_RESTRICT w1 = this->_weight[1].data();
      const float* NAM_RESTRICT w2 = this->_weight[2].data();

      // Cache all weights in registers (48 floats for 3 x 4x4 matrices)
      const float w0_00 = w0[0], w0_10 = w0[1], w0_20 = w0[2], w0_30 = w0[3];
      const float w0_01 = w0[4], w0_11 = w0[5], w0_21 = w0[6], w0_31 = w0[7];
      const float w0_02 = w0[8], w0_12 = w0[9], w0_22 = w0[10], w0_32 = w0[11];
      const float w0_03 = w0[12], w0_13 = w0[13], w0_23 = w0[14], w0_33 = w0[15];

      const float w1_00 = w1[0], w1_10 = w1[1], w1_20 = w1[2], w1_30 = w1[3];
      const float w1_01 = w1[4], w1_11 = w1[5], w1_21 = w1[6], w1_31 = w1[7];
      const float w1_02 = w1[8], w1_12 = w1[9], w1_22 = w1[10], w1_32 = w1[11];
      const float w1_03 = w1[12], w1_13 = w1[13], w1_23 = w1[14], w1_33 = w1[15];

      const float w2_00 = w2[0], w2_10 = w2[1], w2_20 = w2[2], w2_30 = w2[3];
      const float w2_01 = w2[4], w2_11 = w2[5], w2_21 = w2[6], w2_31 = w2[7];
      const float w2_02 = w2[8], w2_12 = w2[9], w2_22 = w2[10], w2_32 = w2[11];
      const float w2_03 = w2[12], w2_13 = w2[13], w2_23 = w2[14], w2_33 = w2[15];

      for (int f = 0; f < num_frames; f++)
      {
        const int off = f * 4;
        // Load inputs from all 3 taps
        const float i0_0 = in0_ptr[off], i0_1 = in0_ptr[off + 1], i0_2 = in0_ptr[off + 2], i0_3 = in0_ptr[off + 3];
        const float i1_0 = in1_ptr[off], i1_1 = in1_ptr[off + 1], i1_2 = in1_ptr[off + 2], i1_3 = in1_ptr[off + 3];
        const float i2_0 = in2_ptr[off], i2_1 = in2_ptr[off + 1], i2_2 = in2_ptr[off + 2], i2_3 = in2_ptr[off + 3];

        // Compute output = W0*in0 + W1*in1 + W2*in2 (fused, output was zeroed)
        output_ptr[off] = (w0_00 * i0_0 + w0_01 * i0_1 + w0_02 * i0_2 + w0_03 * i0_3)
                          + (w1_00 * i1_0 + w1_01 * i1_1 + w1_02 * i1_2 + w1_03 * i1_3)
                          + (w2_00 * i2_0 + w2_01 * i2_1 + w2_02 * i2_2 + w2_03 * i2_3);
        output_ptr[off + 1] = (w0_10 * i0_0 + w0_11 * i0_1 + w0_12 * i0_2 + w0_13 * i0_3)
                              + (w1_10 * i1_0 + w1_11 * i1_1 + w1_12 * i1_2 + w1_13 * i1_3)
                              + (w2_10 * i2_0 + w2_11 * i2_1 + w2_12 * i2_2 + w2_13 * i2_3);
        output_ptr[off + 2] = (w0_20 * i0_0 + w0_21 * i0_1 + w0_22 * i0_2 + w0_23 * i0_3)
                              + (w1_20 * i1_0 + w1_21 * i1_1 + w1_22 * i1_2 + w1_23 * i1_3)
                              + (w2_20 * i2_0 + w2_21 * i2_1 + w2_22 * i2_2 + w2_23 * i2_3);
        output_ptr[off + 3] = (w0_30 * i0_0 + w0_31 * i0_1 + w0_32 * i0_2 + w0_33 * i0_3)
                              + (w1_30 * i1_0 + w1_31 * i1_1 + w1_32 * i1_2 + w1_33 * i1_3)
                              + (w2_30 * i2_0 + w2_31 * i2_1 + w2_32 * i2_2 + w2_33 * i2_3);
      }
    }
    else if (kernel_size == 3 && out_ch == 2 && in_ch == 2)
    {
      // Fused 2x2 kernel_size=3: read all 3 input blocks and compute in one pass
      const long dil = this->_dilation;
      auto in0 = _input_buffer.Read(num_frames, 2 * dil);
      auto in1 = _input_buffer.Read(num_frames, dil);
      auto in2 = _input_buffer.Read(num_frames, 0);

      const float* NAM_RESTRICT in0_ptr = in0.data();
      const float* NAM_RESTRICT in1_ptr = in1.data();
      const float* NAM_RESTRICT in2_ptr = in2.data();
      float* NAM_RESTRICT output_ptr = _output.data();

      const float* NAM_RESTRICT w0 = this->_weight[0].data();
      const float* NAM_RESTRICT w1 = this->_weight[1].data();
      const float* NAM_RESTRICT w2 = this->_weight[2].data();

      // Cache weights (12 floats total)
      const float w0_00 = w0[0], w0_10 = w0[1], w0_01 = w0[2], w0_11 = w0[3];
      const float w1_00 = w1[0], w1_10 = w1[1], w1_01 = w1[2], w1_11 = w1[3];
      const float w2_00 = w2[0], w2_10 = w2[1], w2_01 = w2[2], w2_11 = w2[3];

      for (int f = 0; f < num_frames; f++)
      {
        const int off = f * 2;
        const float i0_0 = in0_ptr[off], i0_1 = in0_ptr[off + 1];
        const float i1_0 = in1_ptr[off], i1_1 = in1_ptr[off + 1];
        const float i2_0 = in2_ptr[off], i2_1 = in2_ptr[off + 1];

        output_ptr[off] = (w0_00 * i0_0 + w0_01 * i0_1) + (w1_00 * i1_0 + w1_01 * i1_1) + (w2_00 * i2_0 + w2_01 * i2_1);
        output_ptr[off + 1] =
          (w0_10 * i0_0 + w0_11 * i0_1) + (w1_10 * i1_0 + w1_11 * i1_1) + (w2_10 * i2_0 + w2_11 * i2_1);
      }
    }
    else if (kernel_size == 6 && out_ch == 3 && in_ch == 3)
    {
      // Fused 3x3 kernel_size=6: read all 6 input blocks and compute in one pass
      const long dil = this->_dilation;
      auto in0 = _input_buffer.Read(num_frames, 5 * dil);
      auto in1 = _input_buffer.Read(num_frames, 4 * dil);
      auto in2 = _input_buffer.Read(num_frames, 3 * dil);
      auto in3 = _input_buffer.Read(num_frames, 2 * dil);
      auto in4 = _input_buffer.Read(num_frames, dil);
      auto in5 = _input_buffer.Read(num_frames, 0);

      const float* NAM_RESTRICT in_ptrs[6] = {in0.data(), in1.data(), in2.data(), in3.data(), in4.data(), in5.data()};
      float* NAM_RESTRICT output_ptr = _output.data();

      // Cache all 54 weights on stack (6 taps x 3x3 matrix, column-major)
      float w[6][9];
      for (int k = 0; k < 6; k++)
      {
        const float* wp = this->_weight[k].data();
        for (int j = 0; j < 9; j++)
          w[k][j] = wp[j];
      }

      for (int f = 0; f < num_frames; f++)
      {
        const int off = f * 3;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;

        for (int k = 0; k < 6; k++)
        {
          const float i0 = in_ptrs[k][off];
          const float i1 = in_ptrs[k][off + 1];
          const float i2 = in_ptrs[k][off + 2];
          o0 += w[k][0] * i0 + w[k][3] * i1 + w[k][6] * i2;
          o1 += w[k][1] * i0 + w[k][4] * i1 + w[k][7] * i2;
          o2 += w[k][2] * i0 + w[k][5] * i1 + w[k][8] * i2;
        }

        output_ptr[off] = o0;
        output_ptr[off + 1] = o1;
        output_ptr[off + 2] = o2;
      }
    }
    else
    {
      // General inline GEMM path uses += accumulation, so needs setZero
      _output.leftCols(num_frames).setZero();

      // General inline GEMM path for other configurations
      for (size_t k = 0; k < kernel_size; k++)
      {
        const long offset = this->_dilation * (k + 1 - (long)kernel_size);
        const long lookback = -offset;
        auto input_block = _input_buffer.Read(num_frames, lookback);

        const float* NAM_RESTRICT input_ptr = input_block.data();
        const float* NAM_RESTRICT weight_ptr = this->_weight[k].data();
        float* NAM_RESTRICT output_ptr = _output.data();

        // Specialized fully-unrolled paths for common small channel counts
        // These avoid all loop overhead for the tiny matrices in NAM models
        if (out_ch == 2 && in_ch == 2)
        {
          // 2x2 fully unrolled
          const float w00 = weight_ptr[0], w10 = weight_ptr[1];
          const float w01 = weight_ptr[2], w11 = weight_ptr[3];
          for (int f = 0; f < num_frames; f++)
          {
            const float i0 = input_ptr[f * 2];
            const float i1 = input_ptr[f * 2 + 1];
            output_ptr[f * 2] += w00 * i0 + w01 * i1;
            output_ptr[f * 2 + 1] += w10 * i0 + w11 * i1;
          }
        }
        else if (out_ch == 2 && in_ch == 4)
        {
          // 2x4 fully unrolled
          const float w00 = weight_ptr[0], w10 = weight_ptr[1];
          const float w01 = weight_ptr[2], w11 = weight_ptr[3];
          const float w02 = weight_ptr[4], w12 = weight_ptr[5];
          const float w03 = weight_ptr[6], w13 = weight_ptr[7];
          for (int f = 0; f < num_frames; f++)
          {
            const float i0 = input_ptr[f * 4];
            const float i1 = input_ptr[f * 4 + 1];
            const float i2 = input_ptr[f * 4 + 2];
            const float i3 = input_ptr[f * 4 + 3];
            output_ptr[f * 2] += w00 * i0 + w01 * i1 + w02 * i2 + w03 * i3;
            output_ptr[f * 2 + 1] += w10 * i0 + w11 * i1 + w12 * i2 + w13 * i3;
          }
        }
        else if (out_ch == 4 && in_ch == 1)
        {
          // 4x1 fully unrolled
          const float w0 = weight_ptr[0], w1 = weight_ptr[1];
          const float w2 = weight_ptr[2], w3 = weight_ptr[3];
          for (int f = 0; f < num_frames; f++)
          {
            const float in_val = input_ptr[f];
            output_ptr[f * 4] += w0 * in_val;
            output_ptr[f * 4 + 1] += w1 * in_val;
            output_ptr[f * 4 + 2] += w2 * in_val;
            output_ptr[f * 4 + 3] += w3 * in_val;
          }
        }
        else if (out_ch == 4 && in_ch == 4)
        {
          // 4x4 fully unrolled - cache weights in registers
          const float w00 = weight_ptr[0], w10 = weight_ptr[1], w20 = weight_ptr[2], w30 = weight_ptr[3];
          const float w01 = weight_ptr[4], w11 = weight_ptr[5], w21 = weight_ptr[6], w31 = weight_ptr[7];
          const float w02 = weight_ptr[8], w12 = weight_ptr[9], w22 = weight_ptr[10], w32 = weight_ptr[11];
          const float w03 = weight_ptr[12], w13 = weight_ptr[13], w23 = weight_ptr[14], w33 = weight_ptr[15];
          for (int f = 0; f < num_frames; f++)
          {
            const int in_off = f * 4;
            const int out_off = f * 4;
            const float i0 = input_ptr[in_off];
            const float i1 = input_ptr[in_off + 1];
            const float i2 = input_ptr[in_off + 2];
            const float i3 = input_ptr[in_off + 3];
            output_ptr[out_off] += w00 * i0 + w01 * i1 + w02 * i2 + w03 * i3;
            output_ptr[out_off + 1] += w10 * i0 + w11 * i1 + w12 * i2 + w13 * i3;
            output_ptr[out_off + 2] += w20 * i0 + w21 * i1 + w22 * i2 + w23 * i3;
            output_ptr[out_off + 3] += w30 * i0 + w31 * i1 + w32 * i2 + w33 * i3;
          }
        }
        else if (out_ch == 3 && in_ch == 1)
        {
          // 3x1 fully unrolled
          const float w0 = weight_ptr[0], w1 = weight_ptr[1], w2 = weight_ptr[2];
          for (int f = 0; f < num_frames; f++)
          {
            const float in_val = input_ptr[f];
            output_ptr[f * 3] += w0 * in_val;
            output_ptr[f * 3 + 1] += w1 * in_val;
            output_ptr[f * 3 + 2] += w2 * in_val;
          }
        }
        else if (out_ch == 3 && in_ch == 3)
        {
          // 3x3 fully unrolled
          const float w00 = weight_ptr[0], w10 = weight_ptr[1], w20 = weight_ptr[2];
          const float w01 = weight_ptr[3], w11 = weight_ptr[4], w21 = weight_ptr[5];
          const float w02 = weight_ptr[6], w12 = weight_ptr[7], w22 = weight_ptr[8];
          for (int f = 0; f < num_frames; f++)
          {
            const int off = f * 3;
            const float i0 = input_ptr[off];
            const float i1 = input_ptr[off + 1];
            const float i2 = input_ptr[off + 2];
            output_ptr[off] += w00 * i0 + w01 * i1 + w02 * i2;
            output_ptr[off + 1] += w10 * i0 + w11 * i1 + w12 * i2;
            output_ptr[off + 2] += w20 * i0 + w21 * i1 + w22 * i2;
          }
        }
        else if (out_ch == 4 && in_ch == 3)
        {
          // 4x3 fully unrolled
          const float w00 = weight_ptr[0], w10 = weight_ptr[1], w20 = weight_ptr[2], w30 = weight_ptr[3];
          const float w01 = weight_ptr[4], w11 = weight_ptr[5], w21 = weight_ptr[6], w31 = weight_ptr[7];
          const float w02 = weight_ptr[8], w12 = weight_ptr[9], w22 = weight_ptr[10], w32 = weight_ptr[11];
          for (int f = 0; f < num_frames; f++)
          {
            const float i0 = input_ptr[f * 3];
            const float i1 = input_ptr[f * 3 + 1];
            const float i2 = input_ptr[f * 3 + 2];
            output_ptr[f * 4] += w00 * i0 + w01 * i1 + w02 * i2;
            output_ptr[f * 4 + 1] += w10 * i0 + w11 * i1 + w12 * i2;
            output_ptr[f * 4 + 2] += w20 * i0 + w21 * i1 + w22 * i2;
            output_ptr[f * 4 + 3] += w30 * i0 + w31 * i1 + w32 * i2;
          }
        }
        else if (out_ch == 3 && in_ch == 4)
        {
          // 3x4 fully unrolled
          const float w00 = weight_ptr[0], w10 = weight_ptr[1], w20 = weight_ptr[2];
          const float w01 = weight_ptr[3], w11 = weight_ptr[4], w21 = weight_ptr[5];
          const float w02 = weight_ptr[6], w12 = weight_ptr[7], w22 = weight_ptr[8];
          const float w03 = weight_ptr[9], w13 = weight_ptr[10], w23 = weight_ptr[11];
          for (int f = 0; f < num_frames; f++)
          {
            const float i0 = input_ptr[f * 4];
            const float i1 = input_ptr[f * 4 + 1];
            const float i2 = input_ptr[f * 4 + 2];
            const float i3 = input_ptr[f * 4 + 3];
            output_ptr[f * 3] += w00 * i0 + w01 * i1 + w02 * i2 + w03 * i3;
            output_ptr[f * 3 + 1] += w10 * i0 + w11 * i1 + w12 * i2 + w13 * i3;
            output_ptr[f * 3 + 2] += w20 * i0 + w21 * i1 + w22 * i2 + w23 * i3;
          }
        }
        else if (out_ch == 6 && in_ch == 1)
        {
          // 6x1 fully unrolled
          const float w0 = weight_ptr[0], w1 = weight_ptr[1], w2 = weight_ptr[2];
          const float w3 = weight_ptr[3], w4 = weight_ptr[4], w5 = weight_ptr[5];
          for (int f = 0; f < num_frames; f++)
          {
            const float in_val = input_ptr[f];
            const int off = f * 6;
            output_ptr[off] += w0 * in_val;
            output_ptr[off + 1] += w1 * in_val;
            output_ptr[off + 2] += w2 * in_val;
            output_ptr[off + 3] += w3 * in_val;
            output_ptr[off + 4] += w4 * in_val;
            output_ptr[off + 5] += w5 * in_val;
          }
        }
        else if (out_ch == 6 && in_ch == 6)
        {
          // 6x6 - unroll weights, loop over frames
          for (int f = 0; f < num_frames; f++)
          {
            const float* NAM_RESTRICT in_col = input_ptr + f * 6;
            float* NAM_RESTRICT out_col = output_ptr + f * 6;
            const float i0 = in_col[0], i1 = in_col[1], i2 = in_col[2];
            const float i3 = in_col[3], i4 = in_col[4], i5 = in_col[5];
            for (int o = 0; o < 6; o++)
            {
              out_col[o] += weight_ptr[o] * i0 + weight_ptr[6 + o] * i1 + weight_ptr[12 + o] * i2
                            + weight_ptr[18 + o] * i3 + weight_ptr[24 + o] * i4 + weight_ptr[30 + o] * i5;
            }
          }
        }
        else if (out_ch == 8 && in_ch == 8)
        {
          // 8x8 - unroll weights, loop over frames
          for (int f = 0; f < num_frames; f++)
          {
            const float* NAM_RESTRICT in_col = input_ptr + f * 8;
            float* NAM_RESTRICT out_col = output_ptr + f * 8;
            const float i0 = in_col[0], i1 = in_col[1], i2 = in_col[2], i3 = in_col[3];
            const float i4 = in_col[4], i5 = in_col[5], i6 = in_col[6], i7 = in_col[7];
            for (int o = 0; o < 8; o++)
            {
              out_col[o] += weight_ptr[o] * i0 + weight_ptr[8 + o] * i1 + weight_ptr[16 + o] * i2
                            + weight_ptr[24 + o] * i3 + weight_ptr[32 + o] * i4 + weight_ptr[40 + o] * i5
                            + weight_ptr[48 + o] * i6 + weight_ptr[56 + o] * i7;
            }
          }
        }
        else if (out_ch == 8 && in_ch == 4)
        {
          // 8x4 fully unrolled
          const float w00 = weight_ptr[0], w10 = weight_ptr[1], w20 = weight_ptr[2], w30 = weight_ptr[3];
          const float w40 = weight_ptr[4], w50 = weight_ptr[5], w60 = weight_ptr[6], w70 = weight_ptr[7];
          const float w01 = weight_ptr[8], w11 = weight_ptr[9], w21 = weight_ptr[10], w31 = weight_ptr[11];
          const float w41 = weight_ptr[12], w51 = weight_ptr[13], w61 = weight_ptr[14], w71 = weight_ptr[15];
          const float w02 = weight_ptr[16], w12 = weight_ptr[17], w22 = weight_ptr[18], w32 = weight_ptr[19];
          const float w42 = weight_ptr[20], w52 = weight_ptr[21], w62 = weight_ptr[22], w72 = weight_ptr[23];
          const float w03 = weight_ptr[24], w13 = weight_ptr[25], w23 = weight_ptr[26], w33 = weight_ptr[27];
          const float w43 = weight_ptr[28], w53 = weight_ptr[29], w63 = weight_ptr[30], w73 = weight_ptr[31];
          for (int f = 0; f < num_frames; f++)
          {
            const int in_off = f * 4;
            const int out_off = f * 8;
            const float i0 = input_ptr[in_off];
            const float i1 = input_ptr[in_off + 1];
            const float i2 = input_ptr[in_off + 2];
            const float i3 = input_ptr[in_off + 3];
            output_ptr[out_off] += w00 * i0 + w01 * i1 + w02 * i2 + w03 * i3;
            output_ptr[out_off + 1] += w10 * i0 + w11 * i1 + w12 * i2 + w13 * i3;
            output_ptr[out_off + 2] += w20 * i0 + w21 * i1 + w22 * i2 + w23 * i3;
            output_ptr[out_off + 3] += w30 * i0 + w31 * i1 + w32 * i2 + w33 * i3;
            output_ptr[out_off + 4] += w40 * i0 + w41 * i1 + w42 * i2 + w43 * i3;
            output_ptr[out_off + 5] += w50 * i0 + w51 * i1 + w52 * i2 + w53 * i3;
            output_ptr[out_off + 6] += w60 * i0 + w61 * i1 + w62 * i2 + w63 * i3;
            output_ptr[out_off + 7] += w70 * i0 + w71 * i1 + w72 * i2 + w73 * i3;
          }
        }
        else if (out_ch == 1 && in_ch == 4)
        {
          // 1x4 fully unrolled
          const float w0 = weight_ptr[0], w1 = weight_ptr[1], w2 = weight_ptr[2], w3 = weight_ptr[3];
          for (int f = 0; f < num_frames; f++)
          {
            const int in_off = f * 4;
            output_ptr[f] += w0 * input_ptr[in_off] + w1 * input_ptr[in_off + 1] + w2 * input_ptr[in_off + 2]
                             + w3 * input_ptr[in_off + 3];
          }
        }
        else
        {
          // Fall back to Eigen for larger matrices where it's more efficient
          _output.leftCols(num_frames).noalias() += this->_weight[k] * input_block;
        }
      }
    } // end else (general GEMM path)
#else
    // Eigen fallback uses += accumulation, so needs setZero
    _output.leftCols(num_frames).setZero();

    // Eigen fallback for non-ARM platforms
    // Grouped convolution note: The weight matrices are block-diagonal (zeros off-diagonal),
    // so we can use a single GEMM for all cases. A more advanced implementation could store
    // compact per-group weight matrices and loop over groups, but at typical model sizes
    // (e.g. 8 channels, 4 groups, 64 samples), the GEMM call overhead tends to dominate
    // and the single sparse GEMM approach is faster.
    for (size_t k = 0; k < this->_weight.size(); k++)
    {
      const long offset = this->_dilation * (k + 1 - (long)this->_weight.size());
      const long lookback = -offset;
      auto input_block = _input_buffer.Read(num_frames, lookback);
      _output.leftCols(num_frames).noalias() += this->_weight[k] * input_block;
    }
#endif
  }

  // Add bias if present
  if (this->_bias.size() > 0)
  {
#ifdef NAM_USE_INLINE_GEMM
    // Inline bias addition for small channel counts
    const int out_ch = (int)get_out_channels();
    float* NAM_RESTRICT output_ptr = _output.data();
    const float* NAM_RESTRICT bias_ptr = this->_bias.data();

    if (out_ch == 2)
    {
      const float b0 = bias_ptr[0], b1 = bias_ptr[1];
      for (int f = 0; f < num_frames; f++)
      {
        output_ptr[f * 2] += b0;
        output_ptr[f * 2 + 1] += b1;
      }
    }
    else if (out_ch == 3)
    {
      const float b0 = bias_ptr[0], b1 = bias_ptr[1], b2 = bias_ptr[2];
      for (int f = 0; f < num_frames; f++)
      {
        output_ptr[f * 3] += b0;
        output_ptr[f * 3 + 1] += b1;
        output_ptr[f * 3 + 2] += b2;
      }
    }
    else if (out_ch == 4)
    {
      const float b0 = bias_ptr[0], b1 = bias_ptr[1];
      const float b2 = bias_ptr[2], b3 = bias_ptr[3];
      for (int f = 0; f < num_frames; f++)
      {
        output_ptr[f * 4] += b0;
        output_ptr[f * 4 + 1] += b1;
        output_ptr[f * 4 + 2] += b2;
        output_ptr[f * 4 + 3] += b3;
      }
    }
    else if (out_ch == 6)
    {
      const float b0 = bias_ptr[0], b1 = bias_ptr[1], b2 = bias_ptr[2];
      const float b3 = bias_ptr[3], b4 = bias_ptr[4], b5 = bias_ptr[5];
      for (int f = 0; f < num_frames; f++)
      {
        const int off = f * 6;
        output_ptr[off] += b0;
        output_ptr[off + 1] += b1;
        output_ptr[off + 2] += b2;
        output_ptr[off + 3] += b3;
        output_ptr[off + 4] += b4;
        output_ptr[off + 5] += b5;
      }
    }
    else if (out_ch == 8)
    {
      const float b0 = bias_ptr[0], b1 = bias_ptr[1], b2 = bias_ptr[2], b3 = bias_ptr[3];
      const float b4 = bias_ptr[4], b5 = bias_ptr[5], b6 = bias_ptr[6], b7 = bias_ptr[7];
      for (int f = 0; f < num_frames; f++)
      {
        const int off = f * 8;
        output_ptr[off] += b0;
        output_ptr[off + 1] += b1;
        output_ptr[off + 2] += b2;
        output_ptr[off + 3] += b3;
        output_ptr[off + 4] += b4;
        output_ptr[off + 5] += b5;
        output_ptr[off + 6] += b6;
        output_ptr[off + 7] += b7;
      }
    }
    else
    {
      for (int f = 0; f < num_frames; f++)
      {
        for (int o = 0; o < out_ch; o++)
        {
          output_ptr[f * out_ch + o] += bias_ptr[o];
        }
      }
    }
#else
    _output.leftCols(num_frames).colwise() += this->_bias;
#endif
  }

  // Advance ring buffer write pointer after processing
  _input_buffer.Advance(num_frames);
}

void Conv1D::process_(const Eigen::MatrixXf& input, Eigen::MatrixXf& output, const long i_start, const long ncols,
                      const long j_start) const
{
  if (this->_is_depthwise)
  {
    // Depthwise convolution: use efficient element-wise multiplication
    const size_t kernel_size = this->_depthwise_weight.size();
    for (size_t k = 0; k < kernel_size; k++)
    {
      const long offset = this->_dilation * (k + 1 - (long)kernel_size);
      if (k == 0)
        output.middleCols(j_start, ncols).noalias() =
          this->_depthwise_weight[k].asDiagonal() * input.middleCols(i_start + offset, ncols);
      else
        output.middleCols(j_start, ncols).noalias() +=
          this->_depthwise_weight[k].asDiagonal() * input.middleCols(i_start + offset, ncols);
    }
  }
  else
  {
    // Grouped convolution note: The weight matrices are block-diagonal (zeros off-diagonal),
    // so we can use a single GEMM for all cases. A more advanced implementation could store
    // compact per-group weight matrices and loop over groups, but at typical model sizes
    // (e.g. 8 channels, 4 groups, 64 samples), the GEMM call overhead tends to dominate
    // and the single sparse GEMM approach is faster.
    for (size_t k = 0; k < this->_weight.size(); k++)
    {
      const long offset = this->_dilation * (k + 1 - this->_weight.size());
      if (k == 0)
        output.middleCols(j_start, ncols).noalias() = this->_weight[k] * input.middleCols(i_start + offset, ncols);
      else
        output.middleCols(j_start, ncols).noalias() += this->_weight[k] * input.middleCols(i_start + offset, ncols);
    }
  }
  if (this->_bias.size() > 0)
  {
    output.middleCols(j_start, ncols).colwise() += this->_bias;
  }
}

long Conv1D::get_in_channels() const
{
  if (this->_is_depthwise)
    return this->_channels;
  return this->_weight.size() > 0 ? this->_weight[0].cols() : 0;
}

long Conv1D::get_out_channels() const
{
  if (this->_is_depthwise)
    return this->_channels;
  return this->_weight.size() > 0 ? this->_weight[0].rows() : 0;
}

long Conv1D::get_kernel_size() const
{
  if (this->_is_depthwise)
    return this->_depthwise_weight.size();
  return this->_weight.size();
}

long Conv1D::get_num_weights() const
{
  long num_weights = this->_bias.size();
  if (this->_is_depthwise)
  {
    // Depthwise: one weight per channel per kernel tap
    num_weights += this->_channels * this->_depthwise_weight.size();
  }
  else if (this->_weight.size() > 0)
  {
    const long out_channels = this->_weight[0].rows();
    const long in_channels = this->_weight[0].cols();
    // For grouped convolutions, the number of weights is reduced by numGroups
    num_weights += (out_channels * in_channels * this->_weight.size()) / this->_num_groups;
  }
  return num_weights;
}
} // namespace nam
