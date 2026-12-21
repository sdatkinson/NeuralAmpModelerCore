#if defined(NAM_ENABLE_A2_FAST)

  // Ring-buffer strategy:
  //   0 = linear memmove-rewind (variable worst-case latency, sporadic spikes)
  //   1 = pow2 + tail mirror (constant per-block work, branchless reads)
  // Controlled externally with -DNAM_A2_RING_MODE=0 for head-to-head comparison.
  #ifndef NAM_A2_RING_MODE
    #define NAM_A2_RING_MODE 1
  #endif

  #include "model.h"

  #include <algorithm>
  #include <array>
  #include <atomic>
  #include <cmath>
  #include <cstddef>
  #include <cstring>
  #include <iterator>
  #include <memory>
  #include <sstream>
  #include <stdexcept>
  #include <string>
  #include <utility>
  #include <vector>

  #include <Eigen/Dense>

  #include "../../compiler.h"
  #include "../../dsp.h"

  #ifndef NAM_A2_NEON
    #if defined(__aarch64__) || defined(_M_ARM64)
      #define NAM_A2_NEON 1
    #else
      #define NAM_A2_NEON 0
    #endif
  #endif

  #if NAM_A2_NEON
    #if defined(_MSC_VER) && !defined(__clang__)
      #include <arm64_neon.h>
    #else
      #include <arm_neon.h>
    #endif
  #endif

namespace nam
{
namespace a2
{

namespace
{

std::atomic<Factory> a2_factory{nullptr};

// =============================================================================
// A2FastModel<Channels>
//
// Skeleton implementation: correct but not yet optimized.
//
// Architectural invariants (checked once by is_a2_shape before we get here):
//   - single layer array with 23 layers
//   - Bottleneck == Channels
//   - condition_size == input_size == out_channels == 1
//   - LeakyReLU(0.01) on every layer, no gating, no FiLM, no head1x1
//   - layer1x1 active (groups=1), head rechannel conv k=16 bias=true
//   - no post-stack head
//
// Weight storage: column-major per kernel tap. For a (out_ch × in_ch) matrix
// at tap k, element (row=i, col=j) lives at w[k][j * out_ch + i]. All 1×1
// and K×1 convolutions follow the same convention (with K = 1 for 1×1).
// =============================================================================
template <int Channels>
class A2FastModel : public DSP
{
public:
  static constexpr int kChannels = Channels;
  static constexpr int kBottleneck = Channels;
  static constexpr int kHeadIn = Channels;

  A2FastModel(std::vector<float> weights, double expected_sample_rate);
  ~A2FastModel() override = default;

  void process(NAM_SAMPLE** input, NAM_SAMPLE** output, int num_frames) override;
  using DSP::prewarm;
  void prewarm(const NAM_SAMPLE* constantInput, NAM_SAMPLE* constantOutput = nullptr) override;
  bool ConstantInputGivesConstantOutput() const override { return true; }
  int GetPrewarmSamples() override { return _prewarm_samples; }

protected:
  void SetMaxBufferSize(int maxBufferSize) override;

private:
  // Bound working storage independently of the maximum block accepted by process().
  static constexpr int kProcessChunkSize = 256;

  struct Layer
  {
    int kernel_size = 0;
    int dilation = 0;
    int max_lookback = 0; // (kernel_size - 1) * dilation

    // Dilated conv (Channels -> Bottleneck), column-major per tap.
    // Flat size = kernel_size * Channels * Bottleneck.
    std::vector<float> conv_w;
    std::array<float, Channels> conv_b{};

    // Input mixin (cond_size=1 -> Bottleneck), no bias.
    std::array<float, Channels> mixin_w{};

    // layer1x1 (Bottleneck -> Channels), with bias. Column-major (Channels × Bottleneck).
    std::array<float, Channels * Channels> l1x1_w{};
    std::array<float, Channels> l1x1_b{};

    // Conv1D input history ring buffer, column-major (Channels rows).
    std::vector<float> history;
    std::array<float, Channels> cached_prewarm_state{};
  #if NAM_A2_RING_MODE == 1
    // pow2 ring + tail mirror. Storage = (pow2_size + max_buffer_size) cols.
    // write_pos is kept in [0, pow2_size), reads use (pos & pow2_mask) and are
    // always contiguous because cols [pow2_size, pow2_size + max_buffer_size)
    // mirror cols [0, max_buffer_size).
    int pow2_size = 0;
    int pow2_mask = 0;
    int write_pos = 0;
  #else
    // Linear ring with sporadic memmove-rewind. history_cols = 2*max_lookback +
    // max_buffer_size; write_pos grows monotonically until rewind fires.
    int history_cols = 0;
    int write_pos = 0;
  #endif
  };

  std::array<Layer, kNumLayers> _layers;

  // Rechannel (input_size=1 -> Channels), no bias.
  std::array<float, Channels> _rechannel_w{};

  // Head rechannel (Bottleneck -> 1), kernel=16, bias. Column-major per tap.
  // At each tap, matrix is (1 × Channels) col-major -> Channels floats.
  std::array<std::array<float, Channels>, kHeadKernelSize> _head_w{};
  float _head_b = 0.0f;

  // Head scale is stored as the trailing float in the weights stream (the generic
  // WaveNet reads it the same way, overriding the JSON head_scale field).
  float _head_scale = 1.0f;

  // Head ring buffer (Channels rows, col-major). Same ring layout as per-layer.
  std::vector<float> _head_history;
  std::array<float, Channels> _cached_head_prewarm_state{};
  #if NAM_A2_RING_MODE == 1
  int _head_pow2_size = 0;
  int _head_pow2_mask = 0;
  int _head_write_pos = 0;
  #else
  int _head_history_cols = 0;
  int _head_write_pos = 0;
  #endif

  // Working buffers (all Channels rows, max_buffer_size cols, col-major).
  std::vector<float> _layer_in; // current layer input / next layer input (in-place residual)
  std::vector<float> _head_sum; // accumulates activations across all layers
  std::vector<float> _z; // per-layer conv output accumulator (tap-major)
  std::vector<float> _cond; // float32 copy of the double NAM_SAMPLE input, reused each block
  std::vector<float> _head_out; // float32 head output before writing to NAM_SAMPLE
  int _chunk_size = kProcessChunkSize;

  int _prewarm_samples = 0;
  bool _has_cached_prewarm_state = false;
  NAM_SAMPLE _cached_prewarm_input = 0.0;
  NAM_SAMPLE _cached_prewarm_output = 0.0;

  void _load_weights(std::vector<float>& weights);
  void PrewarmFromCache();
  void CacheStateAsPrewarmed();
  void ProcessChunk(const NAM_SAMPLE* input, NAM_SAMPLE* output, int num_frames);
  #if NAM_A2_RING_MODE == 1
  int WriteMirroredRing(float* history, const float* input, int ring_size, int write_pos, int num_frames) const;
  #endif
  void _ring_write(Layer& L, int num_frames);
  void _head_ring_write(int num_frames);
  void _layer_forward(int layer_idx, const float* cond, int num_frames);
  void _head_forward(float* output, int num_frames);

  // Compile-time-specialized per-layer kernel. KernelSize is lifted to a
  // template parameter so clang can fully unroll the tap loop and schedule
  // FMAs across taps. For the A2 shape we only need K=6 and K=15.
  template <int KernelSize>
  void _layer_forward_k(Layer& L, const float* cond, int num_frames, bool is_first, bool is_last);
};

// -----------------------------------------------------------------------------
// Construction
// -----------------------------------------------------------------------------
template <int Channels>
A2FastModel<Channels>::A2FastModel(std::vector<float> weights, double expected_sample_rate)
: DSP(/*in_channels=*/1, /*out_channels=*/1, expected_sample_rate)
{
  for (int i = 0; i < kNumLayers; i++)
  {
    _layers[i].kernel_size = kKernelSizes[i];
    _layers[i].dilation = kDilations[i];
    _layers[i].max_lookback = (kKernelSizes[i] - 1) * kDilations[i];
    _layers[i].conv_w.assign(static_cast<size_t>(kKernelSizes[i]) * Channels * Channels, 0.0f);
  }

  _load_weights(weights);

  // Receptive field = 1 (the sample being produced) + sum of per-layer lookbacks +
  // (head kernel - 1). The leading 1 matches the generic WaveNet's prewarm count
  // (model.cpp: mPrewarmSamples starts at 1 when there's no condition DSP), so the
  // fast path warms up by exactly the same number of samples as the model it replaces.
  int prewarm = 1;
  for (int i = 0; i < kNumLayers; i++)
    prewarm += _layers[i].max_lookback;
  prewarm += kHeadKernelSize - 1;
  _prewarm_samples = prewarm;

  SetMaxBufferSize(0); // Allocate storage before the caller sets its maximum block size.
}

// -----------------------------------------------------------------------------
// Weight loader
//
// Reproduces the generic path's weight-reading order exactly:
//   - LayerArray::set_weights_:
//       _rechannel (Conv1x1 1 -> Channels, no bias)
//       for each layer:
//           _conv (Conv1D Channels -> Bottleneck, K × C × B + B bias)
//           _input_mixin (Conv1x1 1 -> Bottleneck, no bias)
//           _layer1x1 (Conv1x1 Bottleneck -> Channels, with bias)
//       _head_rechannel (Conv1D Bottleneck -> 1, K=16, bias)
//
// Generic Conv1D loader order: for i in out_ch: for j in in_ch: for k in taps.
// Generic Conv1x1 loader order: for i in out_ch: for j in in_ch.
// We permute into column-major per-tap storage while reading.
// -----------------------------------------------------------------------------
template <int Channels>
void A2FastModel<Channels>::_load_weights(std::vector<float>& weights)
{
  auto it = weights.begin();
  const auto end = weights.end();

  auto take = [&]() -> float {
    if (it == end)
      throw std::runtime_error("A2FastModel: weight stream exhausted");
    return *it++;
  };

  // Rechannel: 1 -> Channels, no bias. Read order: for i in Channels: for j in 1.
  for (int i = 0; i < Channels; i++)
    _rechannel_w[i] = take();

  for (int li = 0; li < kNumLayers; li++)
  {
    Layer& L = _layers[li];
    const int K = L.kernel_size;

    // Conv1D: Channels -> Bottleneck, kernel=K, bias.
    // Read order: for i in Bottleneck: for j in Channels: for k in K.
    // Store at conv_w[k * C * B + j * B + i] (col-major (B × C) per tap).
    for (int i = 0; i < Channels; i++) // row (out)
    {
      for (int j = 0; j < Channels; j++) // col (in)
      {
        for (int k = 0; k < K; k++)
        {
          L.conv_w[k * Channels * Channels + j * Channels + i] = take();
        }
      }
    }
    for (int i = 0; i < Channels; i++)
      L.conv_b[i] = take();

    // Input mixin: 1 -> Bottleneck, no bias. Read order: for i in Bottleneck: for j in 1.
    for (int i = 0; i < Channels; i++)
      L.mixin_w[i] = take();

    // layer1x1: Bottleneck -> Channels, with bias. Read order: for i in Channels: for j in Bottleneck.
    // Store at l1x1_w[j * Channels + i] (col-major Channels × Bottleneck).
    for (int i = 0; i < Channels; i++) // row (out = Channels)
    {
      for (int j = 0; j < Channels; j++) // col (in = Bottleneck)
      {
        L.l1x1_w[j * Channels + i] = take();
      }
    }
    for (int i = 0; i < Channels; i++)
      L.l1x1_b[i] = take();
  }

  // Head rechannel: Bottleneck -> 1, kernel=16, bias.
  // Read order: for i in 1: for j in Bottleneck: for k in 16.
  // Store at _head_w[k][j] (row=0 since out=1, column-major => just Channels floats per tap).
  for (int j = 0; j < Channels; j++)
  {
    for (int k = 0; k < kHeadKernelSize; k++)
    {
      _head_w[k][j] = take();
    }
  }
  _head_b = take();

  // Matches WaveNet::set_weights_: the last value in the stream is head_scale.
  _head_scale = take();

  if (it != end)
  {
    std::stringstream ss;
    ss << "A2FastModel: weight stream has " << std::distance(it, end) << " trailing bytes";
    throw std::runtime_error(ss.str());
  }
}

// -----------------------------------------------------------------------------
// Buffer sizing
// -----------------------------------------------------------------------------
namespace
{
// Smallest power of 2 >= v (v > 0).
int next_pow2(int v)
{
  int p = 1;
  while (p < v)
    p <<= 1;
  return p;
}
} // namespace

template <int Channels>
void A2FastModel<Channels>::SetMaxBufferSize(int maxBufferSize)
{
  DSP::SetMaxBufferSize(maxBufferSize);
  _chunk_size = maxBufferSize > 0 ? std::min(maxBufferSize, kProcessChunkSize) : kProcessChunkSize;

  // Constructor allocation covers every logical chunk and ring size used here.
  _layer_in.resize(static_cast<size_t>(Channels) * _chunk_size);
  _head_sum.resize(static_cast<size_t>(Channels) * _chunk_size);
  _z.resize(static_cast<size_t>(Channels) * _chunk_size);
  _cond.resize(_chunk_size);
  _head_out.resize(_chunk_size);

  for (auto& L : _layers)
  {
  #if NAM_A2_RING_MODE == 1
    L.pow2_size = next_pow2(L.max_lookback + _chunk_size);
    L.pow2_mask = L.pow2_size - 1;
    L.history.resize(static_cast<size_t>(Channels) * (L.pow2_size + _chunk_size));
    L.write_pos = L.max_lookback;
  #else
    L.history_cols = 2 * L.max_lookback + _chunk_size;
    L.history.resize(static_cast<size_t>(Channels) * L.history_cols);
    L.write_pos = L.max_lookback;
  #endif
    std::fill(L.history.begin(), L.history.end(), 0.0f);
  }

  const int head_lookback = kHeadKernelSize - 1;
  #if NAM_A2_RING_MODE == 1
  _head_pow2_size = next_pow2(head_lookback + _chunk_size);
  _head_pow2_mask = _head_pow2_size - 1;
  _head_history.resize(static_cast<size_t>(Channels) * (_head_pow2_size + _chunk_size));
  _head_write_pos = head_lookback;
  #else
  _head_history_cols = 2 * head_lookback + _chunk_size;
  _head_history.resize(static_cast<size_t>(Channels) * _head_history_cols);
  _head_write_pos = head_lookback;
  #endif
  std::fill(_head_history.begin(), _head_history.end(), 0.0f);
}

// -----------------------------------------------------------------------------
// Prewarm-state cache
//
// Processing a constant for a full receptive field leaves every convolution
// history constant in time. Keep one Channels-wide column from each layer and
// the head so later prewarms can rebuild the complete histories directly.
// -----------------------------------------------------------------------------
template <int Channels>
void A2FastModel<Channels>::prewarm(const NAM_SAMPLE* constantInput, NAM_SAMPLE* constantOutput)
{
  if (GetMaxBufferSize() == 0)
    SetMaxBufferSize(NAM_DEFAULT_MAX_BUFFER_SIZE);

  const NAM_SAMPLE input = constantInput == nullptr ? 0.0 : constantInput[0];
  if (_has_cached_prewarm_state && input == _cached_prewarm_input)
    PrewarmFromCache();
  else
  {
    std::array<NAM_SAMPLE, kProcessChunkSize> input_block;
    std::array<NAM_SAMPLE, kProcessChunkSize> output_block;
    std::fill_n(input_block.data(), _chunk_size, input);
    for (int remaining = _prewarm_samples; remaining > 0; remaining -= _chunk_size)
      ProcessChunk(input_block.data(), output_block.data(), _chunk_size);
    _cached_prewarm_output = output_block[_chunk_size - 1];
    CacheStateAsPrewarmed();
    _cached_prewarm_input = input;
  }

  if (constantOutput != nullptr)
    constantOutput[0] = _cached_prewarm_output;
}

template <int Channels>
void A2FastModel<Channels>::PrewarmFromCache()
{
  for (auto& L : _layers)
  {
    const size_t columns = L.history.size() / Channels;
  #if NAM_A2_NEON
    if constexpr (Channels == 3)
    {
      for (size_t c = 0; c < 3; ++c)
        std::fill_n(L.history.data() + c * columns, columns, L.cached_prewarm_state[c]);
    }
    else
  #endif
    {
      for (size_t column = 0; column < columns; column++)
      {
        std::copy(L.cached_prewarm_state.begin(), L.cached_prewarm_state.end(),
                  L.history.begin() + static_cast<std::ptrdiff_t>(column * Channels));
      }
    }
    L.write_pos = L.max_lookback;
  }

  const size_t head_columns = _head_history.size() / Channels;
  #if NAM_A2_NEON
  if constexpr (Channels == 3)
  {
    for (size_t c = 0; c < 3; ++c)
      std::fill_n(_head_history.data() + c * head_columns, head_columns, _cached_head_prewarm_state[c]);
  }
  else
  #endif
  {
    for (size_t column = 0; column < head_columns; column++)
    {
      std::copy(_cached_head_prewarm_state.begin(), _cached_head_prewarm_state.end(),
                _head_history.begin() + static_cast<std::ptrdiff_t>(column * Channels));
    }
  }
  _head_write_pos = kHeadKernelSize - 1;
}

template <int Channels>
void A2FastModel<Channels>::CacheStateAsPrewarmed()
{
  for (auto& L : _layers)
  {
  #if NAM_A2_RING_MODE == 1
    const int last_column = (L.write_pos - 1) & L.pow2_mask;
  #else
    const int last_column = L.write_pos - 1;
  #endif
  #if NAM_A2_NEON
    if constexpr (Channels == 3)
    {
      const size_t columns = L.history.size() / 3;
      for (size_t c = 0; c < 3; ++c)
        L.cached_prewarm_state[c] = L.history[c * columns + static_cast<size_t>(last_column)];
    }
    else
  #endif
    {
      std::copy_n(L.history.begin() + static_cast<std::ptrdiff_t>(last_column * Channels), Channels,
                  L.cached_prewarm_state.begin());
    }
  }

  #if NAM_A2_RING_MODE == 1
  const int last_head_column = (_head_write_pos - 1) & _head_pow2_mask;
  #else
  const int last_head_column = _head_write_pos - 1;
  #endif
  #if NAM_A2_NEON
  if constexpr (Channels == 3)
  {
    const size_t head_columns = _head_history.size() / 3;
    for (size_t c = 0; c < 3; ++c)
      _cached_head_prewarm_state[c] = _head_history[c * head_columns + static_cast<size_t>(last_head_column)];
  }
  else
  #endif
  {
    std::copy_n(_head_history.begin() + static_cast<std::ptrdiff_t>(last_head_column * Channels), Channels,
                _cached_head_prewarm_state.begin());
  }
  _has_cached_prewarm_state = true;
}

// -----------------------------------------------------------------------------
// Ring-write helpers.
//   Mode 1: pow2 + tail mirror. Update the mirror only where the ring changed.
//   Mode 0: linear with periodic memmove rewind. When write_pos nears the
//   end of history, memmove the trailing max_lookback cols back to offset 0
//   and reset write_pos. That memmove is the jitter spike we're measuring.
// -----------------------------------------------------------------------------
  #if NAM_A2_RING_MODE == 1
template <int Channels>
inline int A2FastModel<Channels>::WriteMirroredRing(float* history, const float* input, int ring_size, int write_pos,
                                                  int num_frames) const
{
  const int first = std::min(num_frames, ring_size - write_pos);
    #if NAM_A2_NEON
  if constexpr (Channels == 3)
  {
    // Planar layout: 3 contiguous channel planes of (ring_size + _chunk_size) floats.
    const size_t ring_stride = static_cast<size_t>(ring_size + _chunk_size);
    const size_t in_stride = static_cast<size_t>(_chunk_size);
    const size_t first_bytes = static_cast<size_t>(first) * sizeof(float);
    const int mirror_first = (write_pos < _chunk_size) ? std::min(first, _chunk_size - write_pos) : 0;
    const size_t mirror_first_bytes = static_cast<size_t>(mirror_first) * sizeof(float);
    const size_t wrap_bytes = static_cast<size_t>(num_frames - first) * sizeof(float);
    for (size_t c = 0; c < 3; ++c)
    {
      float* const dst = history + c * ring_stride;
      float* const mirror = dst + ring_size;
      const float* const src = input + c * in_stride;
      std::memcpy(dst + write_pos, src, first_bytes);
      if (mirror_first > 0)
        std::memcpy(mirror + write_pos, src, mirror_first_bytes);
      if (first < num_frames)
      {
        const float* const wrapped_src = src + first;
        std::memcpy(dst, wrapped_src, wrap_bytes);
        std::memcpy(mirror, wrapped_src, wrap_bytes);
      }
    }
    return (write_pos + num_frames) & (ring_size - 1);
  }
    #endif
  const size_t start = static_cast<size_t>(write_pos) * Channels;
  float* const mirror = history + static_cast<size_t>(ring_size) * Channels;
  std::memcpy(history + start, input, static_cast<size_t>(first) * Channels * sizeof(float));
  if (write_pos < _chunk_size)
    std::memcpy(mirror + start, input,
                static_cast<size_t>(std::min(first, _chunk_size - write_pos)) * Channels * sizeof(float));
  if (first < num_frames)
  {
    const float* const wrapped_input = input + static_cast<size_t>(first) * Channels;
    const size_t bytes = static_cast<size_t>(num_frames - first) * Channels * sizeof(float);
    std::memcpy(history, wrapped_input, bytes);
    std::memcpy(mirror, wrapped_input, bytes);
  }
  return (write_pos + num_frames) & (ring_size - 1);
}
  #endif

template <int Channels>
void A2FastModel<Channels>::_ring_write(Layer& L, int num_frames)
{
  #if NAM_A2_RING_MODE == 1
  L.write_pos = WriteMirroredRing(L.history.data(), _layer_in.data(), L.pow2_size, L.write_pos, num_frames);
  #else
    #if NAM_A2_NEON
  if constexpr (Channels == 3)
  {
    const size_t ring_stride = static_cast<size_t>(L.history_cols);
    const size_t in_stride = static_cast<size_t>(_chunk_size);
    if (L.write_pos + num_frames > L.history_cols)
    {
      const int keep = L.max_lookback;
      for (size_t c = 0; c < 3; ++c)
      {
        float* const dst = L.history.data() + c * ring_stride;
        std::memmove(dst, dst + (L.write_pos - keep), static_cast<size_t>(keep) * sizeof(float));
      }
      L.write_pos = keep;
    }
    for (size_t c = 0; c < 3; ++c)
    {
      std::memcpy(L.history.data() + c * ring_stride + L.write_pos, _layer_in.data() + c * in_stride,
                  static_cast<size_t>(num_frames) * sizeof(float));
    }
    L.write_pos += num_frames;
    return;
  }
    #endif
  if (L.write_pos + num_frames > L.history_cols)
  {
    const int keep = L.max_lookback;
    std::memmove(L.history.data(), L.history.data() + static_cast<size_t>(L.write_pos - keep) * Channels,
                 static_cast<size_t>(keep) * Channels * sizeof(float));
    L.write_pos = keep;
  }
  std::memcpy(L.history.data() + static_cast<size_t>(L.write_pos) * Channels, _layer_in.data(),
              static_cast<size_t>(num_frames) * Channels * sizeof(float));
  L.write_pos += num_frames;
  #endif
}

template <int Channels>
void A2FastModel<Channels>::_head_ring_write(int num_frames)
{
  #if NAM_A2_RING_MODE == 1
  _head_write_pos = WriteMirroredRing(_head_history.data(), _head_sum.data(), _head_pow2_size, _head_write_pos,
                                      num_frames);
  #else
  const int keep = kHeadKernelSize - 1;
    #if NAM_A2_NEON
  if constexpr (Channels == 3)
  {
    const size_t ring_stride = static_cast<size_t>(_head_history_cols);
    const size_t in_stride = static_cast<size_t>(_chunk_size);
    if (_head_write_pos + num_frames > _head_history_cols)
    {
      for (size_t c = 0; c < 3; ++c)
      {
        float* const dst = _head_history.data() + c * ring_stride;
        std::memmove(dst, dst + (_head_write_pos - keep), static_cast<size_t>(keep) * sizeof(float));
      }
      _head_write_pos = keep;
    }
    for (size_t c = 0; c < 3; ++c)
    {
      std::memcpy(_head_history.data() + c * ring_stride + _head_write_pos, _head_sum.data() + c * in_stride,
                  static_cast<size_t>(num_frames) * sizeof(float));
    }
    _head_write_pos += num_frames;
    return;
  }
    #endif
  if (_head_write_pos + num_frames > _head_history_cols)
  {
    std::memmove(_head_history.data(), _head_history.data() + static_cast<size_t>(_head_write_pos - keep) * Channels,
                 static_cast<size_t>(keep) * Channels * sizeof(float));
    _head_write_pos = keep;
  }
  std::memcpy(_head_history.data() + static_cast<size_t>(_head_write_pos) * Channels, _head_sum.data(),
              static_cast<size_t>(num_frames) * Channels * sizeof(float));
  _head_write_pos += num_frames;
  #endif
}

// -----------------------------------------------------------------------------
// Per-layer forward pass. Reads current _layer_in, writes back into _layer_in
// after applying dilated conv + mixin + LeakyReLU + layer1x1 residual, and
// accumulates activations into _head_sum.
// -----------------------------------------------------------------------------
// Compile-time-specialized per-layer kernel. KernelSize is a template param
// so the K tap loop + per-tap weight offsets become compile-time constants;
// clang fully unrolls and can schedule FMAs across taps. Called from the
// runtime dispatcher below for each A2 kernel size (6 and 15).
  #if NAM_A2_NEON
// Register-resident 3x3 fused planar tile over Groups * 4 frames (zero _z traffic,
// zero ld3/st3 permute overhead). Channels are stored as 3 contiguous planes.
template <int KernelSize, int Groups>
inline void a2_ch3_tile_neon(const float* const (&tap_ptrs)[KernelSize], size_t hist_stride,
                             const float* NAM_RESTRICT w_base, const float* NAM_RESTRICT conv_b,
                             const float* NAM_RESTRICT mixin_w, const float* NAM_RESTRICT l1x1_w,
                             const float* NAM_RESTRICT l1x1_b, const float* NAM_RESTRICT cond,
                             float* NAM_RESTRICT hsum_ptr, float* NAM_RESTRICT lin_ptr, size_t buf_stride, int f,
                             bool is_first, bool is_last)
{
  const float32x4_t cb0 = vdupq_n_f32(conv_b[0]);
  const float32x4_t cb1 = vdupq_n_f32(conv_b[1]);
  const float32x4_t cb2 = vdupq_n_f32(conv_b[2]);
  float32x4_t a0[Groups];
  float32x4_t a1[Groups];
  float32x4_t a2[Groups];
  for (int g = 0; g < Groups; ++g)
  {
    a0[g] = cb0;
    a1[g] = cb1;
    a2[g] = cb2;
  }

  for (int k = 0; k < KernelSize; ++k)
  {
    const float* p0 = tap_ptrs[k] + f;
    const float* p1 = p0 + hist_stride;
    const float* p2 = p1 + hist_stride;
    const float* wk = w_base + static_cast<size_t>(k) * 9;
    #if defined(__GNUC__) || defined(__clang__)
    if (k + 1 < KernelSize)
    {
      const float* n0 = tap_ptrs[k + 1] + f;
      __builtin_prefetch(n0, 0, 0);
      __builtin_prefetch(n0 + hist_stride, 0, 0);
      __builtin_prefetch(n0 + 2 * hist_stride, 0, 0);
    }
    #endif
    const float32x4_t w0 = vld1q_f32(wk);
    const float32x4_t w1 = vld1q_f32(wk + 4);
    const float w8 = wk[8];
    for (int g = 0; g < Groups; ++g)
    {
      const float32x4_t h0 = vld1q_f32(p0 + g * 4);
      const float32x4_t h1 = vld1q_f32(p1 + g * 4);
      const float32x4_t h2 = vld1q_f32(p2 + g * 4);
      a0[g] = vfmaq_laneq_f32(a0[g], h0, w0, 0);
      a1[g] = vfmaq_laneq_f32(a1[g], h0, w0, 1);
      a2[g] = vfmaq_laneq_f32(a2[g], h0, w0, 2);
      a0[g] = vfmaq_laneq_f32(a0[g], h1, w0, 3);
      a1[g] = vfmaq_laneq_f32(a1[g], h1, w1, 0);
      a2[g] = vfmaq_laneq_f32(a2[g], h1, w1, 1);
      a0[g] = vfmaq_laneq_f32(a0[g], h2, w1, 2);
      a1[g] = vfmaq_laneq_f32(a1[g], h2, w1, 3);
      a2[g] = vfmaq_n_f32(a2[g], h2, w8);
    }
  }

  // Mixin (cond_size == 1) + branchless LeakyReLU(0.01) + head_sum accumulate
  const float mw0 = mixin_w[0];
  const float mw1 = mixin_w[1];
  const float mw2 = mixin_w[2];
  const float32x4_t slope_v = vdupq_n_f32(kLeakySlope);
  float* const hs0 = hsum_ptr + f;
  float* const hs1 = hs0 + buf_stride;
  float* const hs2 = hs1 + buf_stride;
  for (int g = 0; g < Groups; ++g)
  {
    const float32x4_t cv = vld1q_f32(cond + f + g * 4);
    a0[g] = vfmaq_n_f32(a0[g], cv, mw0);
    a1[g] = vfmaq_n_f32(a1[g], cv, mw1);
    a2[g] = vfmaq_n_f32(a2[g], cv, mw2);
    a0[g] = vmaxq_f32(a0[g], vmulq_f32(a0[g], slope_v));
    a1[g] = vmaxq_f32(a1[g], vmulq_f32(a1[g], slope_v));
    a2[g] = vmaxq_f32(a2[g], vmulq_f32(a2[g], slope_v));

    if (is_first)
    {
      vst1q_f32(hs0 + g * 4, a0[g]);
      vst1q_f32(hs1 + g * 4, a1[g]);
      vst1q_f32(hs2 + g * 4, a2[g]);
    }
    else
    {
      vst1q_f32(hs0 + g * 4, vaddq_f32(vld1q_f32(hs0 + g * 4), a0[g]));
      vst1q_f32(hs1 + g * 4, vaddq_f32(vld1q_f32(hs1 + g * 4), a1[g]));
      vst1q_f32(hs2 + g * 4, vaddq_f32(vld1q_f32(hs2 + g * 4), a2[g]));
    }
  }

  // 3x3 layer1x1 residual (skipped on final layer since _layer_in is unused after)
  if (!is_last)
  {
    const float32x4_t lw0 = vld1q_f32(l1x1_w);
    const float32x4_t lw1 = vld1q_f32(l1x1_w + 4);
    const float lw8 = l1x1_w[8];
    const float32x4_t lb0 = vdupq_n_f32(l1x1_b[0]);
    const float32x4_t lb1 = vdupq_n_f32(l1x1_b[1]);
    const float32x4_t lb2 = vdupq_n_f32(l1x1_b[2]);
    float* const lp0 = lin_ptr + f;
    float* const lp1 = lp0 + buf_stride;
    float* const lp2 = lp1 + buf_stride;
    for (int g = 0; g < Groups; ++g)
    {
      float32x4_t o0 = vaddq_f32(vld1q_f32(lp0 + g * 4), lb0);
      float32x4_t o1 = vaddq_f32(vld1q_f32(lp1 + g * 4), lb1);
      float32x4_t o2 = vaddq_f32(vld1q_f32(lp2 + g * 4), lb2);
      o0 = vfmaq_laneq_f32(o0, a0[g], lw0, 0);
      o1 = vfmaq_laneq_f32(o1, a0[g], lw0, 1);
      o2 = vfmaq_laneq_f32(o2, a0[g], lw0, 2);
      o0 = vfmaq_laneq_f32(o0, a1[g], lw0, 3);
      o1 = vfmaq_laneq_f32(o1, a1[g], lw1, 0);
      o2 = vfmaq_laneq_f32(o2, a1[g], lw1, 1);
      o0 = vfmaq_laneq_f32(o0, a2[g], lw1, 2);
      o1 = vfmaq_laneq_f32(o1, a2[g], lw1, 3);
      o2 = vfmaq_n_f32(o2, a2[g], lw8);
      vst1q_f32(lp0 + g * 4, o0);
      vst1q_f32(lp1 + g * 4, o1);
      vst1q_f32(lp2 + g * 4, o2);
    }
  }
}

// Register-resident 8x8 layer1x1 residual add over 4 frames (zero z_buf memory traffic).
inline void a2_ch8_l1x1_tile4_neon(const float32x4_t z[4][2], const float* NAM_RESTRICT l1x1_w, const float32x4_t lb0,
                                   const float32x4_t lb1, float* NAM_RESTRICT lin)
{
  float32x4_t o00 = vaddq_f32(vld1q_f32(lin), lb0);
  float32x4_t o01 = vaddq_f32(vld1q_f32(lin + 4), lb1);
  float32x4_t o10 = vaddq_f32(vld1q_f32(lin + 8), lb0);
  float32x4_t o11 = vaddq_f32(vld1q_f32(lin + 12), lb1);
  float32x4_t o20 = vaddq_f32(vld1q_f32(lin + 16), lb0);
  float32x4_t o21 = vaddq_f32(vld1q_f32(lin + 20), lb1);
  float32x4_t o30 = vaddq_f32(vld1q_f32(lin + 24), lb0);
  float32x4_t o31 = vaddq_f32(vld1q_f32(lin + 28), lb1);

    #define NAM_A2_L1X1_STEP(HALF, U_BASE, LANE)                              \
      do                                                                      \
      {                                                                       \
        const float32x4_t w0 = vld1q_f32(l1x1_w + ((U_BASE) + (LANE)) * 8);   \
        const float32x4_t w1 = vld1q_f32(l1x1_w + ((U_BASE) + (LANE)) * 8 + 4); \
        o00 = vfmaq_laneq_f32(o00, w0, z[0][HALF], LANE);                     \
        o01 = vfmaq_laneq_f32(o01, w1, z[0][HALF], LANE);                     \
        o10 = vfmaq_laneq_f32(o10, w0, z[1][HALF], LANE);                     \
        o11 = vfmaq_laneq_f32(o11, w1, z[1][HALF], LANE);                     \
        o20 = vfmaq_laneq_f32(o20, w0, z[2][HALF], LANE);                     \
        o21 = vfmaq_laneq_f32(o21, w1, z[2][HALF], LANE);                     \
        o30 = vfmaq_laneq_f32(o30, w0, z[3][HALF], LANE);                     \
        o31 = vfmaq_laneq_f32(o31, w1, z[3][HALF], LANE);                     \
      } while (0)

  NAM_A2_L1X1_STEP(0, 0, 0);
  NAM_A2_L1X1_STEP(0, 0, 1);
  NAM_A2_L1X1_STEP(0, 0, 2);
  NAM_A2_L1X1_STEP(0, 0, 3);
  NAM_A2_L1X1_STEP(1, 4, 0);
  NAM_A2_L1X1_STEP(1, 4, 1);
  NAM_A2_L1X1_STEP(1, 4, 2);
  NAM_A2_L1X1_STEP(1, 4, 3);
    #undef NAM_A2_L1X1_STEP

  vst1q_f32(lin, o00);
  vst1q_f32(lin + 4, o01);
  vst1q_f32(lin + 8, o10);
  vst1q_f32(lin + 12, o11);
  vst1q_f32(lin + 16, o20);
  vst1q_f32(lin + 20, o21);
  vst1q_f32(lin + 24, o30);
  vst1q_f32(lin + 28, o31);
}
  #endif // NAM_A2_NEON

template <int Channels>
template <int KernelSize>
void A2FastModel<Channels>::_layer_forward_k(Layer& L, const float* cond, int num_frames, bool is_first, bool is_last)
{
  constexpr int K = KernelSize;
  const int D = L.dilation;
  // Physical ring position of this block's first frame, offset by `taps_back *
  // D` samples into the past. In pow2 mode the position is wrapped by mask and
  // reads spanning the wrap land in the tail mirror; in linear mode write_pos
  // is monotonic and arithmetic is plain.
  #if NAM_A2_RING_MODE == 1
  const int mask = L.pow2_mask;
  auto tap_base_phys = [&](int taps_back) { return (L.write_pos - num_frames - taps_back * D) & mask; };
  #else
  const int base = L.write_pos - num_frames;
  auto tap_base_phys = [&](int taps_back) { return base - taps_back * D; };
  #endif

  // Two conv strategies, dispatched at compile time on Channels:
  //
  //   - Channels <= 4 (A2-Lite): full-block tap-major. The z accumulator lives
  //     in the heap buffer across all taps, and for each tap the inner f-loop
  //     iterates over all num_frames. This gives clang frame-level
  //     parallelism — it vectorizes across 4 frames at a time, which matters
  //     more than weight-reload cost when the b-loop (3 wide) can't saturate
  //     NEON lanes on its own.
  //
  //   - Channels >= 8 (A2-Full): frame-tiled tap-major with T=4. ztile
  //     stays in NEON registers across all K taps, amortizing weight loads
  //     over 4 frames — equivalent to what a GEMM kernel does. Weight reuse
  //     matters here because the b-loop (8 wide) already saturates SIMD, so
  //     frame-level parallelism gives no extra headroom. The 1x1 residual is
  //     also tiled over the same T=4 frames so W1x1 loads are amortized.

  if constexpr (Channels == 3)
  {
  #if NAM_A2_NEON
    // Fused AArch64 NEON planar T=16 (4 x 4-frame) CH=3 layer kernel:
    // conv -> mixin -> LeakyReLU -> head_sum -> 3x3 layer1x1 residual, all in
    // registers with plain 128-bit planar loads and zero _z memory traffic.
    const size_t hist_stride = L.history.size() / 3;
    const size_t buf_stride = static_cast<size_t>(_chunk_size);
    const float* tap_ptrs[K];
    for (int k = 0; k < K; ++k)
      tap_ptrs[k] = L.history.data() + tap_base_phys(K - 1 - k);

    const float* NAM_RESTRICT w_base = L.conv_w.data();
    const float* NAM_RESTRICT conv_b = L.conv_b.data();
    const float* NAM_RESTRICT mixin_w = L.mixin_w.data();
    const float* NAM_RESTRICT l1x1_w = L.l1x1_w.data();
    const float* NAM_RESTRICT l1x1_b = L.l1x1_b.data();
    float* NAM_RESTRICT hsum_ptr = _head_sum.data();
    float* NAM_RESTRICT lin_ptr = _layer_in.data();

    int f = 0;
    for (; f + 16 <= num_frames; f += 16)
    {
      a2_ch3_tile_neon<K, 4>(tap_ptrs, hist_stride, w_base, conv_b, mixin_w, l1x1_w, l1x1_b, cond, hsum_ptr, lin_ptr,
                             buf_stride, f, is_first, is_last);
    }
    for (; f + 4 <= num_frames; f += 4)
    {
      a2_ch3_tile_neon<K, 1>(tap_ptrs, hist_stride, w_base, conv_b, mixin_w, l1x1_w, l1x1_b, cond, hsum_ptr, lin_ptr,
                             buf_stride, f, is_first, is_last);
    }
    for (; f < num_frames; ++f)
    {
      float a0 = conv_b[0];
      float a1 = conv_b[1];
      float a2 = conv_b[2];
      for (int k = 0; k < K; ++k)
      {
        const float* p0 = tap_ptrs[k] + f;
        const float s0 = p0[0];
        const float s1 = p0[hist_stride];
        const float s2 = p0[2 * hist_stride];
        const float* wk = w_base + static_cast<size_t>(k) * 9;
        a0 += wk[0] * s0 + wk[3] * s1 + wk[6] * s2;
        a1 += wk[1] * s0 + wk[4] * s1 + wk[7] * s2;
        a2 += wk[2] * s0 + wk[5] * s1 + wk[8] * s2;
      }
      const float cf = cond[f];
      a0 += mixin_w[0] * cf;
      a1 += mixin_w[1] * cf;
      a2 += mixin_w[2] * cf;
      a0 = (a0 >= 0.0f) ? a0 : a0 * kLeakySlope;
      a1 = (a1 >= 0.0f) ? a1 : a1 * kLeakySlope;
      a2 = (a2 >= 0.0f) ? a2 : a2 * kLeakySlope;
      if (is_first)
      {
        hsum_ptr[f] = a0;
        hsum_ptr[buf_stride + f] = a1;
        hsum_ptr[2 * buf_stride + f] = a2;
      }
      else
      {
        hsum_ptr[f] += a0;
        hsum_ptr[buf_stride + f] += a1;
        hsum_ptr[2 * buf_stride + f] += a2;
      }
      if (!is_last)
      {
        lin_ptr[f] += l1x1_b[0] + l1x1_w[0] * a0 + l1x1_w[3] * a1 + l1x1_w[6] * a2;
        lin_ptr[buf_stride + f] += l1x1_b[1] + l1x1_w[1] * a0 + l1x1_w[4] * a1 + l1x1_w[7] * a2;
        lin_ptr[2 * buf_stride + f] += l1x1_b[2] + l1x1_w[2] * a0 + l1x1_w[5] * a1 + l1x1_w[8] * a2;
      }
    }
  #else
    (void)is_first;
    (void)is_last;
    // Inner 3x3 GEMV fully unrolled: all 9 weights lifted into named consts
    // before the frame loop, the c-reduction kept in scalar temps a0/a1/a2 so
    // the compiler keeps them in FP registers across the frame loop. Mirrors
    // the nam2c --fused structure.
    float* z = _z.data();

    // Tap 0: seed z with conv_b (saves the memset-to-zero pass) and fold in
    // the first tap's FMAs.
    {
      const float* wk = &L.conv_w[0];
      const int tap_base = tap_base_phys(K - 1);
      const float w0 = wk[0], w1 = wk[1], w2 = wk[2];
      const float w3 = wk[3], w4 = wk[4], w5 = wk[5];
      const float w6 = wk[6], w7 = wk[7], w8 = wk[8];
      const float cb0 = L.conv_b[0], cb1 = L.conv_b[1], cb2 = L.conv_b[2];
      for (int f = 0; f < num_frames; f++)
      {
        const float* src = &L.history[static_cast<size_t>(tap_base + f) * 3];
        float a0 = cb0 + w0 * src[0];
        float a1 = cb1 + w1 * src[0];
        float a2 = cb2 + w2 * src[0];
        a0 += w3 * src[1];
        a1 += w4 * src[1];
        a2 += w5 * src[1];
        a0 += w6 * src[2];
        a1 += w7 * src[2];
        a2 += w8 * src[2];
        float* zf = z + static_cast<size_t>(f) * 3;
        zf[0] = a0;
        zf[1] = a1;
        zf[2] = a2;
      }
    }

    // Taps 1..K-2: accumulate into z with the same unrolled inner kernel.
    for (int k = 1; k < K - 1; k++)
    {
      const float* wk = &L.conv_w[static_cast<size_t>(k) * 9];
      const int tap_base = tap_base_phys(K - 1 - k);
      const float w0 = wk[0], w1 = wk[1], w2 = wk[2];
      const float w3 = wk[3], w4 = wk[4], w5 = wk[5];
      const float w6 = wk[6], w7 = wk[7], w8 = wk[8];
      for (int f = 0; f < num_frames; f++)
      {
        const float* src = &L.history[static_cast<size_t>(tap_base + f) * 3];
        float* zf = z + static_cast<size_t>(f) * 3;
        float a0 = zf[0] + w0 * src[0];
        float a1 = zf[1] + w1 * src[0];
        float a2 = zf[2] + w2 * src[0];
        a0 += w3 * src[1];
        a1 += w4 * src[1];
        a2 += w5 * src[1];
        a0 += w6 * src[2];
        a1 += w7 * src[2];
        a2 += w8 * src[2];
        zf[0] = a0;
        zf[1] = a1;
        zf[2] = a2;
      }
    }

    // Final tap (K-1, offset 0) fully inlined with the post-conv tail.
    // Everything runs on register-resident scalars:
    //   conv tap K-1 -> mixin -> LeakyReLU -> head_sum += -> layer1x1 residual.
    const float* wk_last = &L.conv_w[static_cast<size_t>(K - 1) * 9];
    const int tap_base_last = tap_base_phys(0);
    const float cw0 = wk_last[0], cw1 = wk_last[1], cw2 = wk_last[2];
    const float cw3 = wk_last[3], cw4 = wk_last[4], cw5 = wk_last[5];
    const float cw6 = wk_last[6], cw7 = wk_last[7], cw8 = wk_last[8];
    const float mw0 = L.mixin_w[0], mw1 = L.mixin_w[1], mw2 = L.mixin_w[2];
    // layer1x1 col-major: lw[b*3 + c] is weight from bottleneck b to output c.
    const float lw00 = L.l1x1_w[0], lw01 = L.l1x1_w[1], lw02 = L.l1x1_w[2];
    const float lw10 = L.l1x1_w[3], lw11 = L.l1x1_w[4], lw12 = L.l1x1_w[5];
    const float lw20 = L.l1x1_w[6], lw21 = L.l1x1_w[7], lw22 = L.l1x1_w[8];
    const float lb0 = L.l1x1_b[0], lb1 = L.l1x1_b[1], lb2 = L.l1x1_b[2];
    for (int f = 0; f < num_frames; f++)
    {
      const float* src = &L.history[static_cast<size_t>(tap_base_last + f) * 3];
      const float* zf_mem = z + static_cast<size_t>(f) * 3;
      // Final tap GEMV.
      float a0 = zf_mem[0] + cw0 * src[0];
      float a1 = zf_mem[1] + cw1 * src[0];
      float a2 = zf_mem[2] + cw2 * src[0];
      a0 += cw3 * src[1];
      a1 += cw4 * src[1];
      a2 += cw5 * src[1];
      a0 += cw6 * src[2];
      a1 += cw7 * src[2];
      a2 += cw8 * src[2];
      // Mixin + LeakyReLU.
      const float cf = cond[f];
      a0 += mw0 * cf;
      a1 += mw1 * cf;
      a2 += mw2 * cf;
      a0 = (a0 >= 0.0f) ? a0 : a0 * kLeakySlope;
      a1 = (a1 >= 0.0f) ? a1 : a1 * kLeakySlope;
      a2 = (a2 >= 0.0f) ? a2 : a2 * kLeakySlope;
      // Head sum accumulate.
      float* hsum = &_head_sum[static_cast<size_t>(f) * 3];
      hsum[0] += a0;
      hsum[1] += a1;
      hsum[2] += a2;
      // layer1x1 residual.
      float* lin = &_layer_in[static_cast<size_t>(f) * 3];
      lin[0] += lb0 + lw00 * a0 + lw10 * a1 + lw20 * a2;
      lin[1] += lb1 + lw01 * a0 + lw11 * a1 + lw21 * a2;
      lin[2] += lb2 + lw02 * a0 + lw12 * a1 + lw22 * a2;
    }
  #endif // NAM_A2_NEON
  }
  else
  {
  #if NAM_A2_NEON
    // Fused AArch64 NEON T=8 CH=8 layer kernel:
    //   conv (all K taps, 8 frames in 16 NEON accumulators) -> mixin ->
    //   LeakyReLU(0.01) -> head_sum accumulate -> 8x8 layer1x1 residual add,
    // all completely in registers with zero _z memory traffic.
    static_assert(Channels == 8, "A2FastModel NEON kernel expects Channels == 8");
    const float* tap_ptrs[K];
    for (int k = 0; k < K; ++k)
      tap_ptrs[k] = L.history.data() + static_cast<size_t>(tap_base_phys(K - 1 - k)) * 8;

    const float* NAM_RESTRICT w_base = L.conv_w.data();
    const float* NAM_RESTRICT l1x1_w = L.l1x1_w.data();
    const float* NAM_RESTRICT conv_b = L.conv_b.data();
    const float* NAM_RESTRICT mixin_w = L.mixin_w.data();
    const float* NAM_RESTRICT l1x1_b = L.l1x1_b.data();
    float* NAM_RESTRICT hsum_ptr = _head_sum.data();
    float* NAM_RESTRICT lin_ptr = _layer_in.data();

    int f = 0;
    for (; f + 8 <= num_frames; f += 8)
    {
      const float32x4_t cb0 = vld1q_f32(conv_b);
      const float32x4_t cb1 = vld1q_f32(conv_b + 4);
      float32x4_t acc[8][2];
      for (int j = 0; j < 8; ++j)
      {
        acc[j][0] = cb0;
        acc[j][1] = cb1;
      }

      for (int k = 0; k < K; ++k)
      {
        const float* hb_base = tap_ptrs[k] + static_cast<size_t>(f) * 8;
        const float* wk_base = w_base + static_cast<size_t>(k) * 64;
    #if defined(__GNUC__) || defined(__clang__)
        if (k + 1 < K)
        {
          const float* hb_next = tap_ptrs[k + 1] + static_cast<size_t>(f) * 8;
          __builtin_prefetch(hb_next, 0, 0);
          __builtin_prefetch(hb_next + 16, 0, 0);
          __builtin_prefetch(hb_next + 32, 0, 0);
          __builtin_prefetch(hb_next + 48, 0, 0);
        }
    #endif

    #define NAM_A2_CH8_T8_IN(H_ARR, CP, LANE)                           \
      do                                                                \
      {                                                                 \
        const float32x4_t w0 = vld1q_f32(wk + (CP) * 8);                \
        const float32x4_t w1 = vld1q_f32(wk + (CP) * 8 + 4);            \
        acc[0][0] = vfmaq_laneq_f32(acc[0][0], w0, H_ARR[0], LANE);     \
        acc[0][1] = vfmaq_laneq_f32(acc[0][1], w1, H_ARR[0], LANE);     \
        acc[1][0] = vfmaq_laneq_f32(acc[1][0], w0, H_ARR[1], LANE);     \
        acc[1][1] = vfmaq_laneq_f32(acc[1][1], w1, H_ARR[1], LANE);     \
        acc[2][0] = vfmaq_laneq_f32(acc[2][0], w0, H_ARR[2], LANE);     \
        acc[2][1] = vfmaq_laneq_f32(acc[2][1], w1, H_ARR[2], LANE);     \
        acc[3][0] = vfmaq_laneq_f32(acc[3][0], w0, H_ARR[3], LANE);     \
        acc[3][1] = vfmaq_laneq_f32(acc[3][1], w1, H_ARR[3], LANE);     \
        acc[4][0] = vfmaq_laneq_f32(acc[4][0], w0, H_ARR[4], LANE);     \
        acc[4][1] = vfmaq_laneq_f32(acc[4][1], w1, H_ARR[4], LANE);     \
        acc[5][0] = vfmaq_laneq_f32(acc[5][0], w0, H_ARR[5], LANE);     \
        acc[5][1] = vfmaq_laneq_f32(acc[5][1], w1, H_ARR[5], LANE);     \
        acc[6][0] = vfmaq_laneq_f32(acc[6][0], w0, H_ARR[6], LANE);     \
        acc[6][1] = vfmaq_laneq_f32(acc[6][1], w1, H_ARR[6], LANE);     \
        acc[7][0] = vfmaq_laneq_f32(acc[7][0], w0, H_ARR[7], LANE);     \
        acc[7][1] = vfmaq_laneq_f32(acc[7][1], w1, H_ARR[7], LANE);     \
      } while (0)

        // Process channels 0..3 and 4..7 in two non-unrolled halves so only
        // 8 history vectors are live at a time (16 acc + 8 h + 2 w = 26 regs).
    #if defined(__clang__)
      #pragma clang loop unroll(disable)
    #endif
        for (int half = 0; half < 2; ++half)
        {
          const float* hb = hb_base + half * 4;
          const float* wk = wk_base + half * 32;
          float32x4_t hv[8];
          for (int j = 0; j < 8; ++j)
            hv[j] = vld1q_f32(hb + j * 8);
          NAM_A2_CH8_T8_IN(hv, 0, 0);
          NAM_A2_CH8_T8_IN(hv, 1, 1);
          NAM_A2_CH8_T8_IN(hv, 2, 2);
          NAM_A2_CH8_T8_IN(hv, 3, 3);
        }
    #undef NAM_A2_CH8_T8_IN
      }

      // Mixin (cond_size == 1)
      const float32x4_t mw0 = vld1q_f32(mixin_w);
      const float32x4_t mw1 = vld1q_f32(mixin_w + 4);
      const float32x4_t c_lo = vld1q_f32(cond + f);
      const float32x4_t c_hi = vld1q_f32(cond + f + 4);
      acc[0][0] = vfmaq_laneq_f32(acc[0][0], mw0, c_lo, 0);
      acc[0][1] = vfmaq_laneq_f32(acc[0][1], mw1, c_lo, 0);
      acc[1][0] = vfmaq_laneq_f32(acc[1][0], mw0, c_lo, 1);
      acc[1][1] = vfmaq_laneq_f32(acc[1][1], mw1, c_lo, 1);
      acc[2][0] = vfmaq_laneq_f32(acc[2][0], mw0, c_lo, 2);
      acc[2][1] = vfmaq_laneq_f32(acc[2][1], mw1, c_lo, 2);
      acc[3][0] = vfmaq_laneq_f32(acc[3][0], mw0, c_lo, 3);
      acc[3][1] = vfmaq_laneq_f32(acc[3][1], mw1, c_lo, 3);
      acc[4][0] = vfmaq_laneq_f32(acc[4][0], mw0, c_hi, 0);
      acc[4][1] = vfmaq_laneq_f32(acc[4][1], mw1, c_hi, 0);
      acc[5][0] = vfmaq_laneq_f32(acc[5][0], mw0, c_hi, 1);
      acc[5][1] = vfmaq_laneq_f32(acc[5][1], mw1, c_hi, 1);
      acc[6][0] = vfmaq_laneq_f32(acc[6][0], mw0, c_hi, 2);
      acc[6][1] = vfmaq_laneq_f32(acc[6][1], mw1, c_hi, 2);
      acc[7][0] = vfmaq_laneq_f32(acc[7][0], mw0, c_hi, 3);
      acc[7][1] = vfmaq_laneq_f32(acc[7][1], mw1, c_hi, 3);

      // LeakyReLU(0.01) + head_sum accumulate
      const float32x4_t slope_v = vdupq_n_f32(kLeakySlope);
      if (is_first)
      {
        for (int j = 0; j < 8; ++j)
        {
          acc[j][0] = vmaxq_f32(acc[j][0], vmulq_f32(acc[j][0], slope_v));
          acc[j][1] = vmaxq_f32(acc[j][1], vmulq_f32(acc[j][1], slope_v));
          float* hp = hsum_ptr + static_cast<size_t>(f + j) * 8;
          vst1q_f32(hp, acc[j][0]);
          vst1q_f32(hp + 4, acc[j][1]);
        }
      }
      else
      {
        for (int j = 0; j < 8; ++j)
        {
          acc[j][0] = vmaxq_f32(acc[j][0], vmulq_f32(acc[j][0], slope_v));
          acc[j][1] = vmaxq_f32(acc[j][1], vmulq_f32(acc[j][1], slope_v));
          float* hp = hsum_ptr + static_cast<size_t>(f + j) * 8;
          vst1q_f32(hp, vaddq_f32(vld1q_f32(hp), acc[j][0]));
          vst1q_f32(hp + 4, vaddq_f32(vld1q_f32(hp + 4), acc[j][1]));
        }
      }

      // 8x8 layer1x1 residual (skipped on final layer since _layer_in is unused after)
      if (!is_last)
      {
        const float32x4_t lb0 = vld1q_f32(l1x1_b);
        const float32x4_t lb1 = vld1q_f32(l1x1_b + 4);
        a2_ch8_l1x1_tile4_neon(acc, l1x1_w, lb0, lb1, lin_ptr + static_cast<size_t>(f) * 8);
        a2_ch8_l1x1_tile4_neon(acc + 4, l1x1_w, lb0, lb1, lin_ptr + static_cast<size_t>(f + 4) * 8);
      }
    }

    // Vectorized single-frame tail for num_frames % 8
    if (f < num_frames)
    {
      const float32x4_t cb0 = vld1q_f32(conv_b);
      const float32x4_t cb1 = vld1q_f32(conv_b + 4);
      const float32x4_t mw0 = vld1q_f32(mixin_w);
      const float32x4_t mw1 = vld1q_f32(mixin_w + 4);
      const float32x4_t lb0 = vld1q_f32(l1x1_b);
      const float32x4_t lb1 = vld1q_f32(l1x1_b + 4);
      const float32x4_t slope_v = vdupq_n_f32(kLeakySlope);
      for (; f < num_frames; ++f)
      {
        float32x4_t a0 = cb0;
        float32x4_t a1 = cb1;
        for (int k = 0; k < K; ++k)
        {
          const float* hb = tap_ptrs[k] + static_cast<size_t>(f) * 8;
          const float* wk = w_base + static_cast<size_t>(k) * 64;
          const float32x4_t h_lo = vld1q_f32(hb);
          const float32x4_t h_hi = vld1q_f32(hb + 4);
          a0 = vfmaq_laneq_f32(a0, vld1q_f32(wk + 0), h_lo, 0);
          a1 = vfmaq_laneq_f32(a1, vld1q_f32(wk + 4), h_lo, 0);
          a0 = vfmaq_laneq_f32(a0, vld1q_f32(wk + 8), h_lo, 1);
          a1 = vfmaq_laneq_f32(a1, vld1q_f32(wk + 12), h_lo, 1);
          a0 = vfmaq_laneq_f32(a0, vld1q_f32(wk + 16), h_lo, 2);
          a1 = vfmaq_laneq_f32(a1, vld1q_f32(wk + 20), h_lo, 2);
          a0 = vfmaq_laneq_f32(a0, vld1q_f32(wk + 24), h_lo, 3);
          a1 = vfmaq_laneq_f32(a1, vld1q_f32(wk + 28), h_lo, 3);
          a0 = vfmaq_laneq_f32(a0, vld1q_f32(wk + 32), h_hi, 0);
          a1 = vfmaq_laneq_f32(a1, vld1q_f32(wk + 36), h_hi, 0);
          a0 = vfmaq_laneq_f32(a0, vld1q_f32(wk + 40), h_hi, 1);
          a1 = vfmaq_laneq_f32(a1, vld1q_f32(wk + 44), h_hi, 1);
          a0 = vfmaq_laneq_f32(a0, vld1q_f32(wk + 48), h_hi, 2);
          a1 = vfmaq_laneq_f32(a1, vld1q_f32(wk + 52), h_hi, 2);
          a0 = vfmaq_laneq_f32(a0, vld1q_f32(wk + 56), h_hi, 3);
          a1 = vfmaq_laneq_f32(a1, vld1q_f32(wk + 60), h_hi, 3);
        }

        const float cf = cond[f];
        a0 = vfmaq_n_f32(a0, mw0, cf);
        a1 = vfmaq_n_f32(a1, mw1, cf);
        a0 = vmaxq_f32(a0, vmulq_f32(a0, slope_v));
        a1 = vmaxq_f32(a1, vmulq_f32(a1, slope_v));

        float* hp = hsum_ptr + static_cast<size_t>(f) * 8;
        if (is_first)
        {
          vst1q_f32(hp, a0);
          vst1q_f32(hp + 4, a1);
        }
        else
        {
          vst1q_f32(hp, vaddq_f32(vld1q_f32(hp), a0));
          vst1q_f32(hp + 4, vaddq_f32(vld1q_f32(hp + 4), a1));
        }

        if (!is_last)
        {
          float* lp = lin_ptr + static_cast<size_t>(f) * 8;
          float32x4_t o0 = vaddq_f32(vld1q_f32(lp), lb0);
          float32x4_t o1 = vaddq_f32(vld1q_f32(lp + 4), lb1);
          o0 = vfmaq_laneq_f32(o0, vld1q_f32(l1x1_w + 0), a0, 0);
          o1 = vfmaq_laneq_f32(o1, vld1q_f32(l1x1_w + 4), a0, 0);
          o0 = vfmaq_laneq_f32(o0, vld1q_f32(l1x1_w + 8), a0, 1);
          o1 = vfmaq_laneq_f32(o1, vld1q_f32(l1x1_w + 12), a0, 1);
          o0 = vfmaq_laneq_f32(o0, vld1q_f32(l1x1_w + 16), a0, 2);
          o1 = vfmaq_laneq_f32(o1, vld1q_f32(l1x1_w + 20), a0, 2);
          o0 = vfmaq_laneq_f32(o0, vld1q_f32(l1x1_w + 24), a0, 3);
          o1 = vfmaq_laneq_f32(o1, vld1q_f32(l1x1_w + 28), a0, 3);
          o0 = vfmaq_laneq_f32(o0, vld1q_f32(l1x1_w + 32), a1, 0);
          o1 = vfmaq_laneq_f32(o1, vld1q_f32(l1x1_w + 36), a1, 0);
          o0 = vfmaq_laneq_f32(o0, vld1q_f32(l1x1_w + 40), a1, 1);
          o1 = vfmaq_laneq_f32(o1, vld1q_f32(l1x1_w + 44), a1, 1);
          o0 = vfmaq_laneq_f32(o0, vld1q_f32(l1x1_w + 48), a1, 2);
          o1 = vfmaq_laneq_f32(o1, vld1q_f32(l1x1_w + 52), a1, 2);
          o0 = vfmaq_laneq_f32(o0, vld1q_f32(l1x1_w + 56), a1, 3);
          o1 = vfmaq_laneq_f32(o1, vld1q_f32(l1x1_w + 60), a1, 3);
          vst1q_f32(lp, o0);
          vst1q_f32(lp + 4, o1);
        }
      }
    }
  #else
    (void)is_first;
    (void)is_last;
    // Use Eigen's tuned 8x8 × 8xN GEMM for the whole block at once. Unlike a
    // small-tile version, this hits Eigen's actual GEMM kernel (tuned for
    // inner dimensions of ~64) rather than its tiny-matrix fallback path.
    //
    // Compile-time improvements over the generic WaveNet path:
    //   - Channels and Bottleneck are template constants (no dynamic shape).
    //   - Per-layer buffers are pre-sized at SetMaxBufferSize; nothing resizes
    //     during process().
    //   - No FiLM / gating / head1x1 / grouped-conv branches.
    //   - No virtual dispatch / conditional on optional layer features.
    //   - All conv + post-conv ops operate on the full block — even the
    //     mixin, bias, activation, and 1x1 residual are Eigen block ops so
    //     they vectorize the same way the GEMMs do.
    (void)is_first;
    using MatCC = Eigen::Matrix<float, Channels, Channels>;
    using MatCDyn = Eigen::Matrix<float, Channels, Eigen::Dynamic>;
    using VecC = Eigen::Matrix<float, Channels, 1>;
    using RowDyn = Eigen::Matrix<float, 1, Eigen::Dynamic>;

    Eigen::Map<const VecC> conv_b_vec(L.conv_b.data());
    Eigen::Map<const VecC> mixin_vec(L.mixin_w.data());
    Eigen::Map<const MatCC> l1x1_mat(L.l1x1_w.data());
    Eigen::Map<const VecC> l1x1_b_vec(L.l1x1_b.data());
    Eigen::Map<const RowDyn> cond_row(cond, 1, num_frames);

    Eigen::Map<MatCDyn> ztile(_z.data(), Channels, num_frames);
    Eigen::Map<MatCDyn> hsum_block(_head_sum.data(), Channels, num_frames);
    Eigen::Map<MatCDyn> lin_block(_layer_in.data(), Channels, num_frames);

    ztile.setZero();

    // Conv: one 8x8 × 8xN GEMM per tap.
    for (int k = 0; k < K; k++)
    {
      const int tap_base = tap_base_phys(K - 1 - k);
      Eigen::Map<const MatCC> W(&L.conv_w[static_cast<size_t>(k) * Channels * Channels]);
      Eigen::Map<const MatCDyn> input_block(&L.history[static_cast<size_t>(tap_base) * Channels], Channels, num_frames);
      ztile.noalias() += W * input_block;
    }

    // Post-conv: bias, mixin, LeakyReLU, head_sum, 1x1 residual — all block ops.
    ztile.colwise() += conv_b_vec;
    ztile.noalias() += mixin_vec * cond_row; // rank-1 outer product
    ztile = (ztile.array() < 0.0f).select(ztile.array() * kLeakySlope, ztile.array());
    hsum_block += ztile;
    if (!is_last)
    {
      lin_block.noalias() += l1x1_mat * ztile; // 8x8 × 8xN GEMM
      lin_block.colwise() += l1x1_b_vec;
    }
  #endif // NAM_A2_NEON
  }
}

// Runtime dispatcher: selects the K-specialized kernel for this layer.
// For the A2 shape the detector only admits K in {6, 15}; any other value
// here means something passed the detector that shouldn't have.
template <int Channels>
void A2FastModel<Channels>::_layer_forward(int layer_idx, const float* cond, int num_frames)
{
  Layer& L = _layers[layer_idx];
  _ring_write(L, num_frames);
  const bool is_first = (layer_idx == 0);
  const bool is_last = (layer_idx == kNumLayers - 1);
  switch (L.kernel_size)
  {
    case 6: _layer_forward_k<6>(L, cond, num_frames, is_first, is_last); break;
    case 15: _layer_forward_k<15>(L, cond, num_frames, is_first, is_last); break;
    default: throw std::runtime_error("A2FastModel: unexpected kernel_size " + std::to_string(L.kernel_size));
  }
}

// -----------------------------------------------------------------------------
// Head: K=16 dilation-1 conv from Channels to 1, plus bias + scale.
// -----------------------------------------------------------------------------
template <int Channels>
void A2FastModel<Channels>::_head_forward(float* output, int num_frames)
{
  _head_ring_write(num_frames);
  #if NAM_A2_RING_MODE == 1
  const int mask = _head_pow2_mask;
  auto tap_base_phys = [&](int k) { return (_head_write_pos - num_frames - (kHeadKernelSize - 1 - k)) & mask; };
  #else
  const int base = _head_write_pos - num_frames;
  auto tap_base_phys = [&](int k) { return base - (kHeadKernelSize - 1 - k); };
  #endif

  #if NAM_A2_NEON
  if constexpr (Channels == 3)
  {
    const size_t head_stride = _head_history.size() / 3;
    const float* tap_ptrs[kHeadKernelSize];
    for (int k = 0; k < kHeadKernelSize; ++k)
      tap_ptrs[k] = _head_history.data() + tap_base_phys(k);

    const float32x4_t bias_v = vdupq_n_f32(_head_b);
    int f = 0;
    for (; f + 8 <= num_frames; f += 8)
    {
      float32x4_t acc0 = bias_v;
      float32x4_t acc1 = bias_v;
      for (int k = 0; k < kHeadKernelSize; ++k)
      {
        const float* wk = _head_w[k].data();
        const float* p0 = tap_ptrs[k] + f;
        const float* p1 = p0 + head_stride;
        const float* p2 = p1 + head_stride;
        const float w0 = wk[0];
        const float w1 = wk[1];
        const float w2 = wk[2];
        acc0 = vfmaq_n_f32(acc0, vld1q_f32(p0), w0);
        acc1 = vfmaq_n_f32(acc1, vld1q_f32(p0 + 4), w0);
        acc0 = vfmaq_n_f32(acc0, vld1q_f32(p1), w1);
        acc1 = vfmaq_n_f32(acc1, vld1q_f32(p1 + 4), w1);
        acc0 = vfmaq_n_f32(acc0, vld1q_f32(p2), w2);
        acc1 = vfmaq_n_f32(acc1, vld1q_f32(p2 + 4), w2);
      }
      vst1q_f32(output + f, vmulq_n_f32(acc0, _head_scale));
      vst1q_f32(output + f + 4, vmulq_n_f32(acc1, _head_scale));
    }
    for (; f + 4 <= num_frames; f += 4)
    {
      float32x4_t acc = bias_v;
      for (int k = 0; k < kHeadKernelSize; ++k)
      {
        const float* wk = _head_w[k].data();
        const float* p0 = tap_ptrs[k] + f;
        acc = vfmaq_n_f32(acc, vld1q_f32(p0), wk[0]);
        acc = vfmaq_n_f32(acc, vld1q_f32(p0 + head_stride), wk[1]);
        acc = vfmaq_n_f32(acc, vld1q_f32(p0 + 2 * head_stride), wk[2]);
      }
      vst1q_f32(output + f, vmulq_n_f32(acc, _head_scale));
    }
    for (; f < num_frames; ++f)
    {
      float y = _head_b;
      for (int k = 0; k < kHeadKernelSize; ++k)
      {
        const float* p0 = tap_ptrs[k] + f;
        const float* wk = _head_w[k].data();
        y += wk[0] * p0[0] + wk[1] * p0[head_stride] + wk[2] * p0[2 * head_stride];
      }
      output[f] = y * _head_scale;
    }
  }
  else if constexpr (Channels == 8)
  {
    const float* tap_ptrs[kHeadKernelSize];
    for (int k = 0; k < kHeadKernelSize; ++k)
      tap_ptrs[k] = _head_history.data() + static_cast<size_t>(tap_base_phys(k)) * 8;

    int f = 0;
    for (; f + 4 <= num_frames; f += 4)
    {
      float32x4_t v0 = vdupq_n_f32(0.0f);
      float32x4_t v1 = vdupq_n_f32(0.0f);
      float32x4_t v2 = vdupq_n_f32(0.0f);
      float32x4_t v3 = vdupq_n_f32(0.0f);
      for (int k = 0; k < kHeadKernelSize; ++k)
      {
        const float* wk = _head_w[k].data();
        const float* x0 = tap_ptrs[k] + static_cast<size_t>(f) * 8;
        const float32x4_t w0 = vld1q_f32(wk);
        const float32x4_t w1 = vld1q_f32(wk + 4);
        v0 = vfmaq_f32(v0, w0, vld1q_f32(x0));
        v0 = vfmaq_f32(v0, w1, vld1q_f32(x0 + 4));
        v1 = vfmaq_f32(v1, w0, vld1q_f32(x0 + 8));
        v1 = vfmaq_f32(v1, w1, vld1q_f32(x0 + 12));
        v2 = vfmaq_f32(v2, w0, vld1q_f32(x0 + 16));
        v2 = vfmaq_f32(v2, w1, vld1q_f32(x0 + 20));
        v3 = vfmaq_f32(v3, w0, vld1q_f32(x0 + 24));
        v3 = vfmaq_f32(v3, w1, vld1q_f32(x0 + 28));
      }
      output[f] = (_head_b + vaddvq_f32(v0)) * _head_scale;
      output[f + 1] = (_head_b + vaddvq_f32(v1)) * _head_scale;
      output[f + 2] = (_head_b + vaddvq_f32(v2)) * _head_scale;
      output[f + 3] = (_head_b + vaddvq_f32(v3)) * _head_scale;
    }
    for (; f < num_frames; ++f)
    {
      float32x4_t v = vdupq_n_f32(0.0f);
      for (int k = 0; k < kHeadKernelSize; ++k)
      {
        const float* wk = _head_w[k].data();
        const float* x = tap_ptrs[k] + static_cast<size_t>(f) * 8;
        v = vfmaq_f32(v, vld1q_f32(wk), vld1q_f32(x));
        v = vfmaq_f32(v, vld1q_f32(wk + 4), vld1q_f32(x + 4));
      }
      output[f] = (_head_b + vaddvq_f32(v)) * _head_scale;
    }
  }
  else
  #endif
  {
    for (int f = 0; f < num_frames; f++)
    {
      float y = _head_b;
      for (int k = 0; k < kHeadKernelSize; k++)
      {
        const int col = tap_base_phys(k) + f;
        const float* src = &_head_history[static_cast<size_t>(col) * Channels];
        const float* wk = _head_w[k].data();
        for (int b = 0; b < Channels; b++)
          y += wk[b] * src[b];
      }
      output[f] = y * _head_scale;
    }
  }
}

// -----------------------------------------------------------------------------
// DSP::process override
// -----------------------------------------------------------------------------
template <int Channels>
void A2FastModel<Channels>::process(NAM_SAMPLE** input, NAM_SAMPLE** output, int num_frames)
{
  for (int offset = 0; offset < num_frames;)
  {
    const int frames = std::min(_chunk_size, num_frames - offset);
    ProcessChunk(input[0] + offset, output[0] + offset, frames);
    offset += frames;
  }
}

template <int Channels>
void A2FastModel<Channels>::ProcessChunk(const NAM_SAMPLE* in0, NAM_SAMPLE* out0, int num_frames)
{
  // Rechannel: layer_in[c, f] = _rechannel_w[c] * input[f] for c in Channels.
  // Also prepare float cond buffer (input copied to float for inner loops).
  float* cond = _cond.data();
  #if NAM_A2_NEON
  if constexpr (Channels == 3)
  {
    const size_t stride = static_cast<size_t>(_chunk_size);
    float* const lin0 = _layer_in.data();
    float* const lin1 = lin0 + stride;
    float* const lin2 = lin1 + stride;
    const float rw0 = _rechannel_w[0];
    const float rw1 = _rechannel_w[1];
    const float rw2 = _rechannel_w[2];
    for (int f = 0; f < num_frames; f++)
    {
      const float x = static_cast<float>(in0[f]);
      cond[f] = x;
      lin0[f] = rw0 * x;
      lin1[f] = rw1 * x;
      lin2[f] = rw2 * x;
    }
  }
  else
  #endif
  {
    for (int f = 0; f < num_frames; f++)
    {
      const float x = static_cast<float>(in0[f]);
      cond[f] = x;
      float* lin = &_layer_in[static_cast<size_t>(f) * Channels];
      for (int c = 0; c < Channels; c++)
        lin[c] = _rechannel_w[c] * x;
    }
  }

  // Zero head accumulator (the NEON CH=3/CH=8 kernels overwrite _head_sum on layer 0).
  #if !NAM_A2_NEON
  std::memset(_head_sum.data(), 0, static_cast<size_t>(num_frames) * Channels * sizeof(float));
  #endif

  for (int li = 0; li < kNumLayers; li++)
    _layer_forward(li, cond, num_frames);

  // Output.
  float* head_out = _head_out.data();
  _head_forward(head_out, num_frames);
  for (int f = 0; f < num_frames; f++)
    out0[f] = static_cast<NAM_SAMPLE>(head_out[f]);
}

// -----------------------------------------------------------------------------
// A2FastConfig — wraps the constructed DSP behind the ModelConfig interface.
// -----------------------------------------------------------------------------
struct A2FastConfig : public ModelConfig
{
  explicit A2FastConfig(SlimmingMode mode)
  : mode(mode)
  {
  }

  // Note: Sample rate is a required argument by the parent class, but A2 is, by definition, 48k.
  std::unique_ptr<DSP> create(std::vector<float> weights, double sampleRate) override
  {
    if (const auto factory = a2_factory.load(); factory != nullptr && sampleRate == kSampleRate)
    {
      if (auto dsp = factory(mode, weights))
        return dsp;
    }
    if (mode == SlimmingMode::Lite)
      return std::make_unique<A2FastModel<3>>(std::move(weights), sampleRate);
    return std::make_unique<A2FastModel<8>>(std::move(weights), sampleRate);
  }

  const SlimmingMode mode;
};

// -----------------------------------------------------------------------------
// Detector helpers
// -----------------------------------------------------------------------------
bool close_to(float v, float target)
{
  return std::fabs(v - target) <= 1e-7f;
}

bool all_none_strings(const nlohmann::json& j)
{
  if (!j.is_array())
    return false;
  for (const auto& e : j)
  {
    if (!e.is_string() || e.get<std::string>() != "none")
      return false;
  }
  return true;
}

bool all_null(const nlohmann::json& j)
{
  if (!j.is_array())
    return false;
  for (const auto& e : j)
  {
    if (!e.is_null())
      return false;
  }
  return true;
}

bool film_inactive(const nlohmann::json& layer, const char* key)
{
  auto it = layer.find(key);
  if (it == layer.end() || it->is_null())
    return true;
  if (it->is_boolean())
    return !it->get<bool>();
  if (it->is_object())
    return !it->value("active", false);
  return false;
}

} // namespace

// -----------------------------------------------------------------------------
// Public API
// -----------------------------------------------------------------------------
bool is_a2_shape(const nlohmann::json& config, int* channels)
{
  // Exactly one layer array
  auto layers_it = config.find("layers");
  if (layers_it == config.end() || !layers_it->is_array() || layers_it->size() != 1)
    return false;

  // No post-stack head
  auto head_it = config.find("head");
  if (head_it != config.end() && !head_it->is_null())
    return false;

  // No conditioning DSP. When given a non-null condition_dsp the generic WaveNet
  // builds a nested model and routes the conditioning signal through it before the
  // layer stack; the fast path has no such stage and feeds the raw input as the
  // condition. The condition DSP carries its own weights, so the parent weight
  // stream is identical with or without it and the loader cannot detect the
  // difference -- the detector must reject it here, or the fast path would silently
  // produce different audio than the model it replaces.
  auto cond_it = config.find("condition_dsp");
  if (cond_it != config.end() && !cond_it->is_null())
    return false;

  // head_scale is loaded from the trailing weight, but require the field to
  // stay schema-compatible with the generic WaveNet parser.
  auto hs_it = config.find("head_scale");
  if (hs_it == config.end() || !hs_it->is_number())
    return false;

  // in_channels defaults to 1, must be 1
  if (config.value("in_channels", 1) != 1)
    return false;

  const auto& la = (*layers_it)[0];

  if (la.value("input_size", 0) != 1)
    return false;
  if (la.value("condition_size", 0) != 1)
    return false;

  const int ch = la.value("channels", 0);
  const int bn = la.value("bottleneck", 0);
  if (ch != bn)
    return false;
  if (ch != 3 && ch != 8)
    return false;

  // kernel_sizes must match kKernelSizes exactly
  auto ks_it = la.find("kernel_sizes");
  if (ks_it == la.end() || !ks_it->is_array() || ks_it->size() != kNumLayers)
    return false;
  for (int i = 0; i < kNumLayers; i++)
  {
    if (!(*ks_it)[i].is_number_integer() || (*ks_it)[i].get<int>() != kKernelSizes[i])
      return false;
  }

  // dilations must match kDilations exactly
  auto dl_it = la.find("dilations");
  if (dl_it == la.end() || !dl_it->is_array() || dl_it->size() != kNumLayers)
    return false;
  for (int i = 0; i < kNumLayers; i++)
  {
    if (!(*dl_it)[i].is_number_integer() || (*dl_it)[i].get<int>() != kDilations[i])
      return false;
  }

  // activation: all LeakyReLU(0.01)
  auto act_it = la.find("activation");
  if (act_it == la.end() || !act_it->is_array() || act_it->size() != kNumLayers)
    return false;
  for (const auto& a : *act_it)
  {
    if (!a.is_object() || a.value("type", std::string()) != "LeakyReLU")
      return false;
    if (!close_to(a.value("negative_slope", 0.0f), kLeakySlope))
      return false;
  }

  // gating_mode: all "none" (or field absent)
  auto gm_it = la.find("gating_mode");
  if (gm_it != la.end() && !gm_it->is_null())
  {
    if (!all_none_strings(*gm_it) || gm_it->size() != kNumLayers)
      return false;
  }

  // Legacy boolean `gated` (the pre-gating_mode schema): the generic parser maps
  // gated==true to GATED layers, which the fast path does not implement. A genuinely
  // gated model has a larger weight stream and the loader would throw, but reject it
  // here so the boundary is enforced by the detector rather than a downstream error.
  auto gated_it = la.find("gated");
  if (gated_it != la.end() && gated_it->is_boolean() && gated_it->get<bool>())
    return false;

  // secondary_activation: all null (or field absent)
  auto sa_it = la.find("secondary_activation");
  if (sa_it != la.end() && !sa_it->is_null())
  {
    if (!all_null(*sa_it) || sa_it->size() != kNumLayers)
      return false;
  }

  // head1x1 inactive
  auto h1x1_it = la.find("head1x1");
  if (h1x1_it != la.end() && h1x1_it->is_object() && h1x1_it->value("active", false))
    return false;

  // layer1x1 active with groups=1
  auto l1x1_it = la.find("layer1x1");
  if (l1x1_it == la.end() || !l1x1_it->is_object())
    return false;
  if (!l1x1_it->value("active", false))
    return false;
  if (l1x1_it->value("groups", 1) != 1)
    return false;

  // Layer-array head rechannel: k=16, out_channels=1, bias=true
  auto lah_it = la.find("head");
  if (lah_it == la.end() || !lah_it->is_object())
    return false;
  if (lah_it->value("out_channels", 0) != 1)
    return false;
  if (lah_it->value("kernel_size", 0) != kHeadKernelSize)
    return false;
  if (lah_it->value("head_dilation", 1) != 1)
    return false;
  if (!lah_it->value("bias", false))
    return false;

  // No FiLM anywhere
  for (const char* key : {"conv_pre_film", "conv_post_film", "input_mixin_pre_film", "input_mixin_post_film",
                          "activation_pre_film", "activation_post_film", "layer1x1_post_film", "head1x1_post_film"})
  {
    if (!film_inactive(la, key))
      return false;
  }

  // No grouped convolutions
  if (la.value("groups_input", 1) != 1)
    return false;
  if (la.value("groups_input_mixin", 1) != 1)
    return false;

  // Not slimmable
  auto slim_it = la.find("slimmable");
  if (slim_it != la.end() && !slim_it->is_null())
    return false;

  if (channels)
    *channels = ch;
  return true;
}

std::unique_ptr<ModelConfig> create_a2_fast_config(const nlohmann::json& config, double sampleRate)
{
  (void)sampleRate;
  int ch = 0;
  if (!is_a2_shape(config, &ch))
    throw std::runtime_error("create_a2_fast_config: config does not match A2 shape");
  return std::make_unique<A2FastConfig>(ch == 3 ? SlimmingMode::Lite : SlimmingMode::Full);
}

Factory set_factory(Factory factory)
{
  return a2_factory.exchange(factory);
}

} // namespace a2
} // namespace nam

#endif // NAM_ENABLE_A2_FAST
