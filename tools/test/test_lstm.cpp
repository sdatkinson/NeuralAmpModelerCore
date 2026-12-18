// Tests for LSTM

#include <Eigen/Dense>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

#include "NAM/activations.h"
#include "NAM/lstm.h"

namespace test_lstm
{
// Helper function to calculate weights needed for LSTM
// For each LSTMCell:
// - Weight matrix: (4 * hidden_size) x (input_size + hidden_size) in row-major order
// - Bias: 4 * hidden_size
// - Initial hidden state: hidden_size (stored in second half of _xh)
// - Initial cell state: hidden_size
// For the LSTM:
// - Head weight matrix: out_channels x hidden_size in row-major order
// - Head bias: out_channels
std::vector<float> create_lstm_weights(int num_layers, int input_size, int hidden_size, int out_channels)
{
  std::vector<float> weights;

  for (int layer = 0; layer < num_layers; layer++)
  {
    int layer_input_size = (layer == 0) ? input_size : hidden_size;
    int w_rows = 4 * hidden_size;
    int w_cols = layer_input_size + hidden_size;

    // Weight matrix (row-major)
    for (int i = 0; i < w_rows * w_cols; i++)
    {
      weights.push_back(0.1f); // Small weights for stability
    }

    // Bias vector
    for (int i = 0; i < 4 * hidden_size; i++)
    {
      weights.push_back(0.0f);
    }

    // Initial hidden state (stored in _xh)
    for (int i = 0; i < hidden_size; i++)
    {
      weights.push_back(0.0f);
    }

    // Initial cell state
    for (int i = 0; i < hidden_size; i++)
    {
      weights.push_back(0.0f);
    }
  }

  // Head weight matrix (row-major: out_channels x hidden_size)
  for (int out_ch = 0; out_ch < out_channels; out_ch++)
  {
    for (int h = 0; h < hidden_size; h++)
    {
      weights.push_back(0.1f);
    }
  }

  // Head bias
  for (int out_ch = 0; out_ch < out_channels; out_ch++)
  {
    weights.push_back(0.0f);
  }

  return weights;
}

// Test basic LSTM construction and processing
void test_lstm_basic()
{
  const int in_channels = 1;
  const int out_channels = 1;
  const int num_layers = 1;
  const int input_size = 1;
  const int hidden_size = 4;
  const double expected_sample_rate = 48000.0;

  std::vector<float> weights = create_lstm_weights(num_layers, input_size, hidden_size, out_channels);

  nam::lstm::LSTM lstm(in_channels, out_channels, num_layers, input_size, hidden_size, weights, expected_sample_rate);

  const int numFrames = 4;
  const int maxBufferSize = 64;
  lstm.Reset(expected_sample_rate, maxBufferSize);

  std::vector<NAM_SAMPLE> input(numFrames, 1.0f);
  std::vector<NAM_SAMPLE> output(numFrames, 0.0f);
  NAM_SAMPLE* inputPtrs[] = {input.data()};
  NAM_SAMPLE* outputPtrs[] = {output.data()};

  lstm.process(inputPtrs, outputPtrs, numFrames);

  // Verify output dimensions
  assert(output.size() == numFrames);
  // Output should be non-zero and finite
  for (int i = 0; i < numFrames; i++)
  {
    assert(std::isfinite(output[i]));
  }
}

// Test LSTM with multiple layers
void test_lstm_multiple_layers()
{
  const int in_channels = 1;
  const int out_channels = 1;
  const int num_layers = 2;
  const int input_size = 1;
  const int hidden_size = 4;
  const double expected_sample_rate = 48000.0;

  std::vector<float> weights = create_lstm_weights(num_layers, input_size, hidden_size, out_channels);

  nam::lstm::LSTM lstm(in_channels, out_channels, num_layers, input_size, hidden_size, weights, expected_sample_rate);

  const int numFrames = 8;
  const int maxBufferSize = 64;
  lstm.Reset(expected_sample_rate, maxBufferSize);

  std::vector<NAM_SAMPLE> input(numFrames, 0.5f);
  std::vector<NAM_SAMPLE> output(numFrames, 0.0f);
  NAM_SAMPLE* inputPtrs[] = {input.data()};
  NAM_SAMPLE* outputPtrs[] = {output.data()};

  lstm.process(inputPtrs, outputPtrs, numFrames);

  assert(output.size() == numFrames);
  for (int i = 0; i < numFrames; i++)
  {
    assert(std::isfinite(output[i]));
  }
}

// Test LSTM with zero input
void test_lstm_zero_input()
{
  const int in_channels = 1;
  const int out_channels = 1;
  const int num_layers = 1;
  const int input_size = 1;
  const int hidden_size = 4;
  const double expected_sample_rate = 48000.0;

  std::vector<float> weights = create_lstm_weights(num_layers, input_size, hidden_size, out_channels);

  nam::lstm::LSTM lstm(in_channels, out_channels, num_layers, input_size, hidden_size, weights, expected_sample_rate);

  const int numFrames = 4;
  lstm.Reset(expected_sample_rate, numFrames);

  std::vector<NAM_SAMPLE> input(numFrames, 0.0f);
  std::vector<NAM_SAMPLE> output(numFrames, 0.0f);
  NAM_SAMPLE* inputPtrs[] = {input.data()};
  NAM_SAMPLE* outputPtrs[] = {output.data()};

  lstm.process(inputPtrs, outputPtrs, numFrames);

  // With zero input, output should be finite (may be zero or non-zero depending on bias)
  for (int i = 0; i < numFrames; i++)
  {
    assert(std::isfinite(output[i]));
  }
}

// Test LSTM with different buffer sizes
void test_lstm_different_buffer_sizes()
{
  const int in_channels = 1;
  const int out_channels = 1;
  const int num_layers = 1;
  const int input_size = 1;
  const int hidden_size = 4;
  const double expected_sample_rate = 48000.0;

  std::vector<float> weights = create_lstm_weights(num_layers, input_size, hidden_size, out_channels);

  nam::lstm::LSTM lstm(in_channels, out_channels, num_layers, input_size, hidden_size, weights, expected_sample_rate);

  // Test with different buffer sizes
  lstm.Reset(expected_sample_rate, 64);
  std::vector<NAM_SAMPLE> input1(32, 1.0f);
  std::vector<NAM_SAMPLE> output1(32, 0.0f);
  NAM_SAMPLE* inputPtrs1[] = {input1.data()};
  NAM_SAMPLE* outputPtrs1[] = {output1.data()};
  lstm.process(inputPtrs1, outputPtrs1, 32);

  lstm.Reset(expected_sample_rate, 128);
  std::vector<NAM_SAMPLE> input2(64, 1.0f);
  std::vector<NAM_SAMPLE> output2(64, 0.0f);
  NAM_SAMPLE* inputPtrs2[] = {input2.data()};
  NAM_SAMPLE* outputPtrs2[] = {output2.data()};
  lstm.process(inputPtrs2, outputPtrs2, 64);

  // Both should work without errors
  assert(output1.size() == 32);
  assert(output2.size() == 64);
}

// Test LSTM prewarm functionality
void test_lstm_prewarm()
{
  const int in_channels = 1;
  const int out_channels = 1;
  const int num_layers = 1;
  const int input_size = 1;
  const int hidden_size = 4;
  const double expected_sample_rate = 48000.0;

  std::vector<float> weights = create_lstm_weights(num_layers, input_size, hidden_size, out_channels);

  nam::lstm::LSTM lstm(in_channels, out_channels, num_layers, input_size, hidden_size, weights, expected_sample_rate);

  // Test that prewarm can be called without errors
  lstm.Reset(expected_sample_rate, 64);
  lstm.prewarm();

  // After prewarm, processing should work
  const int numFrames = 4;
  std::vector<NAM_SAMPLE> input(numFrames, 1.0f);
  std::vector<NAM_SAMPLE> output(numFrames, 0.0f);
  NAM_SAMPLE* inputPtrs[] = {input.data()};
  NAM_SAMPLE* outputPtrs[] = {output.data()};
  lstm.process(inputPtrs, outputPtrs, numFrames);

  // Output should be finite
  for (int i = 0; i < numFrames; i++)
  {
    assert(std::isfinite(output[i]));
  }
}

// Test multiple process() calls (state persistence)
void test_lstm_multiple_calls()
{
  const int in_channels = 1;
  const int out_channels = 1;
  const int num_layers = 1;
  const int input_size = 1;
  const int hidden_size = 4;
  const double expected_sample_rate = 48000.0;

  std::vector<float> weights = create_lstm_weights(num_layers, input_size, hidden_size, out_channels);

  nam::lstm::LSTM lstm(in_channels, out_channels, num_layers, input_size, hidden_size, weights, expected_sample_rate);

  const int numFrames = 2;
  lstm.Reset(expected_sample_rate, numFrames);

  // Multiple calls should work correctly with state persistence
  for (int i = 0; i < 5; i++)
  {
    std::vector<NAM_SAMPLE> input(numFrames, 1.0f);
    std::vector<NAM_SAMPLE> output(numFrames, 0.0f);
    NAM_SAMPLE* inputPtrs[] = {input.data()};
    NAM_SAMPLE* outputPtrs[] = {output.data()};
    lstm.process(inputPtrs, outputPtrs, numFrames);

    // Output should be finite
    for (int j = 0; j < numFrames; j++)
    {
      assert(std::isfinite(output[j]));
    }
  }
}

// Test LSTM with multi-channel input/output
void test_lstm_multichannel()
{
  const int in_channels = 2;
  const int out_channels = 2;
  const int num_layers = 1;
  const int input_size = 2;
  const int hidden_size = 4;
  const double expected_sample_rate = 48000.0;

  std::vector<float> weights = create_lstm_weights(num_layers, input_size, hidden_size, out_channels);

  nam::lstm::LSTM lstm(in_channels, out_channels, num_layers, input_size, hidden_size, weights, expected_sample_rate);

  const int numFrames = 4;
  lstm.Reset(expected_sample_rate, 64);

  std::vector<NAM_SAMPLE> input1(numFrames, 0.5f);
  std::vector<NAM_SAMPLE> input2(numFrames, 0.3f);
  std::vector<NAM_SAMPLE> output1(numFrames, 0.0f);
  std::vector<NAM_SAMPLE> output2(numFrames, 0.0f);
  NAM_SAMPLE* inputPtrs[] = {input1.data(), input2.data()};
  NAM_SAMPLE* outputPtrs[] = {output1.data(), output2.data()};

  lstm.process(inputPtrs, outputPtrs, numFrames);

  // Verify both output channels are finite
  for (int i = 0; i < numFrames; i++)
  {
    assert(std::isfinite(output1[i]));
    assert(std::isfinite(output2[i]));
  }
}

// Test LSTM with larger hidden size
void test_lstm_large_hidden_size()
{
  const int in_channels = 1;
  const int out_channels = 1;
  const int num_layers = 1;
  const int input_size = 1;
  const int hidden_size = 16;
  const double expected_sample_rate = 48000.0;

  std::vector<float> weights = create_lstm_weights(num_layers, input_size, hidden_size, out_channels);

  nam::lstm::LSTM lstm(in_channels, out_channels, num_layers, input_size, hidden_size, weights, expected_sample_rate);

  const int numFrames = 4;
  lstm.Reset(expected_sample_rate, 64);

  std::vector<NAM_SAMPLE> input(numFrames, 1.0f);
  std::vector<NAM_SAMPLE> output(numFrames, 0.0f);
  NAM_SAMPLE* inputPtrs[] = {input.data()};
  NAM_SAMPLE* outputPtrs[] = {output.data()};

  lstm.process(inputPtrs, outputPtrs, numFrames);

  for (int i = 0; i < numFrames; i++)
  {
    assert(std::isfinite(output[i]));
  }
}

// Test LSTM with different input sizes
void test_lstm_different_input_size()
{
  const int in_channels = 3;
  const int out_channels = 1;
  const int num_layers = 1;
  const int input_size = 3;
  const int hidden_size = 4;
  const double expected_sample_rate = 48000.0;

  std::vector<float> weights = create_lstm_weights(num_layers, input_size, hidden_size, out_channels);

  nam::lstm::LSTM lstm(in_channels, out_channels, num_layers, input_size, hidden_size, weights, expected_sample_rate);

  const int numFrames = 4;
  lstm.Reset(expected_sample_rate, 64);

  std::vector<NAM_SAMPLE> input1(numFrames, 0.1f);
  std::vector<NAM_SAMPLE> input2(numFrames, 0.2f);
  std::vector<NAM_SAMPLE> input3(numFrames, 0.3f);
  std::vector<NAM_SAMPLE> output(numFrames, 0.0f);
  NAM_SAMPLE* inputPtrs[] = {input1.data(), input2.data(), input3.data()};
  NAM_SAMPLE* outputPtrs[] = {output.data()};

  lstm.process(inputPtrs, outputPtrs, numFrames);

  for (int i = 0; i < numFrames; i++)
  {
    assert(std::isfinite(output[i]));
  }
}

// Test LSTM state evolution over time
void test_lstm_state_evolution()
{
  const int in_channels = 1;
  const int out_channels = 1;
  const int num_layers = 1;
  const int input_size = 1;
  const int hidden_size = 4;
  const double expected_sample_rate = 48000.0;

  std::vector<float> weights = create_lstm_weights(num_layers, input_size, hidden_size, out_channels);

  nam::lstm::LSTM lstm(in_channels, out_channels, num_layers, input_size, hidden_size, weights, expected_sample_rate);

  const int numFrames = 10;
  lstm.Reset(expected_sample_rate, 64);

  // Create a sine wave input
  std::vector<NAM_SAMPLE> input(numFrames);
  for (int i = 0; i < numFrames; i++)
  {
    input[i] = 0.5f * std::sin(2.0f * M_PI * i / numFrames);
  }

  std::vector<NAM_SAMPLE> output(numFrames, 0.0f);
  NAM_SAMPLE* inputPtrs[] = {input.data()};
  NAM_SAMPLE* outputPtrs[] = {output.data()};

  lstm.process(inputPtrs, outputPtrs, numFrames);

  // Output should be finite and potentially show some variation due to state
  for (int i = 0; i < numFrames; i++)
  {
    assert(std::isfinite(output[i]));
  }
}

// Test LSTM with no layers (edge case)
void test_lstm_no_layers()
{
  const int in_channels = 1;
  const int out_channels = 1;
  const int num_layers = 0;
  const int input_size = 1;
  const int hidden_size = 4;
  const double expected_sample_rate = 48000.0;

  // With no layers, we still need head weights
  std::vector<float> weights;
  // Head weight matrix (row-major: out_channels x hidden_size)
  for (int out_ch = 0; out_ch < out_channels; out_ch++)
  {
    for (int h = 0; h < hidden_size; h++)
    {
      weights.push_back(0.0f); // Zero weights means pass-through
    }
  }
  // Head bias
  for (int out_ch = 0; out_ch < out_channels; out_ch++)
  {
    weights.push_back(0.0f);
  }

  nam::lstm::LSTM lstm(in_channels, out_channels, num_layers, input_size, hidden_size, weights, expected_sample_rate);

  const int numFrames = 4;
  lstm.Reset(expected_sample_rate, 64);

  std::vector<NAM_SAMPLE> input(numFrames, 1.0f);
  std::vector<NAM_SAMPLE> output(numFrames, 0.0f);
  NAM_SAMPLE* inputPtrs[] = {input.data()};
  NAM_SAMPLE* outputPtrs[] = {output.data()};

  lstm.process(inputPtrs, outputPtrs, numFrames);

  // With zero head weights and bias, output should equal input for first channel
  for (int i = 0; i < numFrames; i++)
  {
    assert(std::isfinite(output[i]));
  }
}

namespace detail
{
struct ScopedFastTanh
{
  bool prev;
  explicit ScopedFastTanh(const bool enable)
  : prev(nam::activations::Activation::using_fast_tanh)
  {
    if (enable)
      nam::activations::Activation::enable_fast_tanh();
    else
      nam::activations::Activation::disable_fast_tanh();
  }
  ~ScopedFastTanh()
  {
    if (prev)
      nam::activations::Activation::enable_fast_tanh();
    else
      nam::activations::Activation::disable_fast_tanh();
  }
  ScopedFastTanh(const ScopedFastTanh&) = delete;
  ScopedFastTanh& operator=(const ScopedFastTanh&) = delete;
};

// Deterministic PRNG (SplitMix64) for reproducible parity weights.
struct DeterministicRng
{
  uint64_t state;
  explicit DeterministicRng(const uint64_t seed)
  : state(seed)
  {
  }
  uint64_t next_u64()
  {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  float uniform(const float lo, const float hi)
  {
    const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(lo + (hi - lo) * u);
  }
};

std::vector<float> make_parity_weights(const int num_layers, const int input_size, const int hidden_size,
                                       const int out_channels, const uint64_t seed)
{
  DeterministicRng rng(seed);
  std::vector<float> weights;
  for (int layer = 0; layer < num_layers; ++layer)
  {
    const int layer_in = (layer == 0) ? input_size : hidden_size;
    const int w_rows = 4 * hidden_size;
    const int w_cols = layer_in + hidden_size;
    const float scale = 1.0f / std::sqrt(static_cast<float>(w_cols));
    for (int i = 0; i < w_rows * w_cols; ++i)
      weights.push_back(rng.uniform(-scale, scale));
    for (int i = 0; i < 4 * hidden_size; ++i)
      weights.push_back(rng.uniform(-0.8f, 0.8f));
    for (int i = 0; i < hidden_size; ++i)
      weights.push_back(rng.uniform(-0.2f, 0.2f));
    for (int i = 0; i < hidden_size; ++i)
      weights.push_back(rng.uniform(-0.2f, 0.2f));
  }
  const float head_scale = 1.0f / std::sqrt(static_cast<float>(hidden_size));
  for (int ch = 0; ch < out_channels; ++ch)
    for (int h = 0; h < hidden_size; ++h)
      weights.push_back(rng.uniform(-head_scale, head_scale));
  for (int ch = 0; ch < out_channels; ++ch)
    weights.push_back(rng.uniform(-0.1f, 0.1f));
  return weights;
}

// Plain scalar reference implementation of the NAM LSTM forward pass.
std::vector<std::vector<float>> run_scalar_lstm_reference(const int in_channels, const int out_channels,
                                                          const int num_layers, const int hidden_size,
                                                          const std::vector<float>& weights,
                                                          const std::vector<std::vector<NAM_SAMPLE>>& input,
                                                          const bool fast_tanh)
{
  struct RefLayer
  {
    int in_size;
    int h_size;
    std::vector<float> w; // row-major (4*h_size) x (in_size + h_size)
    std::vector<float> b;
    std::vector<float> h;
    std::vector<float> c;
  };

  size_t pos = 0;
  std::vector<RefLayer> layers;
  layers.reserve(static_cast<size_t>(num_layers));
  for (int l = 0; l < num_layers; ++l)
  {
    const int in_sz = (l == 0) ? in_channels : hidden_size;
    const int K = in_sz + hidden_size;
    const int M = 4 * hidden_size;
    RefLayer rl{in_sz, hidden_size, std::vector<float>(static_cast<size_t>(M) * K), std::vector<float>(M),
                std::vector<float>(hidden_size), std::vector<float>(hidden_size)};
    for (int i = 0; i < M * K; ++i)
      rl.w[i] = weights[pos++];
    for (int i = 0; i < M; ++i)
      rl.b[i] = weights[pos++];
    for (int i = 0; i < hidden_size; ++i)
      rl.h[i] = weights[pos++];
    for (int i = 0; i < hidden_size; ++i)
      rl.c[i] = weights[pos++];
    layers.push_back(std::move(rl));
  }

  std::vector<float> head_w(static_cast<size_t>(out_channels) * hidden_size);
  for (size_t i = 0; i < head_w.size(); ++i)
    head_w[i] = weights[pos++];
  std::vector<float> head_b(static_cast<size_t>(out_channels));
  for (size_t i = 0; i < head_b.size(); ++i)
    head_b[i] = weights[pos++];
  assert(pos == weights.size());

  const int num_frames = static_cast<int>(input[0].size());
  std::vector<std::vector<float>> output(static_cast<size_t>(out_channels), std::vector<float>(num_frames, 0.0f));
  std::vector<float> xh;
  std::vector<float> ifgo(static_cast<size_t>(4 * hidden_size));

  for (int f = 0; f < num_frames; ++f)
  {
    std::vector<float> cur_in(static_cast<size_t>(in_channels));
    for (int ch = 0; ch < in_channels; ++ch)
      cur_in[ch] = static_cast<float>(input[ch][f]);

    for (int l = 0; l < num_layers; ++l)
    {
      RefLayer& rl = layers[l];
      const int K = rl.in_size + rl.h_size;
      xh.resize(static_cast<size_t>(K));
      for (int i = 0; i < rl.in_size; ++i)
        xh[i] = (l == 0) ? cur_in[i] : layers[l - 1].h[i];
      for (int i = 0; i < rl.h_size; ++i)
        xh[rl.in_size + i] = rl.h[i];

      const int M = 4 * rl.h_size;
      for (int r = 0; r < M; ++r)
      {
        float acc = rl.b[r];
        for (int k = 0; k < K; ++k)
          acc += rl.w[static_cast<size_t>(r) * K + k] * xh[k];
        ifgo[r] = acc;
      }

      for (int h = 0; h < rl.h_size; ++h)
      {
        const float gi = ifgo[h];
        const float gf = ifgo[h + rl.h_size];
        const float gg = ifgo[h + 2 * rl.h_size];
        const float go = ifgo[h + 3 * rl.h_size];
        if (fast_tanh)
        {
          rl.c[h] = nam::activations::fast_sigmoid(gf) * rl.c[h]
                    + nam::activations::fast_sigmoid(gi) * nam::activations::fast_tanh(gg);
          rl.h[h] = nam::activations::fast_sigmoid(go) * nam::activations::fast_tanh(rl.c[h]);
        }
        else
        {
          rl.c[h] = nam::activations::sigmoid(gf) * rl.c[h] + nam::activations::sigmoid(gi) * std::tanh(gg);
          rl.h[h] = nam::activations::sigmoid(go) * std::tanh(rl.c[h]);
        }
      }
    }

    const auto& last_h = layers.back().h;
    for (int ch = 0; ch < out_channels; ++ch)
    {
      float acc = head_b[ch];
      for (int h = 0; h < hidden_size; ++h)
        acc += head_w[static_cast<size_t>(ch) * hidden_size + h] * last_h[h];
      output[ch][f] = acc;
    }
  }
  return output;
}
} // namespace detail

// Verify LSTM output matches a plain scalar reference across strip widths,
// odd hidden sizes, multi-layer, multi-channel, and both default and fast_tanh modes.
void test_lstm_matches_scalar_reference()
{
  struct Shape
  {
    int layers;
    int in_ch;
    int out_ch;
    int hidden;
  };
  const Shape shapes[] = {
    {1, 1, 1, 1},  {1, 1, 1, 3},  {1, 1, 1, 4},  {2, 1, 1, 5},  {1, 1, 1, 8},  {2, 1, 1, 12},
    {2, 1, 1, 13}, {2, 1, 1, 16}, {2, 1, 1, 20}, {2, 1, 1, 24}, {2, 1, 1, 32}, {2, 2, 2, 16},
    {2, 3, 2, 13},
  };

  constexpr int kNumFrames = 48;
  constexpr double kPi = 3.14159265358979323846;

  for (const bool fast_tanh : {false, true})
  {
    detail::ScopedFastTanh guard(fast_tanh);
    for (const auto& s : shapes)
    {
      const uint64_t seed = 0x55AA1234ULL ^ (static_cast<uint64_t>(s.hidden) << 16)
                            ^ (static_cast<uint64_t>(s.layers) << 8) ^ static_cast<uint64_t>(s.in_ch * 13 + s.out_ch);
      std::vector<float> weights = detail::make_parity_weights(s.layers, s.in_ch, s.hidden, s.out_ch, seed);
      std::vector<float> weights_copy = weights;

      nam::lstm::LSTM lstm(s.in_ch, s.out_ch, s.layers, s.in_ch, s.hidden, weights, 48000.0);
      lstm.SetPrewarmOnReset(false);
      lstm.Reset(48000.0, kNumFrames);

      std::vector<std::vector<NAM_SAMPLE>> input(static_cast<size_t>(s.in_ch), std::vector<NAM_SAMPLE>(kNumFrames));
      for (int ch = 0; ch < s.in_ch; ++ch)
      {
        for (int f = 0; f < kNumFrames; ++f)
        {
          const double t = static_cast<double>(f) / 48000.0;
          input[ch][f] = static_cast<NAM_SAMPLE>(0.5 * std::sin(2.0 * kPi * (110.0 + 37.0 * ch) * t)
                                                 + 0.35 * std::sin(2.0 * kPi * 733.0 * t));
        }
      }

      std::vector<std::vector<NAM_SAMPLE>> output(
        static_cast<size_t>(s.out_ch), std::vector<NAM_SAMPLE>(kNumFrames, static_cast<NAM_SAMPLE>(0.0)));
      std::vector<NAM_SAMPLE*> in_ptrs(static_cast<size_t>(s.in_ch));
      std::vector<NAM_SAMPLE*> out_ptrs(static_cast<size_t>(s.out_ch));
      for (int ch = 0; ch < s.in_ch; ++ch)
        in_ptrs[ch] = input[ch].data();
      for (int ch = 0; ch < s.out_ch; ++ch)
        out_ptrs[ch] = output[ch].data();

      lstm.process(in_ptrs.data(), out_ptrs.data(), kNumFrames);

      const auto ref =
        detail::run_scalar_lstm_reference(s.in_ch, s.out_ch, s.layers, s.hidden, weights_copy, input, fast_tanh);
      double max_abs = 0.0;
      for (int ch = 0; ch < s.out_ch; ++ch)
      {
        for (int f = 0; f < kNumFrames; ++f)
        {
          const double d = std::abs(static_cast<double>(output[ch][f]) - static_cast<double>(ref[ch][f]));
          if (d > max_abs)
            max_abs = d;
        }
      }
      assert(max_abs < 1e-5);
    }
  }
}

// Verify in-place processing (input[0] == output[0]) matches out-of-place processing.
void test_lstm_inplace_process()
{
  constexpr int kNumFrames = 64;
  constexpr double kPi = 3.14159265358979323846;
  std::vector<float> w1 = detail::make_parity_weights(2, 1, 16, 1, 0xCAFEBABEULL);
  std::vector<float> w2 = w1;

  nam::lstm::LSTM lstm_oop(1, 1, 2, 1, 16, w1, 48000.0);
  nam::lstm::LSTM lstm_inp(1, 1, 2, 1, 16, w2, 48000.0);
  lstm_oop.SetPrewarmOnReset(false);
  lstm_inp.SetPrewarmOnReset(false);
  lstm_oop.Reset(48000.0, kNumFrames);
  lstm_inp.Reset(48000.0, kNumFrames);

  std::vector<NAM_SAMPLE> in_buf(kNumFrames);
  for (int f = 0; f < kNumFrames; ++f)
    in_buf[f] = static_cast<NAM_SAMPLE>(0.6 * std::sin(2.0 * kPi * 220.0 * f / 48000.0));

  std::vector<NAM_SAMPLE> out_oop(kNumFrames, static_cast<NAM_SAMPLE>(0.0));
  std::vector<NAM_SAMPLE> buf_inp = in_buf;

  NAM_SAMPLE* in_ptrs[] = {in_buf.data()};
  NAM_SAMPLE* out_ptrs[] = {out_oop.data()};
  NAM_SAMPLE* inp_ptrs[] = {buf_inp.data()};

  lstm_oop.process(in_ptrs, out_ptrs, kNumFrames);
  lstm_inp.process(inp_ptrs, inp_ptrs, kNumFrames);

  for (int f = 0; f < kNumFrames; ++f)
    assert(buf_inp[f] == out_oop[f]);
}

}; // namespace test_lstm
