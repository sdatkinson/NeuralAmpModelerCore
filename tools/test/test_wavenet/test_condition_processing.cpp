// Tests for WaveNet condition processing functionality

#include <Eigen/Dense>
#include <cassert>
#include <optional>
#include <cmath>
#include <iostream>
#include <vector>

#include "NAM/wavenet/model.h"
#include "NAM/dsp.h"
#include "NAM/linear.h"

namespace test_wavenet
{
namespace test_condition_processing
{
// Helper function to create default (inactive) FiLM parameters
static nam::wavenet::_FiLMParams make_default_film_params()
{
  return nam::wavenet::_FiLMParams(false, false);
}

// Helper function to create LayerArrayParams with default FiLM parameters
static nam::wavenet::LayerArrayParams make_layer_array_params(
  const int input_size, const int condition_size, const int head_size, const int channels, const int bottleneck,
  std::vector<int>&& kernel_sizes, std::vector<int>&& dilations,
  const nam::activations::ActivationConfig& activation_config, const nam::wavenet::GatingMode gating_mode,
  const bool head_bias, const int groups_input, const int groups_input_mixin,
  const nam::wavenet::Layer1x1Params& layer1x1_params, const nam::wavenet::Head1x1Params& head1x1_params,
  const nam::activations::ActivationConfig& secondary_activation_config)
{
  auto film_params = make_default_film_params();
  // Duplicate activation_config, gating_mode, and secondary_activation_config for each layer (based on dilations size)
  std::vector<nam::activations::ActivationConfig> activation_configs(dilations.size(), activation_config);
  std::vector<nam::wavenet::GatingMode> gating_modes(dilations.size(), gating_mode);
  std::vector<nam::activations::ActivationConfig> secondary_activation_configs(
    dilations.size(), secondary_activation_config);
  return nam::wavenet::LayerArrayParams(
    input_size, condition_size, head_size, 1, 1, channels, bottleneck, std::move(kernel_sizes), std::move(dilations),
    std::move(activation_configs), std::move(gating_modes), head_bias, groups_input, groups_input_mixin,
    layer1x1_params, head1x1_params, std::move(secondary_activation_configs), film_params, film_params, film_params,
    film_params, film_params, film_params, film_params, film_params);
}

// Helper function to create a simple WaveNet with specified input and output channels
std::unique_ptr<nam::wavenet::WaveNet> create_simple_wavenet(
  const int in_channels, const int out_channels, std::unique_ptr<nam::DSP> condition_dsp = nullptr)
{
  const float head_scale = 1.0f;
  // Create a simple single-layer configuration
  const int input_size = in_channels;
  const int condition_size = condition_dsp != nullptr ? condition_dsp->NumOutputChannels() : in_channels;
  const int head_size = out_channels;
  const int channels = in_channels;
  const int bottleneck = channels;
  const int kernel_size = 1;
  std::vector<int> dilations{1};
  std::vector<int> kernel_sizes(dilations.size(), kernel_size);
  const auto activation = nam::activations::ActivationConfig::simple(nam::activations::ActivationType::ReLU);
  const nam::wavenet::GatingMode gating_mode = nam::wavenet::GatingMode::NONE;
  const bool head_bias = false;
  const bool with_head = false;
  const int groups = 1;
  const int groups_input_mixin = 1;
  nam::wavenet::Layer1x1Params layer1x1_params(true, 1);
  const bool head1x1_active = false;
  const int head1x1_groups = 1;
  nam::wavenet::Head1x1Params head1x1_params(head1x1_active, channels, head1x1_groups);

  nam::wavenet::LayerArrayParams params =
    make_layer_array_params(input_size, condition_size, head_size, channels, bottleneck, std::move(kernel_sizes),
                            std::move(dilations), activation, gating_mode, head_bias, groups, groups_input_mixin,
                            layer1x1_params, head1x1_params, nam::activations::ActivationConfig{});
  std::vector<nam::wavenet::LayerArrayParams> layer_array_params;
  layer_array_params.push_back(std::move(params));

  // Calculate weights needed based on channel counts
  // Rechannel: (in_channels, channels) = (in_channels, in_channels) = in_channels^2 weights
  // Layer: conv (channels, bottleneck, kernelSize=1) + bias = (in_channels, in_channels, 1) + in_channels =
  // in_channels^2 + in_channels Input mixin: (condition_size, bottleneck) = (condition_size, in_channels) =
  // condition_size * in_channels weights 1x1: (bottleneck, channels) + bias = (in_channels, in_channels) + in_channels
  // = in_channels^2 + in_channels Head rechannel: (bottleneck, head_size) = (in_channels, out_channels) = in_channels *
  // out_channels weights Head scale: 1
  std::vector<float> weights;

  // Rechannel weights (identity-like)
  for (int i = 0; i < channels; i++)
  {
    for (int j = 0; j < in_channels; j++)
    {
      weights.push_back((i == j) ? 1.0f : 0.0f);
    }
  }

  // Conv weights (identity-like)
  for (int i = 0; i < bottleneck; i++)
  {
    for (int j = 0; j < channels; j++)
    {
      weights.push_back((i == j) ? 1.0f : 0.0f);
    }
  }
  // Conv bias (zeros)
  for (int i = 0; i < bottleneck; i++)
  {
    weights.push_back(0.0f);
  }

  // Input mixin weights (condition_size -> bottleneck): weight matrix is (bottleneck, condition_size)
  // Identity mapping: output channel i maps to input channel i (for i < min(bottleneck, condition_size))
  for (int i = 0; i < bottleneck; i++)
  {
    for (int j = 0; j < condition_size; j++)
    {
      weights.push_back((i == j) ? 1.0f : 0.0f);
    }
  }

  // 1x1 weights (bottleneck -> channels): weight matrix is (channels, bottleneck)
  // Identity mapping: output channel i maps to input channel i (for i < min(channels, bottleneck))
  for (int i = 0; i < channels; i++)
  {
    for (int j = 0; j < bottleneck; j++)
    {
      weights.push_back((i == j) ? 1.0f : 0.0f);
    }
  }
  // 1x1 bias (zeros)
  for (int i = 0; i < channels; i++)
  {
    weights.push_back(0.0f);
  }

  // Head rechannel weights (bottleneck -> head_size): weight matrix is (head_size, bottleneck)
  // Identity mapping: output channel i maps to input channel i (for i < min(head_size, bottleneck))
  for (int i = 0; i < head_size; i++)
  {
    for (int j = 0; j < bottleneck; j++)
    {
      weights.push_back((i == j) ? 1.0f : 0.0f);
    }
  }

  weights.push_back(head_scale);

  return std::make_unique<nam::wavenet::WaveNet>(
    in_channels, layer_array_params, head_scale, with_head, std::nullopt, weights, std::move(condition_dsp), 48000.0);
}

// Test condition processing with condition_dsp
void test_with_condition_dsp()
{
  const int in_channels = 1;
  const int out_channels = 1;
  auto condition_dsp = create_simple_wavenet(in_channels, out_channels, nullptr);
  auto wavenet = create_simple_wavenet(in_channels, out_channels, std::move(condition_dsp));

  const int numFrames = 8;
  const int maxBufferSize = 64;
  wavenet->Reset(48000.0, maxBufferSize);

  // Create input with known values
  std::vector<NAM_SAMPLE> input(numFrames);
  for (int i = 0; i < numFrames; i++)
  {
    input[i] = (NAM_SAMPLE)(0.1f * i);
  }
  NAM_SAMPLE* inputPtrs[] = {input.data()};

  std::vector<NAM_SAMPLE> output(numFrames, 0.0f);
  NAM_SAMPLE* outputPtrs[] = {output.data()};

  wavenet->process(inputPtrs, outputPtrs, numFrames);

  // Verify output is non-zero and finite
  for (int i = 0; i < numFrames; i++)
  {
    assert(std::isfinite(output[i]));
  }
}

// Test with multiple input channels
void test_with_condition_dsp_multichannel()
{
  const int in_channels = 2;
  const int out_channels = 3;
  const int condition_channels = 5;
  std::unique_ptr<nam::wavenet::WaveNet> condition_dsp =
    create_simple_wavenet(in_channels, condition_channels, nullptr);
  auto wavenet = create_simple_wavenet(in_channels, out_channels, std::move(condition_dsp));

  const int numFrames = 8;
  const int maxBufferSize = 64;
  wavenet->Reset(48000.0, maxBufferSize);

  // Create input with known values (need 2 channels for in_channels=2)
  std::vector<NAM_SAMPLE> input1(numFrames);
  std::vector<NAM_SAMPLE> input2(numFrames);
  for (int i = 0; i < numFrames; i++)
  {
    input1[i] = (NAM_SAMPLE)(0.1f * i);
    input2[i] = (NAM_SAMPLE)(0.2f * i);
  }
  NAM_SAMPLE* inputPtrs[] = {input1.data(), input2.data()};

  // Allocate output buffers for all output channels (out_channels = 3)
  std::vector<NAM_SAMPLE> output1(numFrames, 0.0f);
  std::vector<NAM_SAMPLE> output2(numFrames, 0.0f);
  std::vector<NAM_SAMPLE> output3(numFrames, 0.0f);
  NAM_SAMPLE* outputPtrs[] = {output1.data(), output2.data(), output3.data()};

  wavenet->process(inputPtrs, outputPtrs, numFrames);

  // Verify output is non-zero and finite for all channels
  for (int i = 0; i < numFrames; i++)
  {
    assert(std::isfinite(output1[i]));
    assert(std::isfinite(output2[i]));
    assert(std::isfinite(output3[i]));
  }
}

void test_prewarm_linear_conditioner_separately()
{
  class CountingLinear : public nam::Linear
  {
  public:
    using Linear::Linear;

    void process(NAM_SAMPLE** input, NAM_SAMPLE** output, const int frames) override
    {
      frames_processed += frames;
      Linear::process(input, output, frames);
    }

    int frames_processed = 0;
  };

  constexpr int taps = 521;
  constexpr int block = 17;
  std::vector<float> weights(taps, 0.0f);
  weights.front() = 0.25f;
  weights.back() = 0.5f;
  auto conditioner = std::make_unique<CountingLinear>(1, 1, taps, false, weights, 48000.0,
                                                       nam::LinearImplementation::FFT);
  const auto* count = conditioner.get();
  auto model = create_simple_wavenet(1, 1, std::move(conditioner));
  auto reference = create_simple_wavenet(
    1, 1, std::make_unique<nam::Linear>(1, 1, taps, false, weights, 48000.0, nam::LinearImplementation::FFT));
  model->SetPrewarmOnReset(false);
  reference->SetPrewarmOnReset(false);
  model->Reset(48000.0, block);
  reference->Reset(48000.0, block);

  const NAM_SAMPLE constant = 0.375;
  NAM_SAMPLE settled, expected_settled;
  model->prewarm(&constant, &settled);
  reference->DSP::prewarm(&constant, &expected_settled);
  assert(count->frames_processed <= block);
  assert(std::abs(settled - expected_settled) < 1.0e-6);

  NAM_SAMPLE input[block], output[block], expected[block];
  NAM_SAMPLE* input_ptr = input;
  NAM_SAMPLE* output_ptr = output;
  NAM_SAMPLE* expected_ptr = expected;
  for (int offset = 0; offset < taps + block; offset += block)
  {
    for (int i = 0; i < block; ++i)
      input[i] = (NAM_SAMPLE)(0.25 * std::sin(0.13 * (offset + i)));
    model->process(&input_ptr, &output_ptr, block);
    reference->process(&input_ptr, &expected_ptr, block);
    for (int i = 0; i < block; ++i)
      assert(std::abs(output[i] - expected[i]) < 1.0e-6);
  }
}

} // namespace test_condition_processing
} // namespace test_wavenet
