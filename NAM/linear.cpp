#include "linear.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <complex>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "registry.h"

#include <unsupported/Eigen/FFT>

namespace
{
struct LinearFFTDispatchEntry
{
  int max_taps;
  nam::LinearImplementation implementation;
  nam::LinearFFTPlan plan;
};

// Tuned using tools/bench_linear. The table keeps model-size policy separate
// from the DSP implementation.
constexpr std::array<LinearFFTDispatchEntry, 7> _LINEAR_FFT_DISPATCH{{
  {1024, nam::LinearImplementation::Direct, {128, 256}},
  {2048, nam::LinearImplementation::FFT, {128, 512}},
  {4096, nam::LinearImplementation::FFT, {128, 1024}},
  {8192, nam::LinearImplementation::FFT, {128, 2048}},
  {48000, nam::LinearImplementation::FFT, {64, 4096}},
  {240000, nam::LinearImplementation::FFT, {64, 8192}},
  {std::numeric_limits<int>::max(), nam::LinearImplementation::FFT, {64, 8192}},
}};

int _ceil_div(const int numerator, const int denominator)
{
  return (numerator + denominator - 1) / denominator;
}

// Adapted from AudioDSPTools dsp/Resample.h:
// https://github.com/sdatkinson/AudioDSPTools/blob/844680d118f0317565132c3c5e3aca5f5c976e7a/dsp/Resample.h
// Sample by integer output index to avoid accumulated timing error,
// and zero-pad the causal impulse response at both ends for cubic interpolation.
std::vector<float> _resample_impulse_response(const std::vector<float>& inputs, const double original_rate,
                                              const double desired_rate)
{
  const double ratio = desired_rate / original_rate;
  const double length = std::ceil(inputs.size() * ratio);
  if (!std::isfinite(length) || length > std::numeric_limits<int>::max())
    throw std::length_error("Resampled Linear impulse response is too large");
  // Even an IR shorter than one output sample needs its sample at t=0.
  std::vector<float> outputs((size_t)std::max(1.0, length));
  const auto sample = [&inputs](const long long index) -> double {
    return index < 0 || index >= (long long)inputs.size() ? 0.0 : inputs[(size_t)index];
  };
  for (size_t i = 0; i < outputs.size(); ++i)
  {
    const double position = i == 0 ? 0.0 : i / ratio;
    const long long index = (long long)std::floor(position);
    const double x = position - index;
    const double p[4] = {sample(index - 1), sample(index), sample(index + 1), sample(index + 2)};
    const double value =
      p[1]
      + 0.5 * x
          * (p[2] - p[0] + x * (2.0 * p[0] - 5.0 * p[1] + 4.0 * p[2] - p[3] + x * (3.0 * (p[1] - p[2]) + p[3] - p[0])));
    // An IR is integrated by convolution; compensate for the changed tap density.
    outputs[i] = (float)(value * (original_rate / desired_rate));
  }
  return outputs;
}

} // namespace

struct nam::LinearFFTState
{
  using Complex = std::complex<float>;

  struct TierChannelState
  {
    std::vector<float> input_time;
    std::vector<std::vector<Complex>> input_spectra;
    std::vector<Complex> accumulator;
    std::vector<float> ifft_time;
    int input_pos = 0;
    int spectrum_write_index = 0;
    int job_spectrum_write_index = 0;
    size_t job_work_index = 0;
    int job_ticks_remaining = 0;
    long long job_block_start = 0;
    bool job_active = false;
  };

  struct Tier
  {
    Eigen::FFT<float> fft;
    int offset = 0;
    int block_size = 0;
    int fft_size = 0;
    int spectrum_size = 0;
    int num_partitions = 0;
    bool runs_inline = false;
    std::vector<std::vector<std::vector<Complex>>> kernel_spectra;
    std::vector<std::vector<double>> constant_block_outputs;
    std::vector<TierChannelState> channels;
  };

  struct OutputChannelState
  {
    std::vector<float> output_ring;
  };

  int direct_taps = 0;
  int output_ring_size = 0;
  long long sample_index = 0;
  std::vector<Tier> tiers;
  std::vector<OutputChannelState> output_channels;
};

nam::Linear::Linear(const int in_channels, const int out_channels, const int receptive_field, const bool _bias,
                    const std::vector<float>& weights, const double expected_sample_rate,
                    const LinearImplementation implementation)
: nam::Buffer(in_channels, out_channels, receptive_field, expected_sample_rate)
, _requested_implementation(implementation)
, _active_implementation(LinearImplementation::Direct)
{
  if (in_channels != out_channels && in_channels != 1 && out_channels != 1)
    throw std::runtime_error("Linear requires equal channel counts or one input/output channel");
  const int kernels = in_channels == out_channels ? 1 : std::max(in_channels, out_channels);
  const int biases = in_channels == out_channels ? 1 : out_channels;
  const size_t coefficient_count = (size_t)receptive_field * kernels;
  if (weights.size() != coefficient_count + (_bias ? biases : 0))
    throw std::runtime_error("Linear parameter count does not match impulse responses and output biases");

  this->_impulse_response.resize(kernels);
  for (int k = 0; k < kernels; ++k)
    this->_impulse_response[k].assign(
      weights.begin() + (size_t)k * receptive_field, weights.begin() + (size_t)(k + 1) * receptive_field);
  this->_original_impulse_response = this->_impulse_response;
  this->_configure_weights();
  this->_bias.resize(out_channels, 0.0f);
  if (_bias)
    for (int ch = 0; ch < out_channels; ++ch)
      this->_bias[ch] = weights[coefficient_count + (biases == 1 ? 0 : ch)];

  this->_configure_implementation();
}

nam::Linear::~Linear() = default;

void nam::Linear::prewarm(const NAM_SAMPLE* constantInput, NAM_SAMPLE* constantOutput)
{
  if (mMaxBufferSize == 0)
    SetMaxBufferSize(NAM_DEFAULT_MAX_BUFFER_SIZE);

  const int in_channels = NumInputChannels();
  const int out_channels = NumOutputChannels();
  for (int ch = 0; ch < in_channels; ++ch)
  {
    auto& input = this->_input_buffers[ch];
    std::fill(input.begin(), input.end(), constantInput == nullptr ? 0.0f : (float)constantInput[ch]);
  }
  for (auto& output : this->_output_buffers)
    std::fill(output.begin(), output.end(), 0.0f);
  this->_reset_input_buffer();

  if (this->_fft_state != nullptr)
    this->_prewarm_fft();

  if (constantOutput != nullptr)
  {
    std::copy(this->_bias.begin(), this->_bias.end(), constantOutput);
    for (int path = 0; path < std::max(in_channels, out_channels); ++path)
    {
      const int input_channel = in_channels == 1 ? 0 : path;
      const int output_channel = out_channels == 1 ? 0 : path;
      const float value = this->_input_buffers[input_channel].front();
      if (value != 0.0f)
        constantOutput[output_channel] += this->_kernel_sums[this->_kernel_index(path)] * value;
    }
  }
}

void nam::Linear::_prewarm_fft()
{
  auto& state = *this->_fft_state;
  const int in_channels = NumInputChannels();
  state.sample_index = 0;
  for (auto& channel : state.output_channels)
    std::fill(channel.output_ring.begin(), channel.output_ring.end(), 0.0f);
  for (auto& tier : state.tiers)
    for (size_t path = 0; path < tier.channels.size(); ++path)
    {
      auto& channel = tier.channels[path];
      const float value = this->_input_buffers[in_channels == 1 ? 0 : path].front();
      std::fill(channel.input_time.begin(), channel.input_time.end(), 0.0f);
      std::fill(channel.accumulator.begin(), channel.accumulator.end(), LinearFFTState::Complex{});
      std::fill(channel.ifft_time.begin(), channel.ifft_time.end(), 0.0f);
      // Restore the staggered tier phases used by a newly initialized model.
      channel.input_pos = tier.runs_inline ? 0 : tier.block_size / 2;
      channel.spectrum_write_index = 0;
      channel.job_spectrum_write_index = 0;
      channel.job_work_index = 0;
      channel.job_ticks_remaining = 0;
      channel.job_block_start = 0;
      channel.job_active = false;

      if (value == 0.0f)
      {
        for (auto& spectrum : channel.input_spectra)
          std::fill(spectrum.begin(), spectrum.end(), LinearFFTState::Complex{});
        continue;
      }

      // Every completed input block in the history has the same spectrum.
      // Future writes replace all samples beyond input_pos before the next FFT.
      std::fill_n(channel.input_time.begin(), tier.block_size, value);
      const auto& spectrum = channel.input_spectra.front();
      tier.fft.fwd(channel.input_spectra.front().data(), channel.input_time.data(), tier.fft_size);
      for (size_t i = 1; i < channel.input_spectra.size(); ++i)
        std::copy(spectrum.begin(), spectrum.end(), channel.input_spectra[i].begin());

      // A completed block starts its contribution at block_start + offset.
      // Seed the remaining overlap-add output of blocks that began before sample zero.
      // The most recent completed block is included even if its job would still be pending.
      const auto& block_output = tier.constant_block_outputs[this->_kernel_index((int)path)];
      auto& ring = state.output_channels[path].output_ring;
      const int output_size = (int)block_output.size();
      for (int start = tier.offset - tier.block_size - channel.input_pos; start + output_size > 0;
           start -= tier.block_size)
        for (int i = std::max(0, -start); i < output_size; ++i)
          ring[start + i] += (float)(value * block_output[i]);
    }
}

bool nam::Linear::SupportsArbitrarySampleRate()
{
  const double training_rate = GetExpectedSampleRate();
  return std::isfinite(training_rate) && training_rate > 0.0;
}

void nam::Linear::process(NAM_SAMPLE** input, NAM_SAMPLE** output, const int num_frames)
{
  if (this->_active_implementation == LinearImplementation::FFT)
    this->_process_fft(input, output, num_frames);
  else
    this->_process_direct(input, output, num_frames);
}

void nam::Linear::Reset(const double sampleRate, const int maxBufferSize)
{
  if (!std::isfinite(sampleRate) || sampleRate <= 0.0)
    throw std::invalid_argument("Linear processing sample rate must be finite and positive");
  const double training_rate = GetExpectedSampleRate();
  if (training_rate != NAM_UNKNOWN_EXPECTED_SAMPLE_RATE && (!std::isfinite(training_rate) || training_rate <= 0.0))
    throw std::invalid_argument("Linear training sample rate must be finite and positive, or unknown (-1)");
  if (maxBufferSize < 0)
    throw std::invalid_argument("Linear maximum buffer size must be non-negative");

  auto impulse_responses = this->_original_impulse_response;
  if (training_rate != NAM_UNKNOWN_EXPECTED_SAMPLE_RATE && training_rate != sampleRate)
    for (auto& response : impulse_responses)
      response = _resample_impulse_response(response, training_rate, sampleRate);
  if (impulse_responses.front().size() + 32LL * maxBufferSize > std::numeric_limits<int>::max())
    throw std::length_error("Linear input buffer is too large");
  this->_impulse_response = std::move(impulse_responses);
  this->_receptive_field = (int)this->_impulse_response.front().size();
  this->_configure_weights();
  // SetMaxBufferSize rebuilds history and FFT state before any prewarming.
  nam::DSP::Reset(sampleRate, maxBufferSize);
}

void nam::Linear::SetMaxBufferSize(const int maxBufferSize)
{
  const long long input_buffer_size = this->_receptive_field + 32LL * maxBufferSize;
  if (maxBufferSize < 0 || input_buffer_size > std::numeric_limits<int>::max())
    throw std::length_error("Linear input buffer is too large");
  nam::Buffer::SetMaxBufferSize(maxBufferSize);
  // Match Buffer::_update_buffers_ capacity requirements before entering process().
  this->_set_receptive_field(this->_receptive_field, (int)input_buffer_size);
  for (auto& output : this->_output_buffers)
    output.resize(maxBufferSize);
  this->_configure_implementation();
}

void nam::Linear::_configure_weights()
{
  this->_weight.resize(this->_impulse_response.size());
  this->_kernel_sums.resize(this->_impulse_response.size());
  for (size_t k = 0; k < this->_weight.size(); ++k)
  {
    const auto& response = this->_impulse_response[k];
    this->_kernel_sums[k] = std::accumulate(response.begin(), response.end(), 0.0);
    this->_weight[k].resize(this->_receptive_field);
    for (int i = 0; i < this->_receptive_field; ++i)
      this->_weight[k](i) = response[this->_receptive_field - 1 - i];
  }
}

void nam::Linear::_configure_implementation()
{
  if (this->_requested_implementation == LinearImplementation::Direct)
    this->_active_implementation = LinearImplementation::Direct;
  else if (this->_requested_implementation == LinearImplementation::FFT)
    this->_active_implementation = LinearImplementation::FFT;
  else
    this->_active_implementation = linear::select_implementation(this->_receptive_field);

  if (this->_active_implementation == LinearImplementation::FFT)
    this->_configure_fft_state();
  else
    this->_fft_state.reset();
}

void nam::Linear::_configure_fft_state()
{
  this->_fft_state = std::make_unique<LinearFFTState>();
  auto& state = *this->_fft_state;
  const auto plan = linear::select_fft_plan(this->_receptive_field);
  state.direct_taps = std::min(this->_receptive_field, plan.direct_taps);
  state.sample_index = 0;

  this->_fft_direct_weight.resize(this->_impulse_response.size());
  for (size_t k = 0; k < this->_impulse_response.size(); ++k)
  {
    this->_fft_direct_weight[k].resize(state.direct_taps);
    for (int i = 0; i < state.direct_taps; ++i)
      this->_fft_direct_weight[k](i) = this->_impulse_response[k][state.direct_taps - 1 - i];
  }

  // The inline tier covers [head, 4 * head). Every subsequent power-of-two
  // tier starts at twice its block size, which gives it one full block of
  // scheduling slack. Once the tuned maximum block size is reached, the last
  // tier simply contains as many uniform partitions as are needed.
  int offset = state.direct_taps;
  int block_size = state.direct_taps;
  while (offset < this->_receptive_field)
  {
    const bool first_tier = state.tiers.empty();
    const int partitions = first_tier ? std::min(3, _ceil_div(this->_receptive_field - offset, block_size))
                           : block_size == plan.max_partition_size
                             ? _ceil_div(this->_receptive_field - offset, block_size)
                             : std::min(2, _ceil_div(this->_receptive_field - offset, block_size));

    auto& tier = state.tiers.emplace_back();
    tier.fft.SetFlag(Eigen::FFT<float>::HalfSpectrum);
    tier.offset = offset;
    tier.block_size = block_size;
    tier.fft_size = 2 * block_size;
    tier.spectrum_size = block_size + 1;
    tier.num_partitions = partitions;
    tier.runs_inline = first_tier;
    tier.kernel_spectra.resize(this->_impulse_response.size());
    tier.constant_block_outputs.resize(this->_impulse_response.size());
    std::vector<float> kernel_time(tier.fft_size, 0.0f);
    for (size_t k = 0; k < this->_impulse_response.size(); ++k)
    {
      auto& spectra = tier.kernel_spectra[k];
      spectra.assign(partitions, std::vector<LinearFFTState::Complex>(tier.spectrum_size));
      std::vector<double> folded_tap_prefix(block_size + 1, 0.0);
      for (int partition = 0; partition < partitions; partition++)
      {
        std::fill(kernel_time.begin(), kernel_time.end(), 0.0f);
        const int start = offset + partition * block_size;
        const int partition_size = std::min(block_size, this->_receptive_field - start);
        std::copy_n(this->_impulse_response[k].begin() + start, partition_size, kernel_time.begin());
        for (int i = 0; i < partition_size; ++i)
          folded_tap_prefix[i + 1] += kernel_time[i];
        tier.fft.fwd(spectra[partition].data(), kernel_time.data(), tier.fft_size);
      }

      // Convolving a block of ones with the folded partitions sums a sliding window of taps.
      std::partial_sum(folded_tap_prefix.begin(), folded_tap_prefix.end(), folded_tap_prefix.begin());
      auto& block_output = tier.constant_block_outputs[k];
      block_output.resize(tier.fft_size - 1);
      for (int i = 0; i < (int)block_output.size(); ++i)
        block_output[i] = folded_tap_prefix[std::min(i + 1, block_size)]
                          - folded_tap_prefix[std::max(i + 1 - block_size, 0)];
    }

    offset += partitions * block_size;
    if (block_size < plan.max_partition_size)
      block_size = std::min(2 * block_size, plan.max_partition_size);
  }

  const int channels_to_process = std::max(NumInputChannels(), NumOutputChannels());
  int largest_block_size = state.direct_taps;
  for (auto& tier : state.tiers)
  {
    largest_block_size = std::max(largest_block_size, tier.block_size);
    tier.channels.resize(channels_to_process);
    for (auto& channel : tier.channels)
    {
      channel.input_time.assign(tier.fft_size, 0.0f);
      channel.input_spectra.assign(
        tier.num_partitions, std::vector<LinearFFTState::Complex>(tier.spectrum_size, LinearFFTState::Complex{}));
      channel.accumulator.assign(tier.spectrum_size, LinearFFTState::Complex{});
      channel.ifft_time.assign(tier.fft_size, 0.0f);
      // Half-block phase offsets keep power-of-two tiers from all transforming
      // in the same callback. The leading inline tier must remain unshifted.
      channel.input_pos = tier.runs_inline ? 0 : tier.block_size / 2;
    }
  }

  state.output_ring_size = 4 * largest_block_size;
  state.output_channels.resize(channels_to_process);
  for (auto& channel : state.output_channels)
    channel.output_ring.assign(state.output_ring_size, 0.0f);

  // Create all FFT plans outside the audio callback.
  for (auto& tier : state.tiers)
  {
    std::vector<LinearFFTState::Complex> warm_spectrum(tier.spectrum_size);
    std::vector<float> warm_time(tier.fft_size, 0.0f);
    tier.fft.fwd(warm_spectrum.data(), warm_time.data(), tier.fft_size);
    tier.fft.inv(warm_time.data(), warm_spectrum.data(), tier.fft_size);
  }
}

void nam::Linear::_process_direct(NAM_SAMPLE** input, NAM_SAMPLE** output, const int num_frames)
{
  this->nam::Buffer::_update_buffers_(input, num_frames);

  const int in_channels = NumInputChannels();
  const int out_channels = NumOutputChannels();

  const int paths = std::max(in_channels, out_channels);
  for (int ch = 0; ch < out_channels; ++ch)
    std::fill_n(output[ch], num_frames, this->_bias[ch]);
  for (int path = 0; path < paths; ++path)
  {
    const int input_channel = in_channels == 1 ? 0 : path;
    const int output_channel = out_channels == 1 ? 0 : path;
    const auto& weight = this->_weight[this->_kernel_index(path)];
    for (int i = 0; i < num_frames; ++i)
    {
      const long offset = this->_input_buffer_offset - this->_receptive_field + i + 1;
      auto input_vec =
        Eigen::Map<const Eigen::VectorXf>(&this->_input_buffers[input_channel][offset], this->_receptive_field);
      output[output_channel][i] += weight.dot(input_vec);
    }
  }

  // Prepare for next call:
  nam::Buffer::_advance_input_buffer_(num_frames);
}

void nam::Linear::_process_fft(NAM_SAMPLE** input, NAM_SAMPLE** output, const int num_frames)
{
  this->nam::Buffer::_update_buffers_(input, num_frames);

  const int in_channels = NumInputChannels();
  const int out_channels = NumOutputChannels();
  const int channels_to_process = std::max(in_channels, out_channels);
  auto& state = *this->_fft_state;
  const int direct_taps = state.direct_taps;

  for (int i = 0; i < num_frames; i++)
  {
    for (int ch = 0; ch < out_channels; ++ch)
      output[ch][i] = this->_bias[ch];
    const long direct_offset = this->_input_buffer_offset - direct_taps + i + 1;
    for (int ch = 0; ch < channels_to_process; ch++)
    {
      const int input_channel = in_channels == 1 ? 0 : ch;
      const int output_channel = out_channels == 1 ? 0 : ch;
      this->_advance_fft_jobs(ch);

      const int ring_index = (int)(state.sample_index % state.output_ring_size);
      const float tail = state.output_channels[ch].output_ring[ring_index];
      state.output_channels[ch].output_ring[ring_index] = 0.0f;

      auto input_vec =
        Eigen::Map<const Eigen::VectorXf>(&this->_input_buffers[input_channel][direct_offset], direct_taps);
      output[output_channel][i] += this->_fft_direct_weight[this->_kernel_index(ch)].dot(input_vec);
      output[output_channel][i] += tail;

      for (size_t tier_index = 0; tier_index < state.tiers.size(); ++tier_index)
      {
        auto& tier = state.tiers[tier_index];
        auto& channel = tier.channels[ch];
        // Read the buffered input so output writes cannot corrupt aliased input.
        channel.input_time[channel.input_pos] = this->_input_buffers[input_channel][this->_input_buffer_offset + i];
        channel.input_pos++;
        if (channel.input_pos == tier.block_size)
        {
          const long long block_start = state.sample_index - tier.block_size + 1;
          this->_start_fft_block((int)tier_index, ch, block_start);
          channel.input_pos = 0;
        }
      }
    }

    state.sample_index++;
  }

  nam::Buffer::_advance_input_buffer_(num_frames);
}

void nam::Linear::_advance_fft_jobs(const int channel_index)
{
  for (size_t tier_index = 0; tier_index < this->_fft_state->tiers.size(); ++tier_index)
    this->_advance_fft_job((int)tier_index, channel_index);
}

void nam::Linear::_advance_fft_job(const int tier_index, const int channel_index)
{
  auto& tier = this->_fft_state->tiers[tier_index];
  auto& channel = tier.channels[channel_index];
  if (!channel.job_active)
    return;

  const size_t total_work = (size_t)tier.num_partitions * tier.spectrum_size;
  const size_t remaining_work = total_work - channel.job_work_index;
  const size_t work_this_tick =
    (remaining_work + (size_t)channel.job_ticks_remaining - 1) / (size_t)channel.job_ticks_remaining;
  const size_t work_end = std::min(total_work, channel.job_work_index + work_this_tick);
  while (channel.job_work_index < work_end)
  {
    const int partition = (int)(channel.job_work_index / (size_t)tier.spectrum_size);
    const int bin = (int)(channel.job_work_index % (size_t)tier.spectrum_size);
    int input_spectrum_index = channel.job_spectrum_write_index - partition;
    if (input_spectrum_index < 0)
      input_spectrum_index += tier.num_partitions;
    channel.accumulator[bin] += channel.input_spectra[input_spectrum_index][bin]
                                * tier.kernel_spectra[this->_kernel_index(channel_index)][partition][bin];
    channel.job_work_index++;
  }
  channel.job_ticks_remaining--;
  if (channel.job_work_index == total_work)
    this->_finish_fft_block(tier_index, channel_index);
}

void nam::Linear::_start_fft_block(const int tier_index, const int channel_index, const long long block_start)
{
  auto& tier = this->_fft_state->tiers[tier_index];
  auto& channel = tier.channels[channel_index];
  assert(!channel.job_active);

  channel.job_spectrum_write_index = channel.spectrum_write_index;
  auto& current_spectrum = channel.input_spectra[channel.job_spectrum_write_index];
  tier.fft.fwd(current_spectrum.data(), channel.input_time.data(), tier.fft_size);
  std::fill(channel.accumulator.begin(), channel.accumulator.end(), LinearFFTState::Complex{});
  channel.job_work_index = 0;
  channel.job_ticks_remaining = tier.runs_inline ? 1 : tier.block_size;
  channel.job_block_start = block_start;
  channel.job_active = true;

  channel.spectrum_write_index++;
  if (channel.spectrum_write_index == tier.num_partitions)
    channel.spectrum_write_index = 0;

  std::fill(channel.input_time.begin(), channel.input_time.begin() + tier.block_size, 0.0f);

  if (tier.runs_inline)
    this->_advance_fft_job(tier_index, channel_index);
}

void nam::Linear::_finish_fft_block(const int tier_index, const int channel_index)
{
  auto& state = *this->_fft_state;
  auto& tier = state.tiers[tier_index];
  auto& channel = tier.channels[channel_index];

  tier.fft.inv(channel.ifft_time.data(), channel.accumulator.data(), tier.fft_size);

  const long long output_start = channel.job_block_start + tier.offset;
  auto& output_ring = state.output_channels[channel_index].output_ring;
  for (int i = 0; i < tier.fft_size - 1; i++)
  {
    const int ring_index = (int)((output_start + i) % state.output_ring_size);
    output_ring[ring_index] += channel.ifft_time[i];
  }
  channel.job_active = false;
}

nam::LinearImplementation nam::linear::parse_implementation(const std::string& implementation)
{
  std::string normalized = implementation;
  std::transform(
    normalized.begin(), normalized.end(), normalized.begin(), [](unsigned char c) { return (char)std::tolower(c); });

  if (normalized == "auto")
    return LinearImplementation::Auto;
  if (normalized == "direct" || normalized == "legacy" || normalized == "old")
    return LinearImplementation::Direct;
  if (normalized == "fft" || normalized == "partitioned_fft" || normalized == "partitioned-fft")
    return LinearImplementation::FFT;
  throw std::runtime_error("Unsupported Linear implementation: " + implementation);
}

std::string nam::linear::implementation_to_string(const LinearImplementation implementation)
{
  switch (implementation)
  {
    case LinearImplementation::Auto: return "auto";
    case LinearImplementation::Direct: return "direct";
    case LinearImplementation::FFT: return "fft";
  }
  throw std::runtime_error("Unsupported Linear implementation enum");
}

nam::LinearFFTPlan nam::linear::select_fft_plan(const int receptive_field)
{
  for (const auto& entry : _LINEAR_FFT_DISPATCH)
    if (receptive_field <= entry.max_taps)
      return entry.plan;
  throw std::runtime_error("No Linear FFT dispatch entry for receptive field");
}

nam::LinearImplementation nam::linear::select_implementation(const int receptive_field)
{
  for (const auto& entry : _LINEAR_FFT_DISPATCH)
    if (receptive_field <= entry.max_taps)
      return entry.implementation;
  throw std::runtime_error("No Linear implementation dispatch entry for receptive field");
}

nam::linear::LinearConfig nam::linear::parse_config_json(const nlohmann::json& config)
{
  LinearConfig c;
  c.receptive_field = config["receptive_field"];
  c.bias = config["bias"];
  // Default to 1 channel in/out for backward compatibility
  c.in_channels = config.value("in_channels", 1);
  c.out_channels = config.value("out_channels", 1);
  c.implementation = parse_implementation(config.value("implementation", "auto"));
  return c;
}

std::unique_ptr<nam::DSP> nam::linear::LinearConfig::create(std::vector<float> weights, double sampleRate)
{
  return std::make_unique<nam::Linear>(
    in_channels, out_channels, receptive_field, bias, weights, sampleRate, implementation);
}

std::unique_ptr<nam::ModelConfig> nam::linear::create_config(const nlohmann::json& config, double sampleRate)
{
  (void)sampleRate;
  auto c = std::make_unique<LinearConfig>();
  auto parsed = parse_config_json(config);
  *c = parsed;
  return c;
}

namespace
{
static nam::ConfigParserHelper _register_Linear("Linear", nam::linear::create_config);
}
