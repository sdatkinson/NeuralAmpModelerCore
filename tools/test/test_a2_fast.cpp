// Numerical verification for the A2 fast-path WaveNet:
// for a config that matches the A2 shape, the fast path must produce the same
// output as the generic WaveNet on the same input and weights.
//
// Built only when NAM_ENABLE_A2_FAST is defined at compile time.

#if defined(NAM_ENABLE_A2_FAST)

  #include <algorithm>
  #include <cassert>
  #include <cmath>
  #include <cstdint>
  #include <iostream>
  #include <memory>
  #include <random>
  #include <string>
  #include <utility>
  #include <vector>

  #include "json.hpp"

  #include "NAM/dsp.h"
  #include "NAM/get_dsp.h"
  #include "NAM/standard/a2/model.h"
  #include "NAM/wavenet/model.h"

  #include "allocation_tracking.h"

namespace test_a2_fast
{
namespace
{

// Build a JSON config with the A2 shape, parameterized by channel count
// (3 = A2-Lite, 8 = A2-Full). Follows the real .nam schema so both the
// strict detector and the generic parser accept it.
nlohmann::json build_a2_config(int channels)
{
  using nlohmann::json;

  json activation = json::array();
  json gating_mode = json::array();
  json secondary = json::array();
  for (int i = 0; i < nam::a2::kNumLayers; i++)
  {
    activation.push_back({{"type", "LeakyReLU"}, {"negative_slope", nam::a2::kLeakySlope}});
    gating_mode.push_back("none");
    secondary.push_back(nullptr);
  }

  json kernel_sizes = json::array();
  json dilations = json::array();
  for (int i = 0; i < nam::a2::kNumLayers; i++)
  {
    kernel_sizes.push_back(nam::a2::kKernelSizes[i]);
    dilations.push_back(nam::a2::kDilations[i]);
  }

  json film_inactive = {{"active", false}, {"shift", true}, {"groups", 1}};

  json layer;
  layer["input_size"] = 1;
  layer["condition_size"] = 1;
  layer["channels"] = channels;
  layer["bottleneck"] = channels;
  layer["kernel_sizes"] = kernel_sizes;
  layer["dilations"] = dilations;
  layer["activation"] = activation;
  layer["gating_mode"] = gating_mode;
  layer["secondary_activation"] = secondary;
  layer["head"] = {{"out_channels", 1}, {"kernel_size", nam::a2::kHeadKernelSize}, {"bias", true}};
  layer["head1x1"] = {{"active", false}, {"out_channels", 1}, {"groups", 1}};
  layer["layer1x1"] = {{"active", true}, {"groups", 1}};
  layer["conv_pre_film"] = film_inactive;
  layer["conv_post_film"] = film_inactive;
  layer["input_mixin_pre_film"] = film_inactive;
  layer["input_mixin_post_film"] = film_inactive;
  layer["activation_pre_film"] = film_inactive;
  layer["activation_post_film"] = film_inactive;
  layer["layer1x1_post_film"] = film_inactive;
  layer["head1x1_post_film"] = film_inactive;
  layer["groups_input"] = 1;
  layer["groups_input_mixin"] = 1;

  json config;
  config["layers"] = json::array({layer});
  config["head_scale"] = 0.01f;
  return config;
}

// Weight count for the A2 layer array with the given channel count.
// Must match the order and sizes expected by both the generic WaveNet parser
// and A2FastModel::_load_weights.
int a2_weight_count(int channels)
{
  const int bn = channels;
  int total = /*rechannel*/ channels;
  for (int i = 0; i < nam::a2::kNumLayers; i++)
  {
    const int K = nam::a2::kKernelSizes[i];
    total += bn * channels * K + bn; // conv1d weights + bias
    total += bn; // input mixin (no bias)
    total += channels * bn + channels; // layer1x1 + bias
  }
  total += channels * nam::a2::kHeadKernelSize + 1; // head rechannel + bias
  total += 1; // trailing head_scale (read by WaveNet::set_weights_)
  return total;
}

std::vector<float> make_deterministic_weights(int count, uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
  std::vector<float> w(count);
  for (auto& x : w)
    x = dist(rng);
  return w;
}

std::vector<NAM_SAMPLE> make_test_input(int num_frames, double sample_rate)
{
  std::vector<NAM_SAMPLE> in(num_frames);
  // Two-tone signal so the network sees varied content.
  for (int i = 0; i < num_frames; i++)
  {
    const double t = static_cast<double>(i) / sample_rate;
    in[i] = static_cast<NAM_SAMPLE>(0.25 * std::sin(2.0 * M_PI * 220.0 * t) + 0.10 * std::sin(2.0 * M_PI * 1230.0 * t));
  }
  return in;
}

std::vector<NAM_SAMPLE> run_dsp(nam::DSP& dsp, const std::vector<NAM_SAMPLE>& input, int block_size)
{
  // Reset also prewarms.
  dsp.Reset(48000.0, block_size);
  std::vector<NAM_SAMPLE> out(input.size(), static_cast<NAM_SAMPLE>(0));
  int pos = 0;
  const int total = static_cast<int>(input.size());
  while (pos < total)
  {
    const int n = std::min(block_size, total - pos);
    const NAM_SAMPLE* in_ptr = input.data() + pos;
    NAM_SAMPLE* out_ptr = out.data() + pos;
    const NAM_SAMPLE* in_arr[] = {in_ptr};
    NAM_SAMPLE* out_arr[] = {out_ptr};
    dsp.process(const_cast<NAM_SAMPLE**>(in_arr), out_arr, n);
    pos += n;
  }
  return out;
}

std::vector<NAM_SAMPLE> process_dsp(nam::DSP& dsp, const std::vector<NAM_SAMPLE>& input, int block_size)
{
  std::vector<NAM_SAMPLE> out(input.size(), static_cast<NAM_SAMPLE>(0));
  int pos = 0;
  const int total = static_cast<int>(input.size());
  while (pos < total)
  {
    const int n = std::min(block_size, total - pos);
    const NAM_SAMPLE* in_ptr = input.data() + pos;
    NAM_SAMPLE* out_ptr = out.data() + pos;
    const NAM_SAMPLE* in_arr[] = {in_ptr};
    NAM_SAMPLE* out_arr[] = {out_ptr};
    dsp.process(const_cast<NAM_SAMPLE**>(in_arr), out_arr, n);
    pos += n;
  }
  return out;
}

void compare(const std::vector<NAM_SAMPLE>& a, const std::vector<NAM_SAMPLE>& b, int channels, int block_size,
             double tol)
{
  assert(a.size() == b.size());
  double max_diff = 0.0;
  int max_i = 0;
  for (size_t i = 0; i < a.size(); i++)
  {
    const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    if (d > max_diff)
    {
      max_diff = d;
      max_i = static_cast<int>(i);
    }
  }
  if (!(max_diff < tol))
  {
    std::cerr << "A2FastModel<" << channels << "> diverges from generic WaveNet "
              << "(block=" << block_size << "): max |diff| = " << max_diff << " at i=" << max_i
              << " (generic=" << a[max_i] << ", fast=" << b[max_i] << ")" << std::endl;
    assert(false);
  }
}

} // namespace

void test_detector_matches_lite()
{
  auto cfg = build_a2_config(3);
  int ch = 0;
  assert(nam::a2::is_a2_shape(cfg, &ch));
  assert(ch == 3);
}

void test_detector_matches_full()
{
  auto cfg = build_a2_config(8);
  int ch = 0;
  assert(nam::a2::is_a2_shape(cfg, &ch));
  assert(ch == 8);
}

void test_detector_accepts_nonstandard_head_scale()
{
  auto cfg = build_a2_config(8);
  cfg["head_scale"] = 0.0042f;
  int ch = 0;
  assert(nam::a2::is_a2_shape(cfg, &ch));
  assert(ch == 8);
}

void test_detector_rejects_wrong_channels()
{
  auto cfg = build_a2_config(3);
  cfg["layers"][0]["channels"] = 4;
  cfg["layers"][0]["bottleneck"] = 4;
  assert(!nam::a2::is_a2_shape(cfg, nullptr));
}

void test_detector_rejects_wrong_kernel_sizes()
{
  auto cfg = build_a2_config(8);
  cfg["layers"][0]["kernel_sizes"][0] = 7; // tweak first entry
  assert(!nam::a2::is_a2_shape(cfg, nullptr));
}

void test_detector_rejects_wrong_activation()
{
  auto cfg = build_a2_config(8);
  cfg["layers"][0]["activation"][0] = {{"type", "Tanh"}};
  assert(!nam::a2::is_a2_shape(cfg, nullptr));
}

void test_detector_rejects_gating()
{
  auto cfg = build_a2_config(3);
  cfg["layers"][0]["gating_mode"][0] = "gated";
  assert(!nam::a2::is_a2_shape(cfg, nullptr));
}

// A condition DSP routes the conditioning signal through a nested model; the fast
// path has no such stage. The nested model holds its own weights, so the parent
// weight stream is unchanged and only the detector can catch this -- otherwise the
// fast path would silently produce different audio than the generic WaveNet.
void test_detector_rejects_condition_dsp()
{
  auto cfg = build_a2_config(8);
  cfg["condition_dsp"] = {{"version", "0.5.0"},
                          {"architecture", "Linear"},
                          {"config", nlohmann::json::object()},
                          {"weights", nlohmann::json::array()}};
  assert(!nam::a2::is_a2_shape(cfg, nullptr));
}

// Legacy boolean `gated` (pre-gating_mode schema) maps to GATED layers in the
// generic parser, which the fast path does not implement.
void test_detector_rejects_legacy_gated()
{
  auto cfg = build_a2_config(3);
  cfg["layers"][0]["gated"] = true;
  assert(!nam::a2::is_a2_shape(cfg, nullptr));
}

void test_matches_generic(int channels)
{
  const auto cfg = build_a2_config(channels);
  const int weight_count = a2_weight_count(channels);
  const auto weights = make_deterministic_weights(weight_count, /*seed=*/0xA2FA500u + channels);

  // Fast path: build through the explicit A2 factory.
  auto fast_cfg = nam::a2::create_a2_fast_config(cfg, 48000.0);
  std::vector<float> w_fast = weights;
  auto fast_dsp = fast_cfg->create(std::move(w_fast), 48000.0);

  // Generic path: call parse_config_json directly so the dispatcher's A2 shortcut
  // doesn't kick in. This gives us the reference WaveNet against the same config.
  auto generic_cfg = nam::wavenet::parse_config_json(cfg, 48000.0);
  std::vector<float> w_gen = weights;
  auto generic_dsp = generic_cfg.create(std::move(w_gen), 48000.0);

  // Exercise with two block sizes to catch any off-by-one in the ring-buffer rewind.
  const int total = 2048;
  const auto input = make_test_input(total, 48000.0);
  for (int block : {64, 256})
  {
    const auto out_generic = run_dsp(*generic_dsp, input, block);
    const auto out_fast = run_dsp(*fast_dsp, input, block);
    // 1e-5 is what nam2c_verify.py uses as its byte-exactness threshold; allow a little
    // slack because the generic path sums through Eigen and may reorder FMAs.
    compare(out_generic, out_fast, channels, block, /*tol=*/5e-5);
  }
}

void test_matches_generic_lite()
{
  test_matches_generic(3);
}

void test_matches_generic_full()
{
  test_matches_generic(8);
}

// The fast path must report the same prewarm count as the generic WaveNet it
// replaces; otherwise Reset() warms the two by a different number of samples and
// their first post-Reset output can diverge (regression guard for the A2 prewarm
// off-by-one). Builds both from the identical config via the same dual path as
// test_matches_generic.
void test_prewarm_matches_generic(int channels)
{
  const auto cfg = build_a2_config(channels);
  const int weight_count = a2_weight_count(channels);
  const auto weights = make_deterministic_weights(weight_count, /*seed=*/0xA2FA500u + channels);

  auto fast_cfg = nam::a2::create_a2_fast_config(cfg, 48000.0);
  std::vector<float> w_fast = weights;
  auto fast_dsp = fast_cfg->create(std::move(w_fast), 48000.0);

  auto generic_cfg = nam::wavenet::parse_config_json(cfg, 48000.0);
  std::vector<float> w_gen = weights;
  auto generic_dsp = generic_cfg.create(std::move(w_gen), 48000.0);

  assert(fast_dsp->GetPrewarmSamples() == generic_dsp->GetPrewarmSamples());
}

void test_prewarm_matches_generic_lite()
{
  test_prewarm_matches_generic(3);
}

void test_prewarm_matches_generic_full()
{
  test_prewarm_matches_generic(8);
}

// With no cache, Reset() uses the legacy silence-processing prewarm and caches
// its steady state. Process more than a receptive field of audio to disturb every
// convolution history, restore the cached prewarm, then require the same audio to
// produce exactly the same output as it did after the legacy prewarm.
void test_cached_prewarm_dsp(nam::DSP& dsp, int channels, const std::string& implementation)
{
  const int block_size = 64;
  dsp.Reset(48000.0, block_size);
  const auto input = make_test_input(dsp.GetPrewarmSamples() + block_size, 48000.0);
  const auto expected = process_dsp(dsp, input, block_size);

  // Cached restoration must not fall back to DSP::prewarm(), which allocates
  // silence buffers and processes the full receptive field.
  const std::string test_name = implementation + "<" + std::to_string(channels) + ">::cached prewarm";
  allocation_tracking::run_allocation_test_no_allocations(
    nullptr, [&]() { dsp.prewarm(); }, nullptr, test_name.c_str());

  const auto actual = process_dsp(dsp, input, block_size);
  compare(expected, actual, channels, block_size, /*tol=*/1.0e-12);

  const NAM_SAMPLE constant = 0.625;
  NAM_SAMPLE expected_constant_output;
  dsp.DSP::prewarm(&constant, &expected_constant_output);
  const std::vector<NAM_SAMPLE> probe(input.begin(), input.begin() + block_size);
  const auto expected_after_constant = process_dsp(dsp, probe, block_size);

  NAM_SAMPLE actual_constant_output;
  dsp.prewarm(&constant, &actual_constant_output);
  assert(actual_constant_output == expected_constant_output);
  const auto actual_after_constant = process_dsp(dsp, probe, block_size);
  compare(expected_after_constant, actual_after_constant, channels, block_size, /*tol=*/1.0e-12);

  allocation_tracking::run_allocation_test_no_allocations(
    nullptr, [&]() { dsp.prewarm(&constant, &actual_constant_output); }, nullptr, test_name.c_str());
  assert(actual_constant_output == expected_constant_output);
  const auto actual_after_cached_constant = process_dsp(dsp, probe, block_size);
  compare(expected_after_constant, actual_after_cached_constant, channels, block_size, /*tol=*/1.0e-12);

  dsp.prewarm();
  const auto actual_after_silence = process_dsp(dsp, probe, block_size);
  const std::vector<NAM_SAMPLE> expected_after_silence(expected.begin(), expected.begin() + block_size);
  compare(expected_after_silence, actual_after_silence, channels, block_size, /*tol=*/1.0e-12);
}

void test_cached_prewarm(int channels)
{
  const auto cfg = build_a2_config(channels);
  const auto weights = make_deterministic_weights(a2_weight_count(channels), /*seed=*/0xA2CA000u + channels);

  auto fast_cfg = nam::a2::create_a2_fast_config(cfg, 48000.0);
  std::vector<float> w_fast = weights;
  auto fast_dsp = fast_cfg->create(std::move(w_fast), 48000.0);
  test_cached_prewarm_dsp(*fast_dsp, channels, "A2FastModel");

  auto generic_cfg = nam::wavenet::parse_config_json(cfg, 48000.0);
  std::vector<float> w_generic = weights;
  auto generic_dsp = generic_cfg.create(std::move(w_generic), 48000.0);
  test_cached_prewarm_dsp(*generic_dsp, channels, "WaveNet");
}

void test_cached_prewarm_lite()
{
  test_cached_prewarm(3);
}

void test_cached_prewarm_full()
{
  test_cached_prewarm(8);
}

// Real-time safety: once the DSP has been Reset (buffers sized, prewarmed),
// subsequent process() calls must not allocate or free heap memory. Uses the
// same allocation-tracking infrastructure as the generic WaveNet RT-safety
// tests (tools/test/allocation_tracking.{h,cpp}) — overridden malloc/free and
// global new/delete increment counters while tracking is enabled.
void test_process_realtime_safe(int channels)
{
  const auto cfg = build_a2_config(channels);
  const int weight_count = a2_weight_count(channels);
  const auto weights = make_deterministic_weights(weight_count, /*seed=*/0xA2FA500u + channels);

  auto fast_cfg = nam::a2::create_a2_fast_config(cfg, 48000.0);
  std::vector<float> w_fast = weights;
  auto fast_dsp = fast_cfg->create(std::move(w_fast), 48000.0);

  const int max_buffer = 256;
  const std::string reset_test = "A2FastModel<" + std::to_string(channels) + ">::Reset";
  allocation_tracking::run_allocation_test_no_allocations(
    nullptr, [&]() { fast_dsp->Reset(48000.0, max_buffer); }, nullptr, reset_test.c_str());

  const int total = 4 * max_buffer + 1;
  const auto input = make_test_input(total, 48000.0);
  const auto expected = process_dsp(*fast_dsp, input, max_buffer);
  for (int capacity : {63, 128, 1024, 4096, max_buffer})
  {
    allocation_tracking::run_allocation_test_no_allocations(
      nullptr, [&]() { fast_dsp->Reset(48000.0, capacity); }, nullptr, reset_test.c_str());
    const auto actual = process_dsp(*fast_dsp, input, total);
    compare(expected, actual, channels, capacity, /*tol=*/1.0e-6);
  }

  std::vector<NAM_SAMPLE> output(total, 0.0);

  // Warm up caches / any lazy init with one untracked pass.
  {
    const NAM_SAMPLE* in = input.data();
    NAM_SAMPLE* out = output.data();
    const NAM_SAMPLE* in_arr[] = {in};
    NAM_SAMPLE* out_arr[] = {out};
    fast_dsp->process(const_cast<NAM_SAMPLE**>(in_arr), out_arr, max_buffer);
  }

  for (int block : {1, 32, 64, 128, 256, total})
  {
    std::string test_name = "A2FastModel<" + std::to_string(channels) + ">::process block=" + std::to_string(block);
    allocation_tracking::run_allocation_test_no_allocations(
      nullptr,
      [&]() {
        int pos = 0;
        while (pos + block <= total)
        {
          const NAM_SAMPLE* in = input.data() + pos;
          NAM_SAMPLE* out = output.data() + pos;
          const NAM_SAMPLE* in_arr[] = {in};
          NAM_SAMPLE* out_arr[] = {out};
          fast_dsp->process(const_cast<NAM_SAMPLE**>(in_arr), out_arr, block);
          pos += block;
        }
      },
      nullptr, test_name.c_str());
  }
}

void test_process_realtime_safe_lite()
{
  test_process_realtime_safe(3);
}

void test_process_realtime_safe_full()
{
  test_process_realtime_safe(8);
}

void test_factory(int channels, nam::a2::SlimmingMode expectedMode)
{
  using nam::a2::SlimmingMode;

  struct OtherImplementation : public nam::DSP
  {
    OtherImplementation(SlimmingMode mode, const std::vector<float>& weights)
    : nam::DSP(1, 1, nam::a2::kSampleRate)
    , mode(mode)
    , weights(weights)
    {
    }

    SlimmingMode mode;
    std::vector<float> weights;
  };

  const auto weights = make_deterministic_weights(a2_weight_count(channels), /*seed=*/0xFAC7u + channels);
  nlohmann::json model = {{"version", nam::LATEST_FULLY_SUPPORTED_NAM_FILE_VERSION},
                          {"architecture", "WaveNet"},
                          {"config", build_a2_config(channels)},
                          {"weights", weights},
                          {"sample_rate", nam::a2::kSampleRate}};
  const auto load = [&model]() { return nam::get_dsp(model, {.prewarm = false}); };
  const nam::a2::Factory factory = [](SlimmingMode mode, const std::vector<float>& w) -> std::unique_ptr<nam::DSP> {
    return std::make_unique<OtherImplementation>(mode, w);
  };

  const auto previous = nam::a2::set_factory(factory);
  assert(previous == nullptr);

  const auto other = load();
  const auto* implementation = dynamic_cast<const OtherImplementation*>(other.get());
  assert(implementation != nullptr);
  assert(implementation->mode == expectedMode);
  assert(implementation->weights == weights);
  assert(implementation->GetExpectedSampleRate() == nam::a2::kSampleRate);

  // Topology alone doesn't establish that the model was trained at 48 kHz.
  model["sample_rate"] = 44100.0;
  const auto non48k = load();
  assert(dynamic_cast<OtherImplementation*>(non48k.get()) == nullptr);
  assert(non48k->GetExpectedSampleRate() == 44100.0);
  model.erase("sample_rate");
  const auto unknownRate = load();
  assert(dynamic_cast<OtherImplementation*>(unknownRate.get()) == nullptr);
  assert(unknownRate->GetExpectedSampleRate() == -1.0);
  model["sample_rate"] = nam::a2::kSampleRate;

  const nam::a2::Factory decline = [](SlimmingMode, const std::vector<float>&) -> std::unique_ptr<nam::DSP> {
    return nullptr;
  };
  const auto replaced = nam::a2::set_factory(decline);
  assert(replaced == factory);
  auto declined = load();
  assert(dynamic_cast<OtherImplementation*>(declined.get()) == nullptr);

  const auto removed = nam::a2::set_factory(previous);
  assert(removed == decline);
  auto builtin = load();
  const auto input = make_test_input(1024, nam::a2::kSampleRate);
  assert(run_dsp(*builtin, input, 64) == run_dsp(*declined, input, 64));
}

void test_factory_lite()
{
  test_factory(3, nam::a2::SlimmingMode::Lite);
}

void test_factory_full()
{
  test_factory(8, nam::a2::SlimmingMode::Full);
}

} // namespace test_a2_fast

#endif // NAM_ENABLE_A2_FAST
