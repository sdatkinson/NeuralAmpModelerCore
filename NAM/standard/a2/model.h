#pragma once

// Specialized WaveNet fast path for the A2-Full (Channels=8) and
// A2-Lite (Channels=3) models. Shares the same architecture shape; only
// the channel count differs.
//
// When NAM_ENABLE_A2_FAST is defined at build time, wavenet::create_config
// consults is_a2_shape() on every incoming WaveNet config and, on match,
// instantiates an A2FastModel<Channels> instead of the generic WaveNet.
//
// The baseline here is correct-but-unoptimized (plain column-major loops).
// Follow-up optimizations (unrolled GEMV, tap-major nest, factored
// per-kernel-size helpers) plug into the same class.

#if defined(NAM_ENABLE_A2_FAST)

  #include <array>
  #include <memory>
  #include <vector>

  #include "../../dsp.h"

  #include "../../model_config.h"
  #include "json.hpp"

namespace nam
{
namespace a2
{

/// \brief Number of layers in an A2 layer array.
constexpr int kNumLayers = 23;
/// \brief Kernel size of the layer-array head rechannel convolution.
constexpr int kHeadKernelSize = 16;
/// \brief LeakyReLU negative-slope used by every layer.
constexpr float kLeakySlope = 0.01f;

/// \brief Per-layer kernel sizes (fixed pattern shared by A2-Full + A2-Lite).
inline constexpr std::array<int, kNumLayers> kKernelSizes = {
  6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 15, 15, 6, 6, 6, 6, 6, 6, 6};

/// \brief Per-layer dilations (fixed pattern shared by A2-Full + A2-Lite).
inline constexpr std::array<int, kNumLayers> kDilations = {
  1, 3, 7, 17, 41, 101, 239, 1, 3, 7, 17, 41, 101, 239, 1, 13, 1, 3, 7, 17, 41, 101, 239};

/// \brief Strict detector: returns true iff config matches the A2 shape.
/// \param config   The "config" sub-object from a .nam WaveNet entry.
/// \param channels Out-param set to 3 (A2-Lite) or 8 (A2-Full) on match.
/// \return true if every architectural knob matches the A2 signature exactly.
bool is_a2_shape(const nlohmann::json& config, int* channels);

/// \brief Build a ModelConfig that instantiates the A2 fast path.
/// \pre is_a2_shape(config, ...) returned true.
std::unique_ptr<ModelConfig> create_a2_fast_config(const nlohmann::json& config, double sampleRate);

/// \brief Slimming setting of the A2 model described by the weights.
enum class SlimmingMode
{
  Lite,
  Full,
};

/// \brief Native sample rate in Hz for both A2 modes.
inline constexpr double kSampleRate = 48000.0;

/// \brief Build a mono A2 DSP that reports kSampleRate as its expected sample rate.
/// \param mode The A2 slimming setting.
/// \param weights Model weights in .nam order, borrowed for the duration of the call.
/// \return The DSP, or nullptr to use Core's built-in A2 implementation.
using Factory = std::unique_ptr<DSP> (*)(SlimmingMode mode, const std::vector<float>& weights);

/// \brief Set the factory for subsequent loads of 48 kHz models that match the A2 shape.
/// \param factory The factory to install, or nullptr to use Core's built-in implementation.
/// \return The previously installed factory, or nullptr if there was none.
///
/// Registration is thread-safe. Model loads can invoke the factory concurrently, and a load
/// already in progress may still use the previous factory.
Factory set_factory(Factory factory);

} // namespace a2
} // namespace nam

#endif // NAM_ENABLE_A2_FAST
