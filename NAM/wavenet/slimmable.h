#pragma once

#include <atomic>
#include <memory>
#include <vector>

#include "../dsp.h"
#include "json.hpp"
#include "../model_config.h"
#include "../slimmable.h"
#include "model.h"

namespace nam
{
namespace slimmable_wavenet
{

/// \brief A WaveNet model that supports per-layer-array dynamic channel reduction
///
/// Stores the full WaveNet LayerArrayParams and weights. Each layer array has its
/// own allowed_channels list (from the "slimmable" config field). On SetSlimmableSize(),
/// maps the ratio to a channel count per array, extracts a weight subset, builds
/// modified LayerArrayParams, and constructs a replacement WaveNet published to a staging
/// slot (release). process() takes the slot (acquire/release) and installs the new WaveNet
/// before DSP.
///
/// The handoff uses raw pointers through std::atomic<T*> slots, which are lock-free on all
/// supported platforms. (std::atomic<std::shared_ptr<T>> is not lock-free anywhere: libc++
/// implements it with a process-wide pool of 32 mutexes, so process() could block on an
/// unrelated thread holding one.) Only the writer thread (SetSlimmableSize()) ever frees a
/// model: process() hands the swapped-out model back through a retired slot instead of
/// freeing it on the audio thread. Between two SetSlimmableSize() calls the audio thread
/// can swap at most twice (the model staged by the previous call, plus the one staged by
/// the current call), so two retired slots always suffice and a staged model never waits
/// for another SetSlimmableSize() call to be installed.
///
/// Threading contract: at most one thread calls process() (the audio thread) and at most
/// one (other) thread calls SetSlimmableSize() at a time. Reset(), prewarm(),
/// SetPrewarmOnReset() and destruction must not run concurrently with process() or
/// SetSlimmableSize().
class SlimmableWavenet : public DSP, public SlimmableModel
{
public:
  /// \param original_params Full-size LayerArrayParams from parse_config_json
  /// \param per_array_allowed_channels Per-array sorted allowed channel counts (empty = non-slimmable)
  /// \param in_channels WaveNet input channels
  /// \param head_scale WaveNet head scale
  /// \param with_head WaveNet head flag
  /// \param condition_dsp_json JSON for rebuilding condition_dsp (nullptr if none)
  /// \param full_weights Full weight vector for the max-channel model
  /// \param expected_sample_rate Expected sample rate
  SlimmableWavenet(std::vector<wavenet::LayerArrayParams> original_params,
                   std::vector<std::vector<int>> per_array_allowed_channels, int in_channels, float head_scale,
                   bool with_head, nlohmann::json condition_dsp_json, std::vector<float> full_weights,
                   double expected_sample_rate);

  ~SlimmableWavenet() override;

  void process(NAM_SAMPLE** input, NAM_SAMPLE** output, const int num_frames) override;
  void prewarm() override;
  void prewarm(const NAM_SAMPLE* constantInput, NAM_SAMPLE* constantOutput = nullptr) override;
  void Reset(const double sampleRate, const int maxBufferSize) override;
  void SetPrewarmOnReset(const bool prewarmOnReset) override;
  void SetSlimmableSize(const double val) override;
  std::vector<double> GetSlimmableSizeBreakpoints() const override;

protected:
  int GetPrewarmSamples() override { return 0; }

private:
  std::vector<wavenet::LayerArrayParams> _original_params;
  std::vector<std::vector<int>> _per_array_allowed_channels;
  int _in_channels;
  float _head_scale;
  bool _with_head;
  nlohmann::json _condition_dsp_json;
  std::vector<float> _full_weights;
  struct StagedSlimModel
  { std::unique_ptr<DSP> model; };

  /// Audio thread only (plus non-concurrent Reset()/prewarm()/destruction).
  std::unique_ptr<StagedSlimModel> _active_model;
  /// Writer thread -> audio thread. The writer frees any unconsumed staged model.
  std::atomic<StagedSlimModel*> _pending_staged{nullptr};
  /// Audio thread -> writer thread. Only the writer frees these. The audio thread only
  /// ever stores to a slot it observed empty and never dereferences the pointer value.
  std::atomic<StagedSlimModel*> _retired[2]{nullptr, nullptr};
  /// Writer thread only. Replaces the writer's former reads of the audio-owned active
  /// model's channels, which raced with process().
  std::vector<int> _requested_channels;

  int _current_buffer_size = 0;
  double _current_sample_rate = 0.0;

  std::vector<int> _get_channels_for_slimmable_size(const double val) const;
  std::unique_ptr<DSP> _create_wavenet_for_channels(const std::vector<int>& target_channels);
  void _rebuild_model(const std::vector<int>& target_channels);
  void _stage_rebuild_model(const std::vector<int>& target_channels);
};

// Config / registration

struct SlimmableWavenetConfig : public ModelConfig
{
  nlohmann::json raw_config;
  double sample_rate;

  std::unique_ptr<DSP> create(std::vector<float> weights, double sampleRate) override;
};

std::unique_ptr<ModelConfig> create_config(const nlohmann::json& config, double sampleRate);

} // namespace slimmable_wavenet
} // namespace nam
