#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <sstream>

#include "container.h"
#include "get_dsp.h"
#include "model_config.h"

namespace nam
{
namespace container
{

// =============================================================================
// ContainerModel
// =============================================================================

ContainerModel::ContainerModel(std::vector<Submodel> submodels, const double expected_sample_rate)
: DSP(1, 1, expected_sample_rate)
, _submodels(std::move(submodels))
{
  if (_submodels.empty())
    throw std::runtime_error("ContainerModel: no submodels provided");

  // Validate ordering and that final max_value covers 1.0
  for (size_t i = 1; i < _submodels.size(); ++i)
  {
    if (_submodels[i].max_value <= _submodels[i - 1].max_value)
      throw std::runtime_error("ContainerModel: submodels must be sorted by ascending max_value");
  }
  if (_submodels.back().max_value < 1.0)
    throw std::runtime_error("ContainerModel: last submodel max_value must be >= 1.0");

  // Validate all submodels have the same expected sample rate
  for (const auto& sm : _submodels)
  {
    double sr = sm.model->GetExpectedSampleRate();
    if (sr != expected_sample_rate && sr != NAM_UNKNOWN_EXPECTED_SAMPLE_RATE
        && expected_sample_rate != NAM_UNKNOWN_EXPECTED_SAMPLE_RATE)
    {
      std::stringstream ss;
      ss << "ContainerModel: submodel sample rate mismatch (expected " << expected_sample_rate << ", got " << sr << ")";
      throw std::runtime_error(ss.str());
    }
  }

  // Default to full size (last submodel)
  _active_index = _submodels.size() - 1;
}

void ContainerModel::process(NAM_SAMPLE** input, NAM_SAMPLE** output, const int num_frames)
{
  const size_t active_index = _active_index.load(std::memory_order_acquire);
  _submodels[active_index].model->process(input, output, num_frames);
}

void ContainerModel::prewarm()
{
  const size_t active_index = _active_index.load(std::memory_order_acquire);
  _submodels[active_index].model->prewarm();
}

void ContainerModel::prewarm(const NAM_SAMPLE* constantInput, NAM_SAMPLE* constantOutput)
{
  const size_t active_index = _active_index.load(std::memory_order_acquire);
  _submodels[active_index].model->prewarm(constantInput, constantOutput);
}

void ContainerModel::SetPrewarmOnReset(const bool prewarmOnReset)
{
  DSP::SetPrewarmOnReset(prewarmOnReset);
  for (auto& submodel : _submodels)
    submodel.model->SetPrewarmOnReset(prewarmOnReset);
}

void ContainerModel::Reset(const double sampleRate, const int maxBufferSize)
{
  std::lock_guard<std::mutex> lock(_slim_set_mutex);

  // Update this container's reset state without dispatching through DSP::Reset(),
  // which would prewarm the active child before the child receives these settings.
  mExternalSampleRate = sampleRate;
  mHaveExternalSampleRate = true;
  SetMaxBufferSize(maxBufferSize);

  const size_t active_index = _active_index.load(std::memory_order_acquire);
  _submodels[active_index].model->Reset(sampleRate, maxBufferSize);
}

size_t ContainerModel::_get_index_for_slimmable_size(const double val) const
{
  size_t active_index = _submodels.size() - 1;
  for (size_t i = 0; i < _submodels.size(); ++i)
  {
    if (val < _submodels[i].max_value)
    {
      active_index = i;
      break;
    }
  }
  return active_index;
}

void ContainerModel::SetSlimmableSize(const double val)
{
  const size_t active_index = _get_index_for_slimmable_size(val);

  // Fast path: no change to active model.
  if (active_index == _active_index.load(std::memory_order_acquire))
  {
    return;
  }

  // Plugin host can deliver param changes from both UI/controller and processor paths.
  // Serialize reset so only one thread can perform model activation at a time.
  std::lock_guard<std::mutex> lock(_slim_set_mutex);
  if (active_index == _active_index.load(std::memory_order_acquire))
  {
    return;
  }
  // Setting _active_index puts the model in the RT path, so reset before doing that.
  const double sr = mHaveExternalSampleRate ? mExternalSampleRate : mExpectedSampleRate;
  _submodels[active_index].model->Reset(sr, GetMaxBufferSize());

  // Finally set when we're ready:
  _active_index.store(active_index, std::memory_order_release);
}

std::vector<double> ContainerModel::GetSlimmableSizeBreakpoints() const
{
  std::vector<double> breakpoints;
  breakpoints.reserve(_submodels.size() - 1);

  for (size_t i = 0; i + 1 < _submodels.size(); ++i)
    breakpoints.push_back(_submodels[i].max_value);

  return breakpoints;
}

int ContainerModel::GetPrewarmSamples()
{
  const size_t active_index = _active_index.load(std::memory_order_acquire);

  return _submodels[active_index].model->GetPrewarmSamples();
}

// =============================================================================
// Config / factory
// =============================================================================

static std::unique_ptr<DSP> create_container(const nlohmann::json& config, std::vector<float> weights,
                                             double sampleRate)
{
  (void)weights; // Container has no top-level weights

  // Preserve the missing-key error without inserting a null value into the caller's JSON.
  const nlohmann::json missing;
  const auto& submodels_json =
    config.is_null() || (config.is_object() && !config.contains("submodels")) ? missing : config["submodels"];
  if (!submodels_json.is_array() || submodels_json.empty())
    throw std::runtime_error("SlimmableContainer: 'submodels' must be a non-empty array");

  std::vector<Submodel> submodels;
  submodels.reserve(submodels_json.size());

  for (const auto& entry : submodels_json)
  {
    double max_val = entry.at("max_value").get<double>();
    const auto& model_json = entry.at("model");

    // Each submodel is a full NAM model spec (has architecture, config, weights, etc.)
    auto dsp = get_dsp(model_json);

    submodels.push_back({max_val, std::move(dsp)});
  }

  return std::make_unique<ContainerModel>(std::move(submodels), sampleRate);
}

std::unique_ptr<DSP> ContainerConfig::create(std::vector<float> weights, double sampleRate)
{
  return create_container(raw_config, std::move(weights), sampleRate);
}

std::unique_ptr<ModelConfig> create_config(const nlohmann::json& config, double sampleRate)
{
  auto c = std::make_unique<ContainerConfig>();
  c->raw_config = config;
  c->sample_rate = sampleRate;
  return c;
}

// Auto-register
static ConfigParserHelper _register_SlimmableContainer("SlimmableContainer", create_config, create_container);

} // namespace container
} // namespace nam
