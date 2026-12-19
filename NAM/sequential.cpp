#include "sequential.h"

#include <algorithm>
#include <limits>
#include <sstream>
#include <stdexcept>

#include "get_dsp.h"

namespace
{

void validate_models_present(const std::vector<std::unique_ptr<nam::DSP>>& models)
{
  if (models.empty())
    throw std::runtime_error("Sequential: 'models' must be a non-empty array");
  for (const auto& model : models)
  {
    if (model == nullptr)
      throw std::runtime_error("SequentialModel: null model provided");
  }
}

int get_input_channels(const std::vector<std::unique_ptr<nam::DSP>>& models)
{
  validate_models_present(models);
  return models.front()->NumInputChannels();
}

int get_output_channels(const std::vector<std::unique_ptr<nam::DSP>>& models)
{
  validate_models_present(models);
  return models.back()->NumOutputChannels();
}

double resolve_expected_sample_rate(const std::vector<std::unique_ptr<nam::DSP>>& models,
                                    const double expected_sample_rate)
{
  validate_models_present(models);
  double resolved = expected_sample_rate;

  for (const auto& model : models)
  {
    const double child_sample_rate = model->GetExpectedSampleRate();
    if (child_sample_rate == NAM_UNKNOWN_EXPECTED_SAMPLE_RATE)
      continue;
    if (resolved == NAM_UNKNOWN_EXPECTED_SAMPLE_RATE)
    {
      resolved = child_sample_rate;
      continue;
    }
    if (child_sample_rate != resolved)
    {
      std::stringstream message;
      message << "SequentialModel: submodel sample rate mismatch (expected " << resolved << ", got "
              << child_sample_rate << ")";
      throw std::runtime_error(message.str());
    }
  }

  return resolved;
}

void validate_channel_links(const std::vector<std::unique_ptr<nam::DSP>>& models)
{
  validate_models_present(models);
  for (size_t i = 1; i < models.size(); ++i)
  {
    const int previous_output_channels = models[i - 1]->NumOutputChannels();
    const int next_input_channels = models[i]->NumInputChannels();
    if (previous_output_channels != next_input_channels)
    {
      std::stringstream message;
      message << "SequentialModel: channel mismatch between submodels " << i - 1 << " and " << i << " ("
              << previous_output_channels << " output channels versus " << next_input_channels << " input channels)";
      throw std::runtime_error(message.str());
    }
  }
}

std::vector<std::unique_ptr<nam::DSP>> build_models(const nlohmann::json& config)
{
  if (!config.contains("models"))
    throw std::runtime_error("Sequential: config must contain a 'models' array");

  const auto& models_json = config.at("models");
  if (!models_json.is_array() || models_json.empty())
    throw std::runtime_error("Sequential: 'models' must be a non-empty array");

  std::vector<std::unique_ptr<nam::DSP>> models;
  models.reserve(models_json.size());

  for (const auto& model_json : models_json)
  {
    static const std::vector<std::string> required_keys{"version", "architecture", "config", "weights"};
    if (!model_json.is_object()
        || std::any_of(required_keys.begin(), required_keys.end(),
                       [&model_json](const std::string& key) { return !model_json.contains(key); }))
    {
      throw std::runtime_error(
        "Sequential: each child must be a complete NAM model with version, architecture, config, and weights");
    }
    models.push_back(nam::get_dsp(model_json));
  }

  return models;
}

void restore_child_prewarm_states(const std::vector<std::unique_ptr<nam::DSP>>& models,
                                  const std::vector<bool>& prewarm_states)
{
  for (size_t i = 0; i < models.size(); ++i)
    models[i]->SetPrewarmOnReset(prewarm_states[i]);
}

} // namespace

namespace nam
{
namespace sequential
{

SequentialModel::SequentialModel(std::vector<std::unique_ptr<DSP>> models, const double expected_sample_rate)
: DSP(
    get_input_channels(models), get_output_channels(models), resolve_expected_sample_rate(models, expected_sample_rate))
, _models(std::move(models))
{
  validate_channel_links(_models);
}

void SequentialModel::process(NAM_SAMPLE** input, NAM_SAMPLE** output, const int num_frames)
{
  if (num_frames < 0)
    throw std::runtime_error("SequentialModel: num_frames cannot be negative");
  if (num_frames > GetMaxBufferSize())
    throw std::runtime_error("SequentialModel: num_frames exceeds the maximum buffer size provided to Reset");

  NAM_SAMPLE** stage_input = input;
  for (size_t i = 0; i < _models.size(); ++i)
  {
    NAM_SAMPLE** stage_output = i + 1 == _models.size() ? output : _stage_buffer_ptrs[i].data();
    _models[i]->process(stage_input, stage_output, num_frames);
    stage_input = stage_output;
  }
}

bool SequentialModel::ConstantInputGivesConstantOutput() const
{
  return std::all_of(_models.begin(), _models.end(),
                     [](const auto& model) { return model->ConstantInputGivesConstantOutput(); });
}

void SequentialModel::prewarm(const NAM_SAMPLE* constantInput, NAM_SAMPLE* constantOutput)
{
  if (!ConstantInputGivesConstantOutput())
  {
    DSP::prewarm(constantInput, constantOutput);
    return;
  }

  if (GetMaxBufferSize() == 0)
    SetMaxBufferSize(NAM_DEFAULT_MAX_BUFFER_SIZE);

  // Once each stage has settled, its output is the constant input to the next stage.
  std::vector<NAM_SAMPLE> previous_output;
  std::vector<NAM_SAMPLE> stage_output;
  const NAM_SAMPLE* stage_input = constantInput;
  for (size_t i = 0; i + 1 < _models.size(); ++i)
  {
    stage_output.resize(_models[i]->NumOutputChannels());
    _models[i]->prewarm(stage_input, stage_output.data());
    previous_output.swap(stage_output);
    stage_input = previous_output.data();
  }
  _models.back()->prewarm(stage_input, constantOutput);
}

void SequentialModel::Reset(const double sampleRate, const int maxBufferSize)
{
  mExternalSampleRate = sampleRate;
  mHaveExternalSampleRate = true;
  SetMaxBufferSize(maxBufferSize);

  std::vector<bool> child_prewarm_states;
  child_prewarm_states.reserve(_models.size());
  for (auto& model : _models)
  {
    child_prewarm_states.push_back(model->GetPrewarmOnReset());
    model->SetPrewarmOnReset(false);
  }

  try
  {
    for (auto& model : _models)
      model->Reset(sampleRate, maxBufferSize);
  }
  catch (...)
  {
    restore_child_prewarm_states(_models, child_prewarm_states);
    throw;
  }
  restore_child_prewarm_states(_models, child_prewarm_states);

  if (GetPrewarmOnReset())
    prewarm();
}

void SequentialModel::SetPrewarmOnReset(const bool prewarmOnReset)
{
  DSP::SetPrewarmOnReset(prewarmOnReset);
  for (auto& model : _models)
    model->SetPrewarmOnReset(prewarmOnReset);
}

int SequentialModel::GetPrewarmSamples()
{
  int samples = 0;
  for (auto& model : _models)
  {
    const int child_samples = model->GetPrewarmSamples();
    if (child_samples > std::numeric_limits<int>::max() - samples)
      return std::numeric_limits<int>::max();
    samples += child_samples;
  }
  return samples;
}

void SequentialModel::SetMaxBufferSize(const int maxBufferSize)
{
  DSP::SetMaxBufferSize(maxBufferSize);

  const size_t intermediate_stages = _models.empty() ? 0 : _models.size() - 1;
  _stage_buffers.resize(intermediate_stages);
  _stage_buffer_ptrs.resize(intermediate_stages);

  const int buffer_size = std::max(maxBufferSize, 0);
  for (size_t stage = 0; stage < intermediate_stages; ++stage)
  {
    const int channels = _models[stage]->NumOutputChannels();
    _stage_buffers[stage].resize(channels);
    _stage_buffer_ptrs[stage].resize(channels);
    for (int channel = 0; channel < channels; ++channel)
    {
      _stage_buffers[stage][channel].resize(buffer_size);
      _stage_buffer_ptrs[stage][channel] = _stage_buffers[stage][channel].data();
    }
  }
}

static std::unique_ptr<DSP> create_sequential(const nlohmann::json& config, std::vector<float> weights,
                                              double sampleRate)
{
  if (!weights.empty())
    throw std::runtime_error("Sequential: top-level weights must be empty; weights belong to the child models");

  auto models = build_models(config);
  return std::make_unique<SequentialModel>(std::move(models), sampleRate);
}

std::unique_ptr<DSP> SequentialConfig::create(std::vector<float> weights, const double sampleRate)
{
  return create_sequential(raw_config, std::move(weights), sampleRate);
}

std::unique_ptr<ModelConfig> create_config(const nlohmann::json& config, const double sampleRate)
{
  (void)sampleRate;
  auto parsed = std::make_unique<SequentialConfig>();
  parsed->raw_config = config;
  return parsed;
}

static ConfigParserHelper _register_Sequential("Sequential", create_config, create_sequential);

} // namespace sequential
} // namespace nam
