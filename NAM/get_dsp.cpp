#include <algorithm>
#include <cctype>
#include <iostream>
#include <mutex>
#include <regex>
#include <sstream>
#include <stdexcept>

#include "dsp.h"
#include "registry.h"
#include "json.hpp"
#include "get_dsp.h"
#include "model_config.h"
#include "wav.h"

namespace nam
{
namespace
{

class CoreVersionSupportChecker : public IVersionSupportChecker
{
public:
  Supported support(const std::string& version) const override
  {
    static const std::regex semver_regex(R"(^\d+\.\d+\.\d+$)");
    if (!std::regex_match(version, semver_regex))
      return Supported::NO;

    const Version parsed = ParseVersion(version);
    const Version latest = ParseVersion(LATEST_FULLY_SUPPORTED_NAM_FILE_VERSION);
    const Version earliest = ParseVersion(EARLIEST_SUPPORTED_NAM_FILE_VERSION);

    if (parsed < earliest)
      return Supported::NO;
    if (parsed.major > latest.major || parsed.minor > latest.minor)
      return Supported::NO;
    if (latest < parsed)
      return Supported::PARTIAL;
    return Supported::YES;
  }
};

std::vector<std::shared_ptr<const IVersionSupportChecker>>& version_support_registry()
{
  static std::vector<std::shared_ptr<const IVersionSupportChecker>> registry{
    std::make_shared<CoreVersionSupportChecker>()};
  return registry;
}

std::mutex& version_support_registry_mutex()
{
  static std::mutex registry_mutex;
  return registry_mutex;
}

} // namespace

Version ParseVersion(const std::string& versionStr)
{
  // Split the version string into major, minor, and patch components
  std::stringstream ss(versionStr);
  std::string majorStr, minorStr, patchStr;
  std::getline(ss, majorStr, '.');
  std::getline(ss, minorStr, '.');
  std::getline(ss, patchStr);

  // Parse the components as integers and assign them to the version struct
  int major;
  int minor;
  int patch;
  try
  {
    major = std::stoi(majorStr);
    minor = std::stoi(minorStr);
    patch = std::stoi(patchStr);
  }
  catch (const std::invalid_argument&)
  {
    throw std::invalid_argument("Invalid version string: " + versionStr);
  }
  catch (const std::out_of_range&)
  {
    throw std::out_of_range("Version string out of range: " + versionStr);
  }

  // Validate the semver components
  if (major < 0 || minor < 0 || patch < 0)
  {
    throw std::invalid_argument("Negative version component: " + versionStr);
  }
  return Version(major, minor, patch);
}

void register_version_support_checker(std::shared_ptr<const IVersionSupportChecker> checker)
{
  if (!checker)
    throw std::invalid_argument("version support checker cannot be null");
  std::lock_guard<std::mutex> lock(version_support_registry_mutex());
  version_support_registry().push_back(std::move(checker));
}

Supported is_version_supported(const std::string version)
{
  std::lock_guard<std::mutex> lock(version_support_registry_mutex());
  Supported best_support = Supported::NO;
  for (const auto& checker : version_support_registry())
  {
    const auto candidate_support = checker->support(version);
    if (static_cast<int>(candidate_support) > static_cast<int>(best_support))
      best_support = candidate_support;
  }
  return best_support;
}

void verify_config_version(const std::string versionStr)
{
  const Supported support = is_version_supported(versionStr);
  if (support == Supported::NO)
  {
    std::stringstream ss;
    ss << "Model config is an unsupported version " << versionStr << ".";
    throw std::runtime_error(ss.str());
  }
  if (support == Supported::PARTIAL)
  {
    std::stringstream ss;
    std::cerr << "Model config is a partially-supported version " << versionStr << ". Continuing with partial support."
              << std::endl;
  }
}

std::vector<float> GetWeights(nlohmann::json const& j)
{
  const auto it = j.find("weights");
  if (it == j.end())
    throw std::runtime_error("Corrupted model file is missing weights.");

  // Iterate the underlying array directly, keeping JSON's numeric conversions and type errors.
  const auto* values = it->get_ptr<const nlohmann::json::array_t*>();
  if (!values)
    return it->get<std::vector<float>>();
  std::vector<float> weights;
  weights.reserve(values->size());
  for (const auto& value : *values)
    weights.push_back(value.get<float>());
  return weights;
}

namespace
{

// Borrow the JSON for the duration of construction. Only the weights are consumed.
struct DspDataView
{
  const std::string& version;
  const std::string& architecture;
  const nlohmann::json& config;
  const nlohmann::json& metadata;
  std::vector<float>& weights;
  double expected_sample_rate;
};

std::unique_ptr<DSP> build_dsp(const DspDataView& conf, DspLoadOptions options);

std::unique_ptr<DSP> load_json(const nlohmann::json& model, dspData* snapshot, DspLoadOptions options)
{
  const auto version = model["version"].get<std::string>();
  verify_config_version(version);
  const auto& config = model["config"];
  auto weights = GetWeights(model);
  const auto architecture = model["architecture"].get<std::string>();
  const auto it = model.find("metadata");
  const nlohmann::json empty;
  const auto& metadata = it == model.end() ? empty : *it;
  const auto sample_rate = get_sample_rate_from_nam_file(model);

  if (snapshot)
  {
    *snapshot = {version, architecture, config, metadata, weights, sample_rate};
    return build_dsp({version, architecture, snapshot->config, snapshot->metadata, weights, sample_rate}, options);
  }
  return build_dsp({version, architecture, config, metadata, weights, sample_rate}, options);
}

std::unique_ptr<DSP> load_file(const std::filesystem::path& config_filename, dspData* snapshot, DspLoadOptions options)
{
  auto extension = config_filename.extension().string();
  std::transform(extension.begin(), extension.end(), extension.begin(),
                 [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
  if (extension == ".wav")
  {
    dspData config;
    int out_channels;
    config.weights = detail::load_wav_ir(config_filename, config.expected_sample_rate, out_channels);
    config.version = LATEST_FULLY_SUPPORTED_NAM_FILE_VERSION;
    config.architecture = "Linear";
    config.config = {{"receptive_field", config.weights.size() / out_channels},
                     {"bias", false},
                     {"in_channels", 1},
                     {"out_channels", out_channels}};
    config.metadata = nullptr;
    if (snapshot)
      *snapshot = config;
    return get_dsp(config, options);
  }
  return load_json(validate_nam_file(config_filename), snapshot, options);
}

} // namespace

std::unique_ptr<DSP> get_dsp(const std::filesystem::path config_filename, DspLoadOptions options)
{
  return load_file(config_filename, nullptr, options);
}

std::unique_ptr<DSP> get_dsp(const nlohmann::json& config, DspLoadOptions options)
{
  return load_json(config, nullptr, options);
}

std::unique_ptr<DSP> get_dsp(const std::filesystem::path config_filename, dspData& returnedConfig,
                             DspLoadOptions options)
{
  return load_file(config_filename, &returnedConfig, options);
}

std::unique_ptr<DSP> get_dsp(const nlohmann::json& config, dspData& returnedConfig, DspLoadOptions options)
{
  return load_json(config, &returnedConfig, options);
}

// =============================================================================
// Unified construction path
// =============================================================================

std::unique_ptr<ModelConfig> parse_model_config_json(const std::string& architecture, const nlohmann::json& config,
                                                     double sample_rate)
{
  return ConfigParserRegistry::instance().parse(architecture, config, sample_rate);
}

namespace
{

std::unique_ptr<DSP> apply_metadata(std::unique_ptr<DSP> dsp, const ModelMetadata& metadata)
{
  if (metadata.loudness.has_value())
    dsp->SetLoudness(metadata.loudness.value());
  if (metadata.input_level.has_value())
    dsp->SetInputLevel(metadata.input_level.value());
  if (metadata.output_level.has_value())
    dsp->SetOutputLevel(metadata.output_level.value());
  return dsp;
}

} // anonymous namespace

std::unique_ptr<DSP> create_dsp(std::unique_ptr<ModelConfig> config, std::vector<float> weights,
                                const ModelMetadata& metadata)
{
  return apply_metadata(config->create(std::move(weights), metadata.sample_rate), metadata);
}

std::unique_ptr<DSP> ConfigParserRegistry::create(const std::string& name, const nlohmann::json& config,
                                                  std::vector<float>& weights, const ModelMetadata& metadata) const
{
  const auto& entry = lookup(name);
  if (entry.create)
    return apply_metadata(entry.create(config, std::move(weights), metadata.sample_rate), metadata);

  auto parsed = entry.parse(config, metadata.sample_rate);
  return create_dsp(std::move(parsed), std::move(weights), metadata);
}

// =============================================================================
// get_dsp(dspData&) — now uses unified path
// =============================================================================

namespace
{

std::unique_ptr<DSP> get_dsp_with_current_prewarm_default(const DspDataView& conf)
{
  verify_config_version(conf.version);

  // Extract metadata from JSON
  ModelMetadata metadata;
  metadata.version = conf.version;
  metadata.sample_rate = conf.expected_sample_rate;

  if (!conf.metadata.is_null())
  {
    auto extract = [&conf](const char* key) -> std::optional<double> {
      const auto it = conf.metadata.find(key);
      if (it != conf.metadata.end() && !it->is_null())
        return it->get<double>();
      return std::nullopt;
    };
    metadata.loudness = extract("loudness");
    metadata.input_level = extract("input_level_dbu");
    metadata.output_level = extract("output_level_dbu");
  }

  return ConfigParserRegistry::instance().create(conf.architecture, conf.config, conf.weights, metadata);
}

std::unique_ptr<DSP> build_dsp(const DspDataView& conf, DspLoadOptions options)
{
  if (!options.prewarm.has_value())
    return get_dsp_with_current_prewarm_default(conf);

  ScopedPrewarmOnResetDefault scoped_prewarm_default(*options.prewarm);
  auto dsp = get_dsp_with_current_prewarm_default(conf);
  if (dsp != nullptr)
    dsp->SetPrewarmOnReset(scoped_prewarm_default.PreviousPrewarmOnReset());
  return dsp;
}

} // anonymous namespace

std::unique_ptr<DSP> get_dsp(dspData& conf, DspLoadOptions options)
{
  const DspDataView view{
    conf.version, conf.architecture, conf.config, conf.metadata, conf.weights, conf.expected_sample_rate};
  return build_dsp(view, options);
}

double get_sample_rate_from_nam_file(const nlohmann::json& j)
{
  if (j.find("sample_rate") != j.end())
    return j["sample_rate"];
  else
    return -1.0;
}

}; // namespace nam
