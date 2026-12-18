#pragma once

#include <atomic>
#include <filesystem>
#include <iterator>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <Eigen/Dense>

#include "activations.h"
#include "compiler.h"
#include "json.hpp"
#include "model_config.h"

#ifdef NAM_SAMPLE_FLOAT
  #define NAM_SAMPLE float
#else
  #define NAM_SAMPLE double
#endif
/// \brief Default max buffer size used by prewarm() when none has been set.
/// Override at compile time with -DNAM_DEFAULT_MAX_BUFFER_SIZE=N.
#ifndef NAM_DEFAULT_MAX_BUFFER_SIZE
  #define NAM_DEFAULT_MAX_BUFFER_SIZE 4096
#endif

/// \brief Use a sample rate of -1 if the model's training sample rate is unknown
#define NAM_UNKNOWN_EXPECTED_SAMPLE_RATE -1.0

namespace nam
{
namespace wavenet
{
/// Forward declaration to allow WaveNet to access protected members of DSP
class WaveNet;
} // namespace wavenet

/// \brief Temporarily change the thread-local prewarm-on-reset default for newly constructed DSP objects
///
/// Existing DSP objects are not affected. DSP instances constructed while this object is alive on the current thread
/// copy the scoped default into their instance-level prewarm-on-reset setting.
class ScopedPrewarmOnResetDefault
{
public:
  explicit ScopedPrewarmOnResetDefault(const bool prewarmOnReset);
  ~ScopedPrewarmOnResetDefault();

  ScopedPrewarmOnResetDefault(const ScopedPrewarmOnResetDefault&) = delete;
  ScopedPrewarmOnResetDefault& operator=(const ScopedPrewarmOnResetDefault&) = delete;

  bool PreviousPrewarmOnReset() const { return mPreviousPrewarmOnReset; }

private:
  bool mPreviousPrewarmOnReset;
};

/// \brief Base class for all DSP models
///
/// DSP provides the common interface for all neural network-based audio processing models.
/// It handles:
/// - Input/output channel management
/// - Sample rate tracking
/// - Level management (input/output levels and loudness)
/// - Prewarm functionality for settling initial conditions
/// - Buffer size management
///
/// Subclasses should override process() to implement the actual processing algorithm.
class DSP
{
public:
  /// \brief Constructor
  ///
  /// \param in_channels Number of input channels
  /// \param out_channels Number of output channels
  /// \param expected_sample_rate Training sample rate in Hz (-1.0 if unknown)
  DSP(const int in_channels, const int out_channels, const double expected_sample_rate);

  /// \brief Virtual destructor
  virtual ~DSP() = default;

  /// \brief Prewarm the model with silence to settle initial conditions
  ///
  /// This can be somewhat expensive, so should not be called during real-time audio processing.
  /// Important: don't expect the model to be outputting zeroes after this. Neural networks
  /// don't know that there's anything special about "zero", and forcing this gets rid of
  /// some possibilities (e.g. models that "are noisy").
  virtual void prewarm();

  /// \brief Prewarm with a constant sample value per input channel outside real-time processing
  /// \param constantInput NumInputChannels() samples, or nullptr for silence
  /// \param constantOutput Optional NumOutputChannels() sample buffer for the final prewarm output
  virtual void prewarm(const NAM_SAMPLE* constantInput, NAM_SAMPLE* constantOutput = nullptr);

  /// \brief Whether a constant input produces a constant output after prewarming
  virtual bool ConstantInputGivesConstantOutput() const { return false; }

  /// \brief Process audio frames
  ///
  /// \param input Input audio buffers. Double pointer where the first pointer indexes channels
  ///              and the second indexes frames: input[channel][frame]
  /// \param output Output audio buffers. Same structure as input.
  /// \param num_frames Number of frames to process. Must not exceed the
  ///                   maxBufferSize passed to Reset().
  virtual void process(NAM_SAMPLE** input, NAM_SAMPLE** output, const int num_frames);
  /// \brief Get the sample rate at which the model was trained
  ///
  /// This remains unchanged by Reset(). Models that support arbitrary sample rates
  /// can also run at other rates; see SupportsArbitrarySampleRate().
  /// \return Training sample rate in Hz (-1.0 if unknown)
  double GetExpectedSampleRate() const { return mExpectedSampleRate; };

  /// \brief Whether this model can adapt to arbitrary processing sample rates
  ///
  /// Call Reset() with the desired processing rate before processing audio.
  /// A known training sample rate is needed to perform rate conversion.
  virtual bool SupportsArbitrarySampleRate() { return false; }

  /// \brief Get the number of input channels
  /// \return Number of input channels
  int NumInputChannels() const { return mInChannels; };

  /// \brief Get the number of output channels
  /// \return Number of output channels
  int NumOutputChannels() const { return mOutChannels; };

  /// \brief Get the input level
  ///
  /// Input level is in dBu RMS, corresponding to 0 dBFS peak for a 1 kHz sine wave.
  /// You should call HasInputLevel() first to be safe.
  /// Note: input level is assumed global over all inputs.
  /// \return Input level in dBu
  double GetInputLevel();

  /// \brief Get how loud this model's output is, in dB, if a "typical" input is processed.
  /// This can be used to normalize the output level of the object.
  ///
  /// Throws a std::runtime_error if the model doesn't know how loud it is.
  /// Note: loudness is assumed global over all outputs.
  /// \return Loudness in dB
  /// \throws std::runtime_error If the model doesn't know its loudness
  double GetLoudness() const;

  /// \brief Get the output level
  ///
  /// Output level is in dBu RMS, corresponding to 0 dBFS peak for a 1 kHz sine wave.
  /// You should call HasOutputLevel() first to be safe.
  /// Note: output level is assumed global over all outputs.
  /// \return Output level in dBu
  double GetOutputLevel();

  /// \brief Check if this model knows its input level
  ///
  /// Note: input level is assumed global over all inputs.
  /// \return true if input level is known, false otherwise
  bool HasInputLevel();

  /// \brief Check if the model knows how loud it is
  /// \return true if loudness is known, false otherwise
  bool HasLoudness() const { return mHasLoudness; };

  /// \brief Check if this model knows its output level
  ///
  /// Note: output level is assumed global over all outputs.
  /// \return true if output level is known, false otherwise
  bool HasOutputLevel();

  /// \brief Get how many samples should be processed for the model to be considered "warmed up"
  ///
  /// Override this in subclasses to specify prewarm requirements.
  /// \return Number of samples needed for prewarm
  virtual int GetPrewarmSamples() { return 0; };

  /// \brief General function for resetting the DSP unit
  ///
  /// By default, this calls prewarm() after updating the sample rate and buffer size. Use SetPrewarmOnReset() to
  /// disable or re-enable that behavior for a DSP instance.
  /// Models supporting arbitrary sample rates adapt here. Reset() may allocate
  /// and must be called outside real-time audio processing.
  /// \param sampleRate Current sample rate
  /// \param maxBufferSize Maximum buffer size to process
  virtual void Reset(const double sampleRate, const int maxBufferSize);

  /// \brief Reset the DSP unit, then prewarm
  ///
  /// Deprecated: ResetAndPrewarm() will be removed in v0.6.0. Reset() prewarms by default; use
  /// SetPrewarmOnReset() to control whether Reset() calls prewarm().
  /// \param sampleRate Current sample rate
  /// \param maxBufferSize Maximum buffer size to process
  void ResetAndPrewarm(const double sampleRate, const int maxBufferSize);

  /// \brief Control whether Reset() calls prewarm()
  /// \param prewarmOnReset true for Reset() to call prewarm(), false to skip prewarm()
  virtual void SetPrewarmOnReset(const bool prewarmOnReset);

  /// \brief Check whether Reset() calls prewarm()
  /// \return true if Reset() calls prewarm()
  bool GetPrewarmOnReset() const;

  /// \brief Set the input level
  /// \param inputLevel Input level in dBu
  void SetInputLevel(const double inputLevel);

  /// \brief Set the loudness
  ///
  /// This is usually defined to be the loudness to a standardized input. The trainer has its own,
  /// but you can always use this to define it a different way if you like yours better.
  /// Note: loudness is assumed global over all outputs.
  /// \param loudness Loudness in dB
  void SetLoudness(const double loudness);

  /// \brief Set the output level
  /// \param outputLevel Output level in dBu
  void SetOutputLevel(const double outputLevel);

  /// \brief Get the maximum buffer size
  /// \return Maximum buffer size
  int GetMaxBufferSize() const { return mMaxBufferSize; };

protected:
  friend class wavenet::WaveNet; // Allow WaveNet to access protected members. Used in condition DSP.

  bool mHasLoudness = false;
  // How loud is the model? In dB
  double mLoudness = 0.0;
  // The sample rate at which the model was trained.
  double mExpectedSampleRate;
  // Have we been told what the external sample rate is? If so, what is it?
  bool mHaveExternalSampleRate = false;
  double mExternalSampleRate = -1.0;
  // The largest buffer I expect to be told to process:
  int mMaxBufferSize = 0;
  std::atomic<bool> mPrewarmOnReset;

  /// \brief Set the maximum buffer size
  /// \param maxBufferSize Maximum number of frames to process in a single call
  virtual void SetMaxBufferSize(const int maxBufferSize);

private:
  const int mInChannels;
  const int mOutChannels;
  struct Level
  {
    bool haveLevel = false;
    float level = 0.0;
  };
  // Note: input/output levels are assumed global over all inputs/outputs
  Level mInputLevel;
  Level mOutputLevel;
};

/// \brief Base class for DSP models that require input buffering
/// This class is deprecated and will be removed in a future version.
///
/// Class where an input buffer is kept so that long-time effects can be captured.
/// (e.g. conv nets or impulse responses, where we need history that's longer than
/// the sample buffer that's coming in.)
class Buffer : public DSP
{
public:
  /// \brief Constructor
  /// \param in_channels Number of input channels
  /// \param out_channels Number of output channels
  /// \param receptive_field Size of the receptive field (buffer size needed)
  /// \param expected_sample_rate Training sample rate in Hz (-1.0 if unknown)
  Buffer(const int in_channels, const int out_channels, const int receptive_field,
         const double expected_sample_rate = -1.0);

protected:
  int _receptive_field;
  // First location where we add new samples from the input (same for all channels)
  long _input_buffer_offset;
  // Per-channel input buffers
  std::vector<std::vector<float>> _input_buffers;
  std::vector<std::vector<float>> _output_buffers;

  void _advance_input_buffer_(const int num_frames);
  void _set_receptive_field(const int new_receptive_field, const int input_buffer_size);
  void _set_receptive_field(const int new_receptive_field);
  void _reset_input_buffer();
  // Use this->_input_post_gain
  virtual void _update_buffers_(NAM_SAMPLE** input, int num_frames);
  virtual void _rewind_buffers_();
};

// NN modules =================================================================

/// \brief 1x1 convolution (really just a fully-connected linear layer operating per-sample)
///
/// Performs a pointwise convolution, which is equivalent to a fully connected layer
/// applied independently to each time step. Supports grouped convolution for efficiency.
class Conv1x1
{
public:
  /// \brief Constructor
  /// \param in_channels Number of input channels
  /// \param out_channels Number of output channels
  /// \param _bias Whether to use bias
  /// \param groups Number of groups for grouped convolution (default: 1)
  Conv1x1(const int in_channels, const int out_channels, const bool _bias, const int groups = 1);

  /// \brief Get the entire internal output buffer
  ///
  /// This is intended for internal wiring between layers/arrays; callers should treat
  /// the buffer as pre-allocated storage and only consider the first num_frames columns
  /// valid for a given processing call. Slice with .leftCols(num_frames) as needed.
  /// \return Reference to the output buffer
  Eigen::MatrixXf& GetOutput() { return _output; }

  /// \brief Get the entire internal output buffer (const version)
  /// \return Const reference to the output buffer
  const Eigen::MatrixXf& GetOutput() const { return _output; }

  /// \brief Resize the output buffer to handle maxBufferSize frames
  /// \param maxBufferSize Maximum number of frames to process in a single call
  void SetMaxBufferSize(const int maxBufferSize);

  /// \brief Set the parameters (weights) of this module
  /// \param weights Iterator to the weights vector. Will be advanced as weights are consumed.
  void set_weights_(std::vector<float>::iterator& weights);

  /// \brief Process input and return output matrix
  ///
  /// \param input Input matrix (channels x num_frames) or (channels,)
  /// \return Output matrix (channels x num_frames) or (channels,), respectively
  Eigen::MatrixXf process(const Eigen::MatrixXf& input) const { return process(input, (int)input.cols()); };

  /// \brief Process input and return output matrix
  /// \param input Input matrix (channels x num_frames)
  /// \param num_frames Number of frames to process
  /// \return Output matrix (channels x num_frames)
  Eigen::MatrixXf process(const Eigen::MatrixXf& input, const int num_frames) const;

  /// \brief Process input and store output to pre-allocated buffer
  ///
  /// Uses Eigen::Ref to accept matrices and block expressions without creating
  /// temporaries (real-time safe). Access output via GetOutput().
  /// \param input Input matrix (channels x num_frames)
  /// \param num_frames Number of frames to process
  void process_(const Eigen::Ref<const Eigen::MatrixXf>& input, const int num_frames);

  long get_out_channels() const;
  long get_in_channels() const;

protected:
  // Non-depthwise: full weight matrix (out_channels x in_channels)
  Eigen::MatrixXf _weight;
  // For depthwise convolution (groups == in_channels == out_channels):
  // stores one weight per channel
  Eigen::VectorXf _depthwise_weight;
  bool _is_depthwise = false;
  int _channels = 0; // Used for depthwise case (in_channels == out_channels)
  Eigen::VectorXf _bias;
  int _num_groups;

private:
  Eigen::MatrixXf _output;
  bool _do_bias;
};

// Utilities ==================================================================
// Implemented in get_dsp.cpp

/// \brief Data structure for a DSP object
///
/// Contains all information needed to instantiate and configure a DSP model.
struct dspData
{
  std::string version; ///< Data version. Follows conventions established in trainer code.
  std::string architecture; ///< High-level architecture, e.g. "ConvNet", "LSTM", "Linear", "WaveNet", "Sequential"
  nlohmann::json config; ///< Model configuration JSON
  nlohmann::json metadata; ///< Model metadata JSON
  std::vector<float> weights; ///< Model weights
  double expected_sample_rate; ///< Training sample rate in Hz (-1.0 if unknown). Models advertising
                               ///< SupportsArbitrarySampleRate() may also run at other rates.
};

/// \brief Verify that the config version is supported by this plugin version
/// \param version Config version string to verify
void verify_config_version(const std::string version);

/// \brief Legacy loader for directory-style DSPs
///
/// Loads models from a directory structure (older format).
/// \param dirname Path to the directory containing the model
/// \return Unique pointer to a DSP object
std::unique_ptr<DSP> get_dsp_legacy(const std::filesystem::path dirname);
}; // namespace nam

#include "linear.h"
