// Tests for activation functions
//
// Things you want to test for:
// 1. That the core elementwise function is snapshot-correct.
// 2. The class that wraps the core function for an array of data
// 3. .cpp: that you have the singleton defined, and that it's in the unordered map to get by string

#include <cassert>
#include <string>
#include <vector>
#include <cmath>

#include "NAM/activations.h"
#include "allocation_tracking.h"

namespace test_activations
{
// TODO get nonzero cases
class TestFastTanh
{
public:
  static void test_core_function()
  {
    auto TestCase = [](float input, float expectedOutput) {
      float actualOutput = nam::activations::fast_tanh(input);
      assert(actualOutput == expectedOutput);
    };
    // A few snapshot tests
    TestCase(0.0f, 0.0f);
    // TestCase(1.0f, 1.0f);
    // TestCase(-1.0f, -0.01f);
  };

  static void test_get_by_init()
  {
    auto a = nam::activations::ActivationLeakyReLU();
    _test_class(&a);
  }

  // Get the singleton and test it
  static void test_get_by_str()
  {
    const std::string name = "Fasttanh";
    auto a = nam::activations::Activation::get_activation(name);
    _test_class(a.get());
  }

private:
  // Put the class through its paces
  static void _test_class(nam::activations::Activation* a)
  {
    std::vector<float> inputs, expectedOutputs;

    inputs.push_back(0.0f);
    expectedOutputs.push_back(0.0f);

    // inputs.push_back(1.0f);
    // expectedOutputs.push_back(1.0f);

    // inputs.push_back(-1.0f);
    // expectedOutputs.push_back(-0.01f);

    a->apply(inputs.data(), (long)inputs.size());
    for (auto itActual = inputs.begin(), itExpected = expectedOutputs.begin(); itActual != inputs.end();
         ++itActual, ++itExpected)
    {
      assert(*itActual == *itExpected);
    }
  };
};

class TestLeakyReLU
{
public:
  static void test_core_function()
  {
    auto TestCase = [](float input, float expectedOutput) {
      float actualOutput = nam::activations::leaky_relu(input, 0.01);
      assert(actualOutput == expectedOutput);
    };
    // A few snapshot tests
    TestCase(0.0f, 0.0f);
    TestCase(1.0f, 1.0f);
    TestCase(-1.0f, -0.01f);
  };

  static void test_get_by_init()
  {
    auto a = nam::activations::ActivationLeakyReLU(0.01);
    _test_class(&a);
  }

  // Get the singleton and test it
  static void test_get_by_str()
  {
    const std::string name = "LeakyReLU";
    auto a = nam::activations::Activation::get_activation(name);
    _test_class(a.get());
  }

private:
  // Put the class through its paces
  static void _test_class(nam::activations::Activation* a)
  {
    std::vector<float> inputs, expectedOutputs;

    inputs.push_back(0.0f);
    expectedOutputs.push_back(0.0f);

    inputs.push_back(1.0f);
    expectedOutputs.push_back(1.0f);

    inputs.push_back(-1.0f);
    expectedOutputs.push_back(-0.01f);

    a->apply(inputs.data(), (long)inputs.size());
    for (auto itActual = inputs.begin(), itExpected = expectedOutputs.begin(); itActual != inputs.end();
         ++itActual, ++itExpected)
    {
      assert(*itActual == *itExpected);
    }
  };
};
class TestSoftsign
{
public:
  static void test_core_function()
  {
    auto TestCase = [](float input, float expectedOutput) {
      float actualOutput = nam::activations::softsign(input);
      assert(fabs(actualOutput - expectedOutput) < 1e-6);
    };
    // Test cases for softsign: x / (1 + |x|)
    TestCase(0.0f, 0.0f); // 0 / (1 + 0) = 0
    TestCase(1.0f, 0.5f); // 1 / (1 + 1) = 0.5
    TestCase(-1.0f, -0.5f); // -1 / (1 + 1) = -0.5
    TestCase(2.0f, 2.0f / 3.0f); // 2 / (1 + 2) = 2/3
    TestCase(-2.0f, -2.0f / 3.0f); // -2 / (1 + 2) = -2/3
  };

  static void test_get_by_init()
  {
    auto a = nam::activations::ActivationSoftsign();
    _test_class(&a);
  }

  // Get the singleton and test it
  static void test_get_by_str()
  {
    const std::string name = "Softsign";
    auto a = nam::activations::Activation::get_activation(name);
    _test_class(a.get());
  }

private:
  // Put the class through its paces
  static void _test_class(nam::activations::Activation* a)
  {
    std::vector<float> inputs, expectedOutputs;

    inputs.push_back(0.0f);
    expectedOutputs.push_back(0.0f);

    inputs.push_back(1.0f);
    expectedOutputs.push_back(0.5f); // 1 / (1 + 1) = 0.5

    inputs.push_back(-1.0f);
    expectedOutputs.push_back(-0.5f); // -1 / (1 + 1) = -0.5

    a->apply(inputs.data(), (long)inputs.size());
    for (auto itActual = inputs.begin(), itExpected = expectedOutputs.begin(); itActual != inputs.end();
         ++itActual, ++itExpected)
    {
      assert(fabs(*itActual - *itExpected) < 1e-6);
    }
  };
};

class TestPReLU
{
public:
  static void test_core_function()
  {
    // Test the basic leaky_relu function that PReLU uses
    auto TestCase = [](float input, float slope, float expectedOutput) {
      float actualOutput = nam::activations::leaky_relu(input, slope);
      assert(actualOutput == expectedOutput);
    };

    // A few snapshot tests
    TestCase(0.0f, 0.01f, 0.0f);
    TestCase(1.0f, 0.01f, 1.0f);
    TestCase(-1.0f, 0.01f, -0.01f);
    TestCase(-1.0f, 0.05f, -0.05f); // Different slope
  }

  static void test_per_channel_behavior()
  {
    // Test that different slopes are applied to different channels
    Eigen::MatrixXf data(2, 3); // 2 channels, 3 time steps

    // Initialize with some test data
    data << -1.0f, 0.5f, 1.0f, -2.0f, -0.5f, 0.0f;

    // Create PReLU with different slopes for each channel
    std::vector<float> slopes = {0.01f, 0.05f}; // slope 0.01 for channel 0, 0.05 for channel 1
    nam::activations::ActivationPReLU prelu(slopes);

    // Apply the activation
    prelu.apply(data);

    // Verify the results
    // Channel 0 (slope = 0.01):
    assert(fabs(data(0, 0) - (-0.01f)) < 1e-6); // -1.0 * 0.01 = -0.01
    assert(fabs(data(0, 1) - 0.5f) < 1e-6); // 0.5 (positive, unchanged)
    assert(fabs(data(0, 2) - 1.0f) < 1e-6); // 1.0 (positive, unchanged)

    // Channel 1 (slope = 0.05):
    assert(fabs(data(1, 0) - (-0.10f)) < 1e-6); // -2.0 * 0.05 = -0.10
    assert(fabs(data(1, 1) - (-0.025f)) < 1e-6); // -0.5 * 0.05 = -0.025
    assert(fabs(data(1, 2) - 0.0f) < 1e-6); // 0.0 (unchanged)
  }

  static void test_wrong_number_of_channels_matrix()
  {
    // Test that we fail when matrix has more channels than slopes
    // Note: This validation only runs in debug builds (#ifndef NDEBUG)
    Eigen::MatrixXf data(3, 2); // 3 channels, 2 time steps

    // Initialize with test data
    data << -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f;

    // Create PReLU with only 2 slopes for 3 channels
    std::vector<float> slopes = {0.01f, 0.05f};
    nam::activations::ActivationPReLU prelu(slopes);

#ifndef NDEBUG
    // In debug mode, this should throw std::invalid_argument
    bool caught = false;
    try
    {
      prelu.apply(data);
    }
    catch (const std::invalid_argument& e)
    {
      caught = true;
    }
    assert(caught && "Expected std::invalid_argument for channel count mismatch");
#endif
  }

  static void test_wrong_size_array()
  {
    // Test that we fail when array size doesn't divide evenly by channel count
    // Note: This validation only runs in debug builds (#ifndef NDEBUG)

    // Create PReLU with 2 channels
    std::vector<float> slopes = {0.01f, 0.05f};
    nam::activations::ActivationPReLU prelu(slopes);

    // Array of size 5 doesn't divide evenly by 2 channels
    std::vector<float> data = {-1.0f, -2.0f, 0.5f, 1.0f, -0.5f};

#ifndef NDEBUG
    // In debug mode, this should throw std::invalid_argument
    bool caught = false;
    try
    {
      prelu.apply(data.data(), (long)data.size());
    }
    catch (const std::invalid_argument& e)
    {
      caught = true;
    }
    assert(caught && "Expected std::invalid_argument for array size mismatch");
#endif
  }

  static void test_valid_array_size()
  {
    // Test that valid array sizes work correctly

    // Create PReLU with 2 channels
    std::vector<float> slopes = {0.1f, 0.2f};
    nam::activations::ActivationPReLU prelu(slopes);

    // Array of size 6 divides evenly by 2 channels (3 time steps per channel)
    std::vector<float> data = {-1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f};

    // Should not throw
    prelu.apply(data.data(), (long)data.size());

    // Verify results: alternating between slope 0.1 and 0.2
    assert(fabs(data[0] - (-0.1f)) < 1e-6); // channel 0, slope 0.1
    assert(fabs(data[1] - (-0.2f)) < 1e-6); // channel 1, slope 0.2
    assert(fabs(data[2] - (-0.1f)) < 1e-6); // channel 0, slope 0.1
    assert(fabs(data[3] - (-0.2f)) < 1e-6); // channel 1, slope 0.2
    assert(fabs(data[4] - (-0.1f)) < 1e-6); // channel 0, slope 0.1
    assert(fabs(data[5] - (-0.2f)) < 1e-6); // channel 1, slope 0.2
  }
};

class TestTypedActivationConfig
{
public:
  static void test_simple_config()
  {
    // Test simple() factory method
    auto config = nam::activations::ActivationConfig::simple(nam::activations::ActivationType::ReLU);
    assert(config.type == nam::activations::ActivationType::ReLU);
    assert(!config.negative_slope.has_value());
    assert(!config.negative_slopes.has_value());

    auto act = nam::activations::Activation::get_activation(config);
    assert(act != nullptr);
  }

  static void test_all_simple_types()
  {
    // Test that all simple activation types work
    std::vector<nam::activations::ActivationType> types = {
      nam::activations::ActivationType::Tanh,      nam::activations::ActivationType::Hardtanh,
      nam::activations::ActivationType::Fasttanh,  nam::activations::ActivationType::ReLU,
      nam::activations::ActivationType::Sigmoid,   nam::activations::ActivationType::SiLU,
      nam::activations::ActivationType::Hardswish, nam::activations::ActivationType::Softsign};

    for (auto type : types)
    {
      auto config = nam::activations::ActivationConfig::simple(type);
      auto act = nam::activations::Activation::get_activation(config);
      assert(act != nullptr);
    }
  }

  static void test_leaky_relu_config()
  {
    // Test LeakyReLU with custom negative slope
    nam::activations::ActivationConfig config;
    config.type = nam::activations::ActivationType::LeakyReLU;
    config.negative_slope = 0.2f;

    auto act = nam::activations::Activation::get_activation(config);
    assert(act != nullptr);

    // Verify the behavior
    std::vector<float> data = {-1.0f, 0.0f, 1.0f};
    act->apply(data.data(), (long)data.size());
    assert(fabs(data[0] - (-0.2f)) < 1e-6); // -1.0 * 0.2 = -0.2
    assert(fabs(data[1] - 0.0f) < 1e-6);
    assert(fabs(data[2] - 1.0f) < 1e-6);
  }

  static void test_prelu_single_slope_config()
  {
    // Test PReLU with single slope
    nam::activations::ActivationConfig config;
    config.type = nam::activations::ActivationType::PReLU;
    config.negative_slope = 0.25f;

    auto act = nam::activations::Activation::get_activation(config);
    assert(act != nullptr);
  }

  static void test_prelu_multi_slope_config()
  {
    // Test PReLU with multiple slopes (per-channel)
    nam::activations::ActivationConfig config;
    config.type = nam::activations::ActivationType::PReLU;
    config.negative_slopes = std::vector<float>{0.1f, 0.2f, 0.3f};

    auto act = nam::activations::Activation::get_activation(config);
    assert(act != nullptr);

    // Verify per-channel behavior
    Eigen::MatrixXf data(3, 2);
    data << -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f;

    act->apply(data);

    // Channel 0 (slope 0.1): -1.0 * 0.1 = -0.1
    assert(fabs(data(0, 0) - (-0.1f)) < 1e-6);
    // Channel 1 (slope 0.2): -1.0 * 0.2 = -0.2
    assert(fabs(data(1, 0) - (-0.2f)) < 1e-6);
    // Channel 2 (slope 0.3): -1.0 * 0.3 = -0.3
    assert(fabs(data(2, 0) - (-0.3f)) < 1e-6);
    // Positive values unchanged
    assert(fabs(data(0, 1) - 1.0f) < 1e-6);
  }

  static void test_leaky_hardtanh_config()
  {
    // Test LeakyHardtanh with custom parameters
    nam::activations::ActivationConfig config;
    config.type = nam::activations::ActivationType::LeakyHardtanh;
    config.min_val = -2.0f;
    config.max_val = 2.0f;
    config.min_slope = 0.1f;
    config.max_slope = 0.1f;

    auto act = nam::activations::Activation::get_activation(config);
    assert(act != nullptr);
  }

  static void test_softsign_config()
  {
    // Test Softsign configuration
    nam::activations::ActivationConfig config;
    config.type = nam::activations::ActivationType::Softsign;

    auto act = nam::activations::Activation::get_activation(config);
    assert(act != nullptr);

    // Verify the behavior
    std::vector<float> data = {-1.0f, 0.0f, 1.0f};
    act->apply(data.data(), (long)data.size());
    assert(fabs(data[0] - (-0.5f)) < 1e-6); // -1 / (1 + 1) = -0.5
    assert(fabs(data[1] - 0.0f) < 1e-6);
    assert(fabs(data[2] - 0.5f) < 1e-6); // 1 / (1 + 1) = 0.5
  }

  static void test_from_json_string()
  {
    // Test from_json with string input
    nlohmann::json j = "ReLU";
    auto config = nam::activations::ActivationConfig::from_json(j);
    assert(config.type == nam::activations::ActivationType::ReLU);
  }

  static void test_from_json_object()
  {
    // Test from_json with object input
    nlohmann::json j = {{"type", "LeakyReLU"}, {"negative_slope", 0.15f}};
    auto config = nam::activations::ActivationConfig::from_json(j);
    assert(config.type == nam::activations::ActivationType::LeakyReLU);
    assert(config.negative_slope.has_value());
    assert(fabs(config.negative_slope.value() - 0.15f) < 1e-6);
  }

  static void test_from_json_prelu_multi()
  {
    // Test from_json with PReLU multi-slope
    nlohmann::json j = {{"type", "PReLU"}, {"negative_slopes", {0.1f, 0.2f, 0.3f, 0.4f}}};
    auto config = nam::activations::ActivationConfig::from_json(j);
    assert(config.type == nam::activations::ActivationType::PReLU);
    assert(config.negative_slopes.has_value());
    assert(config.negative_slopes.value().size() == 4);
  }

  static void test_from_json_softsign_string()
  {
    // Test from_json with Softsign as string
    nlohmann::json j = "Softsign";
    auto config = nam::activations::ActivationConfig::from_json(j);
    assert(config.type == nam::activations::ActivationType::Softsign);
  }

  static void test_from_json_softsign_object()
  {
    // Test from_json with Softsign as object (alpha parameter is ignored)
    nlohmann::json j = {{"type", "Softsign"}, {"alpha", 0.5f}};
    auto config = nam::activations::ActivationConfig::from_json(j);
    assert(config.type == nam::activations::ActivationType::Softsign);
  }

  static void test_unknown_activation_throws()
  {
    // Test that unknown activation type throws
    nlohmann::json j = "UnknownActivation";
    bool threw = false;
    try
    {
      nam::activations::ActivationConfig::from_json(j);
    }
    catch (const std::runtime_error& e)
    {
      threw = true;
    }
    assert(threw);
  }
};

class TestBatchActivations
{
public:
  static void test_batch_accuracy_and_tails()
  {
    const long lengths[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65, 257};

    nam::activations::ActivationTanh a_tanh;
    nam::activations::ActivationSigmoid a_sig;
    nam::activations::ActivationSwish a_swish;
    nam::activations::ActivationHardSwish a_hswish;
    nam::activations::ActivationSoftsign a_softsign;
    nam::activations::ActivationLeakyHardTanh a_lht(-1.0f, 1.0f, 0.01f, 0.05f);

    auto check_activation = [&](nam::activations::Activation& act, auto ref_fn, float tol) {
      for (const long n : lengths)
      {
        std::vector<float> src(static_cast<std::size_t>(n));
        for (long i = 0; i < n; ++i)
        {
          // Span [-12, +12] plus edge values on larger slices
          src[static_cast<std::size_t>(i)] = std::sin(static_cast<float>(i) * 0.37f + 0.1f) * 12.0f;
        }
        if (n >= 6)
        {
          src[0] = 0.0f;
          src[1] = -0.0f;
          src[2] = -100.0f;
          src[3] = 100.0f;
          src[4] = -1000.0f;
          src[5] = 1000.0f;
        }
        std::vector<float> dst = src;
        act.apply(dst.data(), n);
        for (long i = 0; i < n; ++i)
        {
          const float expected = ref_fn(src[static_cast<std::size_t>(i)]);
          const float actual = dst[static_cast<std::size_t>(i)];
          assert(std::isfinite(actual));
          assert(std::fabs(actual - expected) <= tol);
        }
      }
    };

    check_activation(a_tanh, [](float x) { return std::tanh(x); }, 2e-6f);
    check_activation(a_sig, [](float x) { return nam::activations::sigmoid(x); }, 2e-6f);
    check_activation(a_swish, [](float x) { return nam::activations::swish(x); }, 5e-6f);
    check_activation(a_hswish, [](float x) { return nam::activations::hardswish(x); }, 1e-6f);
    check_activation(a_softsign, [](float x) { return nam::activations::softsign(x); }, 2e-6f);
    check_activation(
      a_lht, [](float x) { return nam::activations::leaky_hardtanh(x, -1.0f, 1.0f, 0.01f, 0.05f); }, 1e-6f);

    // Odd symmetry check for Tanh: tanh(-x) == -tanh(x)
    {
      std::vector<float> pos = {0.0f, 1e-5f, 0.25f, 1.0f, 2.5f, 5.0f, 10.0f, 50.0f, 0.73f};
      std::vector<float> neg(pos.size());
      for (std::size_t i = 0; i < pos.size(); ++i)
        neg[i] = -pos[i];
      a_tanh.apply(pos.data(), static_cast<long>(pos.size()));
      a_tanh.apply(neg.data(), static_cast<long>(neg.size()));
      for (std::size_t i = 0; i < pos.size(); ++i)
        assert(std::fabs(pos[i] + neg[i]) <= 1e-7f);
    }

    // Multi-channel PReLU parity across 1, 3, 4, 5, 8, 13 channels (flat pointer & Eigen::MatrixXf)
    for (const int ch : {1, 3, 4, 5, 8, 13})
    {
      std::vector<float> slopes(static_cast<std::size_t>(ch));
      for (int c = 0; c < ch; ++c)
        slopes[static_cast<std::size_t>(c)] = 0.01f + 0.02f * static_cast<float>(c);
      nam::activations::ActivationPReLU prelu(slopes);

      const int frames = 17;
      Eigen::MatrixXf mat(ch, frames);
      for (int f = 0; f < frames; ++f)
        for (int c = 0; c < ch; ++c)
          mat(c, f) = std::sin(static_cast<float>(f * 13 + c * 7 + 1) * 0.29f) * 3.0f;

      Eigen::MatrixXf mat_copy = mat;
      prelu.apply(mat);
      prelu.apply(mat_copy.data(), static_cast<long>(ch * frames));

      for (int f = 0; f < frames; ++f)
      {
        for (int c = 0; c < ch; ++c)
        {
          const float orig = std::sin(static_cast<float>(f * 13 + c * 7 + 1) * 0.29f) * 3.0f;
          const float expected = nam::activations::leaky_relu(orig, slopes[static_cast<std::size_t>(c)]);
          assert(std::fabs(mat(c, f) - expected) <= 1e-6f);
          assert(std::fabs(mat_copy(c, f) - expected) <= 1e-6f);
        }
      }
    }

    // Real-time zero-allocation check for vectorized batch activations
    {
      std::vector<float> buf(257, 0.25f);
      nam::activations::ActivationPReLU prelu8(
        std::vector<float>{0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f, 0.07f, 0.08f});
      std::vector<float> buf8(128, -0.5f);
      allocation_tracking::run_allocation_test_no_allocations(
        nullptr,
        [&]() {
          a_tanh.apply(buf.data(), static_cast<long>(buf.size()));
          a_sig.apply(buf.data(), static_cast<long>(buf.size()));
          a_swish.apply(buf.data(), static_cast<long>(buf.size()));
          a_hswish.apply(buf.data(), static_cast<long>(buf.size()));
          a_softsign.apply(buf.data(), static_cast<long>(buf.size()));
          a_lht.apply(buf.data(), static_cast<long>(buf.size()));
          prelu8.apply(buf8.data(), static_cast<long>(buf8.size()));
        },
        nullptr, "Batch activations apply() zero allocations");
    }
  }
};

}; // namespace test_activations
