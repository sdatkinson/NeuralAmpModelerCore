// Tests for gating activation functions

#include <cassert>
#include <string>
#include <vector>
#include <cmath>
#include <iostream>
#include <memory>

#include "NAM/gating_activations.h"
#include "NAM/activations.h"
#include "allocation_tracking.h"

namespace test_gating_activations
{

// Helper to create a non-owning shared_ptr for stack-allocated activations in tests
template <typename T>
nam::activations::Activation::Ptr make_test_ptr(T& activation)
{
  return nam::activations::Activation::Ptr(&activation, [](nam::activations::Activation*) {});
}

class TestGatingActivation
{
public:
  static void test_basic_functionality()
  {
    // Create test input data (2 rows, 3 columns)
    Eigen::MatrixXf input(2, 3);
    input << 1.0f, -1.0f, 0.0f, 0.5f, 0.8f, 1.0f;

    Eigen::MatrixXf output(1, 3);

    // Create gating activation with default activations (1 input channel, 1 gating channel)
    nam::activations::ActivationIdentity identity_act;
    nam::activations::ActivationSigmoid sigmoid_act;
    nam::gating_activations::GatingActivation gating_act(make_test_ptr(identity_act), make_test_ptr(sigmoid_act), 1);

    // Apply the activation
    gating_act.apply(input, output);

    // Basic checks
    assert(output.rows() == 1);
    assert(output.cols() == 3);

    // The output should be element-wise multiplication of the two rows
    // after applying activations
  }

  static void test_with_custom_activations()
  {
    // Create custom activations
    nam::activations::ActivationLeakyReLU leaky_relu(0.01f);
    nam::activations::ActivationLeakyReLU leaky_relu2(0.05f);

    // Create test input data
    Eigen::MatrixXf input(2, 2);
    input << -1.0f, 1.0f, -2.0f, 0.5f;

    Eigen::MatrixXf output(1, 2);

    // Create gating activation with custom activations
    nam::gating_activations::GatingActivation gating_act(make_test_ptr(leaky_relu), make_test_ptr(leaky_relu2), 1);

    // Apply the activation
    gating_act.apply(input, output);

    // Verify dimensions
    assert(output.rows() == 1);
    assert(output.cols() == 2);
  }

  static void test_error_handling()
  {
    // Test with insufficient rows - should assert
    // In real-time code, we use asserts instead of exceptions for performance
    // These tests would normally crash the program due to asserts
    // In production, these conditions should never occur if the code is used correctly
  }

  static void test_multi_chunk_and_aliased_toprows()
  {
    const int channel_counts[] = {1, 3, 4, 5, 8, 13, 16, 128};
    const int frame_counts[] = {0, 1, 3, 63, 64, 65, 130};

    nam::activations::ActivationLeakyReLU lrelu(0.05f);
    nam::activations::ActivationSigmoid sigmoid;

    for (const int ch : channel_counts)
    {
      nam::gating_activations::GatingActivation gating(make_test_ptr(lrelu), make_test_ptr(sigmoid), ch);

      for (const int nf : frame_counts)
      {
        Eigen::MatrixXf input(2 * ch, nf);
        for (int f = 0; f < nf; ++f)
          for (int r = 0; r < 2 * ch; ++r)
            input(r, f) = std::sin(static_cast<float>(r * 13 + f * 7 + 1) * 0.17f) * 2.0f;

        // Contiguous out-of-place output
        Eigen::MatrixXf output(ch, nf);
        output.setConstant(-999.0f);
        gating.apply(input, output);

        // In-place aliased WaveNet pattern: output = z.topRows(ch).leftCols(nf)
        Eigen::MatrixXf z = input;
        auto in_blk = z.leftCols(nf);
        auto out_blk = z.topRows(ch).leftCols(nf);
        gating.apply(in_blk, out_blk);

        for (int f = 0; f < nf; ++f)
        {
          for (int c = 0; c < ch; ++c)
          {
            const float expected = nam::activations::leaky_relu(input(c, f), 0.05f)
                                   * nam::activations::sigmoid(input(c + ch, f));
            assert(std::abs(output(c, f) - expected) < 1e-6f);
            assert(std::abs(z(c, f) - expected) < 1e-6f);
            // Bottom rows of z must remain untouched
            assert(z(c + ch, f) == input(c + ch, f));
          }
        }
      }
    }

    // Multi-channel PReLU across multiple chunks to verify per-channel slope indexing
    {
      const int ch = 5;
      const int nf = 130;
      std::vector<float> slopes = {0.01f, 0.05f, 0.1f, 0.2f, 0.3f};
      nam::activations::ActivationPReLU prelu(slopes);
      nam::activations::ActivationSigmoid sig;
      nam::gating_activations::GatingActivation gating(make_test_ptr(prelu), make_test_ptr(sig), ch);

      Eigen::MatrixXf input(2 * ch, nf);
      for (int f = 0; f < nf; ++f)
        for (int r = 0; r < 2 * ch; ++r)
          input(r, f) = std::sin(static_cast<float>(r * 11 + f * 5 + 3) * 0.23f) * 2.0f;

      Eigen::MatrixXf output(ch, nf);
      gating.apply(input, output);

      for (int f = 0; f < nf; ++f)
      {
        for (int c = 0; c < ch; ++c)
        {
          const float expected =
            nam::activations::leaky_relu(input(c, f), slopes[c]) * nam::activations::sigmoid(input(c + ch, f));
          assert(std::abs(output(c, f) - expected) < 1e-6f);
        }
      }
    }

    // Row-major matrix fallback path (!kDirectAccess)
    {
      const int ch = 5;
      const int nf = 130;
      using RowMajorMatrixXf = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
      RowMajorMatrixXf input(2 * ch, nf);
      for (int f = 0; f < nf; ++f)
        for (int r = 0; r < 2 * ch; ++r)
          input(r, f) = std::sin(static_cast<float>(r * 13 + f * 7 + 1) * 0.17f) * 2.0f;

      RowMajorMatrixXf output(ch, nf);
      nam::gating_activations::GatingActivation gating(make_test_ptr(lrelu), make_test_ptr(sigmoid), ch);
      gating.apply(input, output);

      for (int f = 0; f < nf; ++f)
      {
        for (int c = 0; c < ch; ++c)
        {
          const float expected =
            nam::activations::leaky_relu(input(c, f), 0.05f) * nam::activations::sigmoid(input(c + ch, f));
          assert(std::abs(output(c, f) - expected) < 1e-6f);
        }
      }
    }

    // Real-time zero-allocation check across multi-chunk aliased apply()
    {
      const int ch = 16;
      const int nf = 130;
      nam::activations::ActivationLeakyReLU lrelu_rt(0.01f);
      nam::activations::ActivationSigmoid sig_rt;
      nam::gating_activations::GatingActivation gating(make_test_ptr(lrelu_rt), make_test_ptr(sig_rt), ch);

      Eigen::MatrixXf z(2 * ch, nf);
      z.setConstant(0.5f);
      auto in_blk = z.leftCols(nf);
      auto out_blk = z.topRows(ch).leftCols(nf);

      allocation_tracking::run_allocation_test_no_allocations(
        nullptr, [&]() { gating.apply(in_blk, out_blk); }, nullptr,
        "GatingActivation::apply multi-chunk aliased topRows");
    }
  }
};

class TestBlendingActivation
{
public:
  static void test_basic_functionality()
  {
    // Create test input data (2 rows, 3 columns)
    Eigen::MatrixXf input(2, 3);
    input << 1.0f, -1.0f, 0.0f, 0.5f, 0.8f, 1.0f;

    Eigen::MatrixXf output(1, 3);

    // Create blending activation (1 input channel)
    nam::activations::ActivationIdentity identity_act;
    nam::activations::ActivationIdentity identity_blend_act;
    nam::gating_activations::BlendingActivation blending_act(
      make_test_ptr(identity_act), make_test_ptr(identity_blend_act), 1);

    // Apply the activation
    blending_act.apply(input, output);

    // Basic checks
    assert(output.rows() == 1);
    assert(output.cols() == 3);
  }

  static void test_blending_behavior()
  {
    // Test blending with different activation functions
    // Create test input data (2 rows, 2 columns)
    Eigen::MatrixXf input(2, 2);
    input << 1.0f, -1.0f, 0.5f, 0.8f;

    Eigen::MatrixXf output(1, 2);

    // Test with default (linear) activations
    nam::activations::ActivationIdentity identity_act;
    nam::activations::ActivationIdentity identity_blend_act;
    nam::gating_activations::BlendingActivation blending_act(
      make_test_ptr(identity_act), make_test_ptr(identity_blend_act), 1);
    blending_act.apply(input, output);

    // With linear activations, blending should be:
    // alpha = blend_input (since linear activation does nothing)
    // output = alpha * input + (1 - alpha) * input = input
    // So output should equal the first row (input after activation)
    assert(fabs(output(0, 0) - 1.0f) < 1e-6);
    assert(fabs(output(0, 1) - (-1.0f)) < 1e-6);

    // Test with sigmoid blending activation
    auto sigmoid_act = nam::activations::Activation::get_activation(std::string("Sigmoid"));
    nam::gating_activations::BlendingActivation blending_act2(make_test_ptr(identity_act), sigmoid_act, 1);
    blending_act2.apply(input, output);

    // With sigmoid blending, alpha values should be between 0 and 1
    // For input 0.5, sigmoid(0.5) ≈ 0.622
    // For input 0.8, sigmoid(0.8) ≈ 0.690
    float alpha0 = 1.0f / (1.0f + expf(-0.5f)); // sigmoid(0.5)
    float alpha1 = 1.0f / (1.0f + expf(-0.8f)); // sigmoid(0.8)

    // Expected output: alpha * activated_input + (1 - alpha) * pre_activation_input
    // Since input activation is linear, activated_input = pre_activation_input = input
    // So output = alpha * input + (1 - alpha) * input = input
    // This is the same as with linear activations
    assert(fabs(output(0, 0) - 1.0f) < 1e-6);
    assert(fabs(output(0, 1) - (-1.0f)) < 1e-6);
  }

  static void test_with_custom_activations()
  {
    // Create custom activations
    nam::activations::ActivationLeakyReLU leaky_relu(0.01f);
    nam::activations::ActivationLeakyReLU leaky_relu2(0.05f);

    // Create test input data
    Eigen::MatrixXf input(2, 2);
    input << -1.0f, 1.0f, -2.0f, 0.5f;

    Eigen::MatrixXf output(1, 2);

    // Create blending activation with custom activations
    nam::gating_activations::BlendingActivation blending_act(make_test_ptr(leaky_relu), make_test_ptr(leaky_relu2), 1);

    // Apply the activation
    blending_act.apply(input, output);

    // Verify dimensions
    assert(output.rows() == 1);
    assert(output.cols() == 2);
  }

  static void test_error_handling()
  {
    // Test with insufficient rows - should assert
    Eigen::MatrixXf input(1, 2); // Only 1 row
    Eigen::MatrixXf output(1, 2);

    nam::activations::ActivationIdentity identity_act;
    nam::activations::ActivationIdentity identity_blend_act;
    nam::gating_activations::BlendingActivation blending_act(
      make_test_ptr(identity_act), make_test_ptr(identity_blend_act), 1);

    // This should trigger an assert and terminate the program
    // We can't easily test asserts in a unit test framework without special handling
    // For real-time code, we rely on the asserts to catch issues during development

    // Test with invalid number of channels - should assert in constructor
    // These tests would normally crash the program due to asserts
    // In production, these conditions should never occur if the code is used correctly
  }

  static void test_edge_cases()
  {
    // Test with zero input
    Eigen::MatrixXf input(2, 1);
    input << 0.0f, 0.0f;

    Eigen::MatrixXf output(1, 1);

    nam::activations::ActivationIdentity identity_act;
    nam::activations::ActivationIdentity identity_blend_act;
    nam::gating_activations::BlendingActivation blending_act(
      make_test_ptr(identity_act), make_test_ptr(identity_blend_act), 1);
    blending_act.apply(input, output);

    assert(fabs(output(0, 0) - 0.0f) < 1e-6);

    // Test with large values
    Eigen::MatrixXf input2(2, 1);
    input2 << 1000.0f, -1000.0f;

    blending_act.apply(input2, output);

    // Should handle large values without issues
    assert(output.rows() == 1);
    assert(output.cols() == 1);
  }

  static void test_multi_chunk_and_aliased_toprows()
  {
    const int channel_counts[] = {1, 3, 4, 5, 8, 13, 16, 128};
    const int frame_counts[] = {0, 1, 3, 63, 64, 65, 130};

    nam::activations::ActivationLeakyReLU lrelu(0.05f);
    nam::activations::ActivationSigmoid sigmoid;

    for (const int ch : channel_counts)
    {
      nam::gating_activations::BlendingActivation blending(make_test_ptr(lrelu), make_test_ptr(sigmoid), ch);

      for (const int nf : frame_counts)
      {
        Eigen::MatrixXf input(2 * ch, nf);
        for (int f = 0; f < nf; ++f)
          for (int r = 0; r < 2 * ch; ++r)
            input(r, f) = std::sin(static_cast<float>(r * 17 + f * 9 + 2) * 0.19f) * 2.0f;

        // Contiguous out-of-place output
        Eigen::MatrixXf output(ch, nf);
        output.setConstant(-999.0f);
        blending.apply(input, output);

        // In-place aliased WaveNet pattern: output = z.topRows(ch).leftCols(nf)
        Eigen::MatrixXf z = input;
        auto in_blk = z.leftCols(nf);
        auto out_blk = z.topRows(ch).leftCols(nf);
        blending.apply(in_blk, out_blk);

        for (int f = 0; f < nf; ++f)
        {
          for (int c = 0; c < ch; ++c)
          {
            const float pre = input(c, f);
            const float act = nam::activations::leaky_relu(pre, 0.05f);
            const float alpha = nam::activations::sigmoid(input(c + ch, f));
            const float expected = alpha * act + (1.0f - alpha) * pre;
            assert(std::abs(output(c, f) - expected) < 1e-6f);
            assert(std::abs(z(c, f) - expected) < 1e-6f);
            // Bottom rows of z must remain untouched
            assert(z(c + ch, f) == input(c + ch, f));
          }
        }
      }
    }

    // Multi-channel PReLU across multiple chunks to verify per-channel slope indexing
    {
      const int ch = 5;
      const int nf = 130;
      std::vector<float> slopes = {0.01f, 0.05f, 0.1f, 0.2f, 0.3f};
      nam::activations::ActivationPReLU prelu(slopes);
      nam::activations::ActivationSigmoid sig;
      nam::gating_activations::BlendingActivation blending(make_test_ptr(prelu), make_test_ptr(sig), ch);

      Eigen::MatrixXf input(2 * ch, nf);
      for (int f = 0; f < nf; ++f)
        for (int r = 0; r < 2 * ch; ++r)
          input(r, f) = std::sin(static_cast<float>(r * 7 + f * 13 + 1) * 0.21f) * 2.0f;

      Eigen::MatrixXf output(ch, nf);
      blending.apply(input, output);

      for (int f = 0; f < nf; ++f)
      {
        for (int c = 0; c < ch; ++c)
        {
          const float pre = input(c, f);
          const float act = nam::activations::leaky_relu(pre, slopes[c]);
          const float alpha = nam::activations::sigmoid(input(c + ch, f));
          const float expected = alpha * act + (1.0f - alpha) * pre;
          assert(std::abs(output(c, f) - expected) < 1e-6f);
        }
      }
    }

    // Partial shifted overlap fallback (!exact_inplace && !disjoint)
    {
      const int ch = 5;
      const int nf = 130;
      Eigen::MatrixXf input(2 * ch, nf);
      for (int f = 0; f < nf; ++f)
        for (int r = 0; r < 2 * ch; ++r)
          input(r, f) = std::sin(static_cast<float>(r * 19 + f * 11 + 5) * 0.17f) * 2.0f;

      Eigen::MatrixXf z = input;
      auto in_blk = z.leftCols(nf);
      auto out_blk = z.middleRows(1, ch).leftCols(nf);
      nam::gating_activations::BlendingActivation blending(make_test_ptr(lrelu), make_test_ptr(sigmoid), ch);
      blending.apply(in_blk, out_blk);

      for (int f = 0; f < nf; ++f)
      {
        for (int c = 0; c < ch; ++c)
        {
          const float pre = input(c, f);
          const float act = nam::activations::leaky_relu(pre, 0.05f);
          const float alpha = nam::activations::sigmoid(input(c + ch, f));
          const float expected = alpha * act + (1.0f - alpha) * pre;
          assert(std::abs(z(c + 1, f) - expected) < 1e-6f);
        }
      }
    }

    // Row-major matrix fallback path (!kDirectAccess)
    {
      const int ch = 5;
      const int nf = 130;
      using RowMajorMatrixXf = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
      RowMajorMatrixXf input(2 * ch, nf);
      for (int f = 0; f < nf; ++f)
        for (int r = 0; r < 2 * ch; ++r)
          input(r, f) = std::sin(static_cast<float>(r * 17 + f * 9 + 2) * 0.19f) * 2.0f;

      RowMajorMatrixXf output(ch, nf);
      nam::gating_activations::BlendingActivation blending(make_test_ptr(lrelu), make_test_ptr(sigmoid), ch);
      blending.apply(input, output);

      for (int f = 0; f < nf; ++f)
      {
        for (int c = 0; c < ch; ++c)
        {
          const float pre = input(c, f);
          const float act = nam::activations::leaky_relu(pre, 0.05f);
          const float alpha = nam::activations::sigmoid(input(c + ch, f));
          const float expected = alpha * act + (1.0f - alpha) * pre;
          assert(std::abs(output(c, f) - expected) < 1e-6f);
        }
      }
    }

    // Real-time zero-allocation check across multi-chunk aliased apply()
    {
      const int ch = 16;
      const int nf = 130;
      nam::activations::ActivationLeakyReLU lrelu_rt(0.01f);
      nam::activations::ActivationSigmoid sig_rt;
      nam::gating_activations::BlendingActivation blending(make_test_ptr(lrelu_rt), make_test_ptr(sig_rt), ch);

      Eigen::MatrixXf z(2 * ch, nf);
      z.setConstant(0.5f);
      auto in_blk = z.leftCols(nf);
      auto out_blk = z.topRows(ch).leftCols(nf);

      allocation_tracking::run_allocation_test_no_allocations(
        nullptr, [&]() { blending.apply(in_blk, out_blk); }, nullptr,
        "BlendingActivation::apply multi-chunk aliased topRows");
    }
  }
};

}; // namespace test_gating_activations
