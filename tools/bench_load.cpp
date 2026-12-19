// Measure a host that parses a .nam once and constructs independent instances.
// Example: bench_load 200 16 example_models/A2.nam example_models/lstm.nam
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "NAM/get_dsp.h"

namespace
{
using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;

void report(std::vector<double>& times)
{
  std::sort(times.begin(), times.end());
  for (size_t pct : {50, 99})
    std::cout << ',' << times[(pct * times.size() - 1) / 100];
}

void benchmark(const std::string& path, int iterations, int instances)
{
  std::ifstream file(path, std::ios::binary);
  if (!file)
    throw std::runtime_error("Cannot open " + path);
  const std::string bytes(std::istreambuf_iterator<char>{file}, {});
  std::vector<double> parse, build, total;
  for (int i = -3; i < iterations; ++i)
  {
    std::vector<std::unique_ptr<nam::DSP>> models;
    models.reserve(instances);
    const auto start = Clock::now();
    const auto config = nlohmann::json::parse(bytes);
    const auto parsed = Clock::now();
    for (int j = 0; j < instances; ++j)
      models.push_back(nam::get_dsp(config));
    const auto ready = Clock::now();
    // Exclude warmup, file I/O, host Reset/processing and destruction.
    if (i >= 0)
    {
      parse.push_back(Milliseconds(parsed - start).count());
      build.push_back(Milliseconds(ready - parsed).count());
      total.push_back(Milliseconds(ready - start).count());
    }
  }
  std::cout << std::quoted(std::filesystem::path(path).generic_string(), '"', '"') << ',' << iterations << ','
            << instances;
  report(parse);
  report(build);
  report(total);
  std::cout << std::endl;
}
} // namespace

int main(int argc, char** argv)
{
  try
  {
    const int iterations = argc < 2 ? 0 : std::stoi(argv[1]);
    const int instances = argc < 3 ? 0 : std::stoi(argv[2]);
    if (argc < 4 || iterations < 1 || instances < 1)
      throw std::invalid_argument("Usage: bench_load <iterations> <instances> <model.nam> [...]");
    std::cout << "file,iterations,instances,parse_p50_ms,parse_p99_ms,build_p50_ms,build_p99_ms,"
                 "total_p50_ms,total_p99_ms\n";
    for (int i = 3; i < argc; ++i)
      benchmark(argv[i], iterations, instances);
  }
  catch (const std::exception& e)
  {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
