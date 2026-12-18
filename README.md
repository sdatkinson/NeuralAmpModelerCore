# NeuralAmpModelerCore

[![Build](https://github.com/sdatkinson/NeuralAmpModelerCore/actions/workflows/build.yml/badge.svg)](https://github.com/sdatkinson/NeuralAmpModelerCore/actions/workflows/build.yml)

Core C++ DSP library for NAM plugins.

For an example of how to use, see [NeuralAmpModelerPlugin](https://github.com/sdatkinson/NeuralAmpModelerPlugin).

## Building the tools

On Linux or macOS, install CMake and a C++20 compiler such as Clang.
Run these commands from the NeuralAmpModelerCore repository root so the
tests can find the example files.

```sh
git submodule update --init --recursive
CXX=clang++ cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j4
./build/tools/loadmodel example_models/wavenet.nam
./build/tools/run_tests
```

If you only need the tools used by [NamIntegrationTests](https://github.com/Atkinson-Advanced-Modeling/NamIntegrationTests),
run `cmake --build build --target loadmodel render -j4` after configuring.
Both executables will be in `build/tools/`. For other build configurations,
see the [CI workflow](.github/workflows/build.yml).

## Included Tools

* [`run_tests`](tools/run_tests.cpp) runs the unit tests.
* [`loadmodel`](tools/loadmodel.cpp) checks whether Core can load a `.nam` file.
* [`render`](tools/render.cpp) processes a WAV file through a model.
* [`benchmodel`](tools/benchmodel.cpp) measures how quickly a model runs. For more granular profiling tools, see the [`main-profiling`](https://github.com/sdatkinson/NeuralAmpModelerCore/tree/main-profiling) branch.

## Requirements

The CMake build targets C++20 (`CMAKE_CXX_STANDARD 20` in `CMakeLists.txt`; several tool targets also pin `cxx_std_20`). Use a compiler with C++20 support, for example a recent MSVC toolset on Windows. `NAM/wavenet/slimmable.h` falls back to the `std::atomic_*` free functions on standard libraries without `std::atomic<std::shared_ptr<T>>`, but that is a compatibility path rather than the configured build: CI currently builds on Ubuntu with libstdc++ and libc++ only.

## Sharp edges
This library uses [Eigen](http://eigen.tuxfamily.org) to do the linear algebra routines that its neural networks require. Since these models hold their parameters as eigen object members, there is a risk with certain compilers and compiler optimizations that their memory is not aligned properly. This can be worked around by providing two preprocessor macros: `EIGEN_MAX_ALIGN_BYTES 0` and `EIGEN_DONT_VECTORIZE`, though this will probably harm performance. See [Structs Having Eigen Members](http://eigen.tuxfamily.org/dox-3.2/group__TopicStructHavingEigenMembers.html) for more information. This is being tracked as [Issue 67](https://github.com/sdatkinson/NeuralAmpModelerCore/issues/67).

## Sponsors

<div align="center">
  <img src="media/tone3000-logo.svg" alt="Tone3000 logo">
</div>

Development of version 0.4.0 of this library has been generously supported by [TONE3000](https://tone3000.com). 
**Thank you!**
