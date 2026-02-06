#pragma once

// Disable all timers
// #define DISABLE_TIMING

#define INFERENCE_TYPE Layer::InfType::QUANTIZED
#define NUM_QUANT_BITS 8
#define QUANTIZE

#ifdef QUANTIZE
    #define VAR_SIZE 1
#else
    #define VAR_SIZE 4
#endif

namespace ML {
namespace Config {
constexpr bool ENABLE_SIMD = false;
constexpr bool FANCY_LOGGING = true;

// Floating Point Compare Epsilon
constexpr float EPSILON = 0.001;
} // namespace Config
} // namespace ML::Config