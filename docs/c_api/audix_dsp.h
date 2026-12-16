#ifndef AUDIX_DSP_H
#define AUDIX_DSP_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) || defined(__CYGWIN__)
  #ifdef AUDIX_DSP_EXPORTS
    #define AUDIX_DSP_API __declspec(dllexport)
  #else
    #define AUDIX_DSP_API __declspec(dllimport)
  #endif
#elif defined(__GNUC__) || defined(__clang__)
  #define AUDIX_DSP_API __attribute__((visibility("default")))
#else
  #define AUDIX_DSP_API
#endif

#define AUDIX_DSP_ABI_VERSION 1

AUDIX_DSP_API int32_t audix_dsp_abi_version(void);

AUDIX_DSP_API void audix_agc_process(
    const float* input,
    float* output,
    float* rms_squared,
    float* gain,
    int32_t frames,
    int32_t channels,
    float target,
    float max_gain,
    float attack,
    float release,
    float freeze_floor,
    float rms_coeff
);

AUDIX_DSP_API void audix_compressor_process(
    const float* input,
    float* output,
    float* rms_squared,
    float* gain,
    int32_t frames,
    int32_t channels,
    float threshold_db,
    float attack,
    float release,
    float compression_slope,
    float knee_half,
    float makeup_gain,
    float rms_response,
    float knee_width
);

AUDIX_DSP_API void audix_deesser_process(
    const float* input,
    float* output,
    float* z1,
    float* z2,
    float* band_power,
    float* gain,
    int32_t frames,
    int32_t channels,
    float b0,
    float b2,
    float a1,
    float a2,
    float threshold,
    float ratio_exponent,
    float attack,
    float release,
    float env_coeff
);

AUDIX_DSP_API void audix_highpass_process(
    const float* input,
    float* output,
    float* z1,
    float* z2,
    int32_t frames,
    int32_t channels,
    float b0,
    float b1,
    float b2,
    float a1,
    float a2
);

AUDIX_DSP_API void audix_limiter_process(
    const float* input,
    float* output,
    float* gain,
    int32_t frames,
    int32_t channels,
    float threshold,
    float release
);

AUDIX_DSP_API void audix_noise_gate_process(
    const float* input,
    float* output,
    float* gain,
    int32_t* hold,
    float* rms_squared,
    int32_t frames,
    int32_t channels,
    float threshold,
    float floor_gain,
    float attack,
    float release,
    int32_t hold_samples,
    float rms_coeff
);

AUDIX_DSP_API void audix_transient_removal_process(
    const float* input,
    float* output,
    float* rms_squared,
    float* gain,
    int32_t frames,
    int32_t channels,
    float attack,
    float release,
    float rms_response,
    float minimum_gain,
    float threshold_ratio
);

#ifdef __cplusplus
}
#endif

#endif /* AUDIX_DSP_H */
