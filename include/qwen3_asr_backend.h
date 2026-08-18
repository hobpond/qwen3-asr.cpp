#pragma once

#include <cstdint>

namespace qwen3_asr {

// ASR deliberately has no implicit GPU fallback.  The JNI layer passes one of
// these values when constructing Qwen3ASR, and load_model() fails if the
// requested CUDA device cannot be initialized.
enum class asr_backend_preference : int32_t {
    cpu = 1,
    cuda = 2,
};

} // namespace qwen3_asr
