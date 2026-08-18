#pragma once

#include "qwen3asr_win_export.h"
#include "gguf_loader.h"

#include <vector>

namespace qwen3_asr {

struct audio_encoder_state {
    ggml_backend_t backend_cpu = nullptr;
    ggml_backend_t backend_gpu = nullptr;
    ggml_backend_sched_t sched = nullptr;
    
    std::vector<uint8_t> compute_meta;
    
    ggml_tensor * embd_conv = nullptr;
    ggml_tensor * embd_enc = nullptr;
};

class AudioEncoder {
public:
    explicit AudioEncoder(asr_backend_preference preference = asr_backend_preference::cpu);
    ~AudioEncoder();
    
    void set_backend_preference(asr_backend_preference preference);
    bool load_model(const std::string & model_path);
    void set_n_threads(int n_threads);
    
    bool encode(const float * mel_data, int n_mel, int n_frames, 
                std::vector<float> & output);
    
    bool encode_conv_only(const float * mel_data, int n_mel, int n_frames,
                          std::vector<float> & output);
    
    // Encode without chunking (for testing/debugging)
    bool encode_no_chunk(const float * mel_data, int n_mel, int n_frames,
                         std::vector<float> & output);
    
    [[nodiscard]] const audio_encoder_hparams & get_hparams() const { return model_.hparams; }
    [[nodiscard]] const text_decoder_hparams & get_text_hparams() const { return model_.text_hparams; }
    
    [[nodiscard]] const std::string & get_error() const { return error_msg_; }
    [[nodiscard]] const std::string & get_backend_name() const { return backend_name_; }
    [[nodiscard]] bool is_gpu_backend() const { return asr_backend_is_cuda(state_.backend_gpu); }
    [[nodiscard]] bool weights_on_gpu() const { return asr_buffer_is_cuda(model_.buffer); }
    bool get_backend_memory(size_t * free_bytes, size_t * total_bytes) const;
    
private:
    ggml_cgraph * build_graph_conv(int n_frames);
    ggml_cgraph * build_graph_encoder(int n_ctx);
    
    bool compute_graph(ggml_cgraph * graph);
    
    audio_encoder_model model_;
    audio_encoder_state state_;
    asr_backend_preference backend_preference_ = asr_backend_preference::cpu;
    std::string backend_name_;
    std::string error_msg_;
    
    int n_threads_ = 4;
};

} // namespace qwen3_asr
