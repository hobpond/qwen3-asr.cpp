#include "gguf_loader.h"

#include <cstdio>
#include <cstring>
#include <cctype>
#include <fstream>
#include <string>
#include <ggml-impl.h>

namespace qwen3_asr {

namespace {

bool device_name_contains_cuda(const char * name) {
    if (!name) return false;
    for (const char * cursor = name; *cursor != '\0'; ++cursor) {
        if (cursor[1] == '\0' || cursor[2] == '\0' || cursor[3] == '\0') break;
        if (std::toupper(static_cast<unsigned char>(cursor[0])) == 'C' &&
            std::toupper(static_cast<unsigned char>(cursor[1])) == 'U' &&
            std::toupper(static_cast<unsigned char>(cursor[2])) == 'D' &&
            std::toupper(static_cast<unsigned char>(cursor[3])) == 'A') {
            return true;
        }
    }
    return false;
}

ggml_backend_dev_t get_asr_backend_device(asr_backend_preference preference,
                                          std::string & error_msg,
                                          const char * component_name) {
    const char * component = component_name ? component_name : "component";
    ggml_backend_dev_t device = nullptr;

    switch (preference) {
        case asr_backend_preference::cpu:
            device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (!device) {
                error_msg = "CPU backend could not be initialized for " + std::string(component);
            }
            return device;
        case asr_backend_preference::cuda:
            device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
            if (!device) {
                error_msg = "CUDA backend was requested but no GPU device is available for " +
                    std::string(component);
                return nullptr;
            }
            if (!device_name_contains_cuda(ggml_backend_dev_name(device))) {
                error_msg = "CUDA backend was requested but the selected GPU device is '" +
                    std::string(ggml_backend_dev_name(device) ? ggml_backend_dev_name(device) : "unknown") +
                    "' for " + std::string(component);
                return nullptr;
            }
            return device;
    }

    error_msg = "Unknown ASR backend preference for " + std::string(component);
    return nullptr;
}

} // namespace

GGUFLoader::GGUFLoader(asr_backend_preference preference)
    : backend_preference_(preference) {
}

GGUFLoader::~GGUFLoader() = default;

const char * asr_backend_preference_name(asr_backend_preference preference) {
    switch (preference) {
        case asr_backend_preference::cpu: return "CPU";
        case asr_backend_preference::cuda: return "CUDA";
    }
    return "unknown";
}

bool init_asr_backend(asr_backend_preference preference, ggml_backend_t & backend,
                      std::string & error_msg, const char * component_name) {
    backend = nullptr;
    error_msg.clear();

    ggml_backend_dev_t device = get_asr_backend_device(preference, error_msg, component_name);
    if (!device) return false;

    backend = ggml_backend_dev_init(device, nullptr);
    if (!backend) {
        const char * name = ggml_backend_dev_name(device);
        if (preference == asr_backend_preference::cuda) {
            error_msg = "CUDA backend was requested but could not be initialized for " +
                std::string(component_name ? component_name : "component") +
                " (device=" + (name ? name : "unknown") + ")";
        } else {
            error_msg = "CPU backend could not be initialized for " +
                std::string(component_name ? component_name : "component");
        }
        return false;
    }

    ggml_backend_dev_t actual_device = ggml_backend_get_device(backend);
    if (!actual_device ||
        (preference == asr_backend_preference::cuda &&
         !device_name_contains_cuda(ggml_backend_dev_name(actual_device)))) {
        if (preference == asr_backend_preference::cuda) {
            error_msg = "CUDA backend was requested but initialization returned a non-CUDA device for " +
                std::string(component_name ? component_name : "component");
        } else {
            error_msg = "CPU backend initialization returned no device for " +
                std::string(component_name ? component_name : "component");
        }
        ggml_backend_free(backend);
        backend = nullptr;
        return false;
    }

    return true;
}

bool asr_backend_is_cuda(ggml_backend_t backend) {
    if (!backend) return false;
    ggml_backend_dev_t device = ggml_backend_get_device(backend);
    return device && device_name_contains_cuda(ggml_backend_dev_name(device));
}

bool asr_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    if (!buffer) return false;
    ggml_backend_buffer_type_t type = ggml_backend_buffer_get_type(buffer);
    ggml_backend_dev_t device = type ? ggml_backend_buft_get_device(type) : nullptr;
    return device && device_name_contains_cuda(ggml_backend_dev_name(device));
}

bool get_asr_backend_memory(ggml_backend_t backend, size_t * free_bytes, size_t * total_bytes) {
    if (!free_bytes || !total_bytes || !backend) return false;
    ggml_backend_dev_t device = ggml_backend_get_device(backend);
    if (!device) return false;
    ggml_backend_dev_memory(device, free_bytes, total_bytes);
    return *total_bytes > 0;
}

bool GGUFLoader::load(const std::string & path, audio_encoder_model & model) {
    ggml_context * meta_ctx = nullptr;
    gguf_init_params params = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ &meta_ctx,
    };
    
    gguf_context * ctx = gguf_init_from_file(path.c_str(), params);
    if (!ctx) {
        error_msg_ = "Failed to open GGUF file: " + path;
        return false;
    }
    if (!parse_hparams(ctx, model) || !create_tensors(ctx, model) || !load_tensor_data(path, ctx, model)) {
        free_model(model);
        gguf_free(ctx);
        if (meta_ctx) ggml_free(meta_ctx);
        return false;
    }
    gguf_free(ctx);
    if (meta_ctx) ggml_free(meta_ctx);
    return true;
}

bool GGUFLoader::parse_hparams(gguf_context * ctx, audio_encoder_model & model) {
    // These keys are emitted by the converter used by this in-process ASR
    // implementation.  Falling back to guessed dimensions can construct an
    // invalid GGML graph and turn a bad model into a process-level crash.
    const char * required_keys[] = {
        "qwen3-asr.audio.encoder.layer_count",
        "qwen3-asr.audio.encoder.embedding_length",
        "qwen3-asr.audio.encoder.attention.head_count",
        "qwen3-asr.audio.encoder.feed_forward_length",
        "qwen3-asr.audio.conv_channels",
        "qwen3-asr.audio.num_mel_bins",
        "qwen3-asr.embedding_length",
        "qwen3-asr.block_count",
        "qwen3-asr.attention.head_count",
        "qwen3-asr.attention.head_count_kv",
        "qwen3-asr.feed_forward_length"
    };
    for (const char * key : required_keys) {
        if (gguf_find_key(ctx, key) < 0) {
            error_msg_ = "Unsupported Qwen3-ASR GGUF: missing required metadata key '" +
                std::string(key) + "'. Use a model converted with the bundled Qwen3-ASR converter.";
            GGML_LOG_ERROR("GGUFLoader::parse_hparams(): %s\n", error_msg_.c_str());
            return false;
        }
    }

    auto get_u32 = [&](const char * key, int32_t default_val) -> int32_t {
        int64_t idx = gguf_find_key(ctx, key);
        if (idx < 0) {
            GGML_LOG_WARN("GGUFLoader::parse_hparams(): Failed to find key '%s', using default value %d\n", key, default_val);
            return default_val;
        }
        return (int32_t)gguf_get_val_u32(ctx, idx);
    };
    
    auto get_f32 = [&](const char * key, float default_val) -> float {
        int64_t idx = gguf_find_key(ctx, key);
        if (idx < 0) {
            GGML_LOG_WARN("GGUFLoader::parse_hparams(): Failed to find key '%s', using default value %f\n", key, default_val);
            return default_val;
        }
        return gguf_get_val_f32(ctx, idx);
    };
    
    auto & hp = model.hparams;
    hp.n_encoder_layers     = get_u32("qwen3-asr.audio.encoder.layer_count", 18);
    hp.d_model              = get_u32("qwen3-asr.audio.encoder.embedding_length", 896);
    hp.n_attention_heads    = get_u32("qwen3-asr.audio.encoder.attention.head_count", 14);
    hp.ffn_dim              = get_u32("qwen3-asr.audio.encoder.feed_forward_length", 3584);
    hp.conv_channels        = get_u32("qwen3-asr.audio.conv_channels", 480);
    hp.conv_out_dim         = get_u32("qwen3-asr.audio.encoder.embedding_length", 896);
    hp.n_mel_bins           = get_u32("qwen3-asr.audio.num_mel_bins", 128);
    hp.n_window_infer       = 800;      // Default value from Qwen3-ASR, hardcoded directly
    hp.layer_norm_eps       = get_f32("qwen3-asr.attention.layer_norm_rms_epsilon", 1e-5f);
    
    auto & thp = model.text_hparams;
    thp.hidden_size         = get_u32("qwen3-asr.embedding_length", 1024);
    thp.n_decoder_layers    = get_u32("qwen3-asr.block_count", 28);
    thp.n_attention_heads   = get_u32("qwen3-asr.attention.head_count", 16);
    thp.n_key_value_heads   = get_u32("qwen3-asr.attention.head_count_kv", 8);
    thp.intermediate_size   = get_u32("qwen3-asr.feed_forward_length", 6144);
    thp.rms_norm_eps        = get_f32("qwen3-asr.attention.layer_norm_rms_epsilon", 1e-6f);
    
    return true;
}

bool GGUFLoader::create_tensors(gguf_context * ctx, audio_encoder_model & model) {
    const int64_t n_tensors = gguf_get_n_tensors(ctx);
    
    const size_t ctx_size = n_tensors * ggml_tensor_overhead();
    ggml_init_params params = {
        /*.mem_size   =*/ ctx_size,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    
    model.ctx = ggml_init(params);
    if (!model.ctx) {
        error_msg_ = "Failed to create GGML context";
        return false;
    }
    
    model.layers.resize(model.hparams.n_encoder_layers);
    
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx, i);
        ggml_type type = gguf_get_tensor_type(ctx, i);
        
        int64_t ne[GGML_MAX_DIMS] = {1, 1, 1, 1};
        int n_dims = 0;
        
        size_t offset = gguf_get_tensor_offset(ctx, i);
        size_t size = gguf_get_tensor_size(ctx, i);
        
        (void)offset;
        
        size_t type_size = ggml_type_size(type);
        size_t blck_size = ggml_blck_size(type);
        
        int64_t total_elements = 1;
        
        if (type_size > 0 && blck_size > 0) {
            total_elements = (size * blck_size) / type_size;
        }
        
        if (strstr(name, "encoder.conv1.weight")) {
            ne[0] = 3; ne[1] = 3; ne[2] = 1; ne[3] = model.hparams.conv_channels;
            n_dims = 4;
        } else if (strstr(name, "encoder.conv2.weight") || strstr(name, "encoder.conv3.weight")) {
            ne[0] = 3; ne[1] = 3; ne[2] = model.hparams.conv_channels; ne[3] = model.hparams.conv_channels;
            n_dims = 4;
        } else if ((strstr(name, "encoder.conv1.bias") || strstr(name, "encoder.conv2.bias") || 
                    strstr(name, "encoder.conv3.bias"))) {
            ne[0] = model.hparams.conv_channels;
            n_dims = 1;
        } else if (strstr(name, "encoder.conv_out.weight")) {
            ne[0] = model.hparams.conv_channels * 16;
            ne[1] = model.hparams.d_model;
            n_dims = 2;
        } else if (strstr(name, "attn_q.weight") || strstr(name, "attn_k.weight") || 
                   strstr(name, "attn_v.weight") || strstr(name, "attn_out.weight")) {
            ne[0] = model.hparams.d_model;
            ne[1] = model.hparams.d_model;
            n_dims = 2;
        } else if (strstr(name, "attn_q.bias") || strstr(name, "attn_k.bias") || 
                   strstr(name, "attn_v.bias") || strstr(name, "attn_out.bias") ||
                   strstr(name, "attn_norm.weight") || strstr(name, "attn_norm.bias")) {
            ne[0] = model.hparams.d_model;
            n_dims = 1;
        } else if (strstr(name, "ffn_up.weight")) {
            ne[0] = model.hparams.d_model;
            ne[1] = model.hparams.ffn_dim;
            n_dims = 2;
        } else if (strstr(name, "ffn_down.weight")) {
            ne[0] = model.hparams.ffn_dim;
            ne[1] = model.hparams.d_model;
            n_dims = 2;
        } else if (strstr(name, "ffn_up.bias")) {
            ne[0] = model.hparams.ffn_dim;
            n_dims = 1;
        } else if (strstr(name, "ffn_down.bias") || strstr(name, "ffn_norm.weight") || 
                   strstr(name, "ffn_norm.bias")) {
            ne[0] = model.hparams.d_model;
            n_dims = 1;
        } else if (strstr(name, "ln_post.weight") || strstr(name, "ln_post.bias")) {
            ne[0] = model.hparams.d_model;
            n_dims = 1;
        } else if (strstr(name, "encoder.proj1.weight")) {
            ne[0] = model.hparams.d_model;
            ne[1] = model.hparams.d_model;
            n_dims = 2;
        } else if (strstr(name, "encoder.proj1.bias")) {
            ne[0] = model.hparams.d_model;
            n_dims = 1;
        } else if (strstr(name, "encoder.proj2.weight")) {
            ne[0] = model.hparams.d_model;
            ne[1] = model.text_hparams.hidden_size;
            n_dims = 2;
        } else if (strstr(name, "encoder.proj2.bias")) {
            ne[0] = model.text_hparams.hidden_size;
            n_dims = 1;
        } else {
            int64_t remaining = total_elements;
            ne[0] = remaining;
            n_dims = 1;
        }
        
        ggml_tensor * tensor = ggml_new_tensor(model.ctx, type, n_dims, ne);
        if (!tensor) {
            error_msg_ = "Failed to create tensor: " + std::string(name);
            return false;
        }
        ggml_set_name(tensor, name);
        model.tensors[name] = tensor;
        
        if (strstr(name, "encoder.conv1.weight")) {
            model.conv2d1_w = tensor;
        } else if (strstr(name, "encoder.conv1.bias")) {
            model.conv2d1_b = tensor;
        } else if (strstr(name, "encoder.conv2.weight")) {
            model.conv2d2_w = tensor;
        } else if (strstr(name, "encoder.conv2.bias")) {
            model.conv2d2_b = tensor;
        } else if (strstr(name, "encoder.conv3.weight")) {
            model.conv2d3_w = tensor;
        } else if (strstr(name, "encoder.conv3.bias")) {
            model.conv2d3_b = tensor;
        } else if (strstr(name, "encoder.conv_out.weight")) {
            model.conv_out_w = tensor;
        } else if (strstr(name, "encoder.ln_post.weight")) {
            model.ln_post_w = tensor;
        } else if (strstr(name, "encoder.ln_post.bias")) {
            model.ln_post_b = tensor;
        } else if (strstr(name, "encoder.proj1.weight")) {
            model.proj1_w = tensor;
        } else if (strstr(name, "encoder.proj1.bias")) {
            model.proj1_b = tensor;
        } else if (strstr(name, "encoder.proj2.weight")) {
            model.proj2_w = tensor;
        } else if (strstr(name, "encoder.proj2.bias")) {
            model.proj2_b = tensor;
        } else if (strstr(name, "audio.encoder.blk.")) {
            int layer_idx = -1;
            if (sscanf(name, "audio.encoder.blk.%d.", &layer_idx) == 1 && 
                layer_idx >= 0 && layer_idx < model.hparams.n_encoder_layers) {
                auto & layer = model.layers[layer_idx];
                
                if (strstr(name, "attn_q.weight")) layer.attn_q_w = tensor;
                else if (strstr(name, "attn_q.bias")) layer.attn_q_b = tensor;
                else if (strstr(name, "attn_k.weight")) layer.attn_k_w = tensor;
                else if (strstr(name, "attn_k.bias")) layer.attn_k_b = tensor;
                else if (strstr(name, "attn_v.weight")) layer.attn_v_w = tensor;
                else if (strstr(name, "attn_v.bias")) layer.attn_v_b = tensor;
                else if (strstr(name, "attn_out.weight")) layer.attn_out_w = tensor;
                else if (strstr(name, "attn_out.bias")) layer.attn_out_b = tensor;
                else if (strstr(name, "attn_norm.weight")) layer.attn_norm_w = tensor;
                else if (strstr(name, "attn_norm.bias")) layer.attn_norm_b = tensor;
                else if (strstr(name, "ffn_up.weight")) layer.ffn_up_w = tensor;
                else if (strstr(name, "ffn_up.bias")) layer.ffn_up_b = tensor;
                else if (strstr(name, "ffn_down.weight")) layer.ffn_down_w = tensor;
                else if (strstr(name, "ffn_down.bias")) layer.ffn_down_b = tensor;
                else if (strstr(name, "ffn_norm.weight")) layer.ffn_norm_w = tensor;
                else if (strstr(name, "ffn_norm.bias")) layer.ffn_norm_b = tensor;
            }
        }
    }
    
    return true;
}

bool GGUFLoader::load_tensor_data(const std::string & path, gguf_context * ctx,
                                   audio_encoder_model & model) {
    if (!map_file_readonly(path, model.mmap, error_msg_)) {
        return false;
    }

    const size_t data_offset = gguf_get_data_offset(ctx);
    if (data_offset > model.mmap.size) {
        error_msg_ = "Invalid GGUF data offset in file: " + path;
        unmap_file(model.mmap);
        return false;
    }

    const size_t total_size = model.mmap.size - data_offset;
    uint8_t * data_base = static_cast<uint8_t *>(model.mmap.addr) + data_offset;
    
    const int64_t n_tensors = gguf_get_n_tensors(ctx);
    if (backend_preference_ == asr_backend_preference::cuda) {
        ggml_backend_t backend = nullptr;
        if (!init_asr_backend(backend_preference_, backend, error_msg_, "audio encoder weights")) {
            unmap_file(model.mmap);
            return false;
        }
        model.buffer = ggml_backend_alloc_ctx_tensors(model.ctx, backend);
        if (!model.buffer) {
            error_msg_ = "CUDA backend was requested but audio encoder weights could not be allocated in GPU memory";
            ggml_backend_free(backend);
            unmap_file(model.mmap);
            return false;
        }
        ggml_backend_buffer_set_usage(model.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (int64_t i = 0; i < n_tensors; ++i) {
            const char * name = gguf_get_tensor_name(ctx, i);
            size_t offset = gguf_get_tensor_offset(ctx, i);
            auto it = model.tensors.find(name);
            if (it == model.tensors.end()) continue;
            ggml_backend_tensor_set(it->second, data_base + offset, 0, ggml_nbytes(it->second));
        }
        GGML_LOG_INFO("[Qwen3ASR] audio encoder weights: CUDA VRAM buffer device=%s bytes=%zu\n",
            ggml_backend_dev_name(ggml_backend_get_device(backend)),
            ggml_backend_buffer_get_size(model.buffer));
        ggml_backend_free(backend);
        return true;
    }

    model.buffer = ggml_backend_cpu_buffer_from_ptr(data_base, total_size);
    if (!model.buffer) {
        error_msg_ = "Failed to create CPU buffer from mmap";
        unmap_file(model.mmap);
        return false;
    }
    ggml_backend_buffer_set_usage(model.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    GGML_LOG_INFO("[Qwen3ASR] audio encoder weights: CPU mmap buffer bytes=%zu\n",
        ggml_backend_buffer_get_size(model.buffer));

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx, i);
        size_t offset = gguf_get_tensor_offset(ctx, i);

        auto it = model.tensors.find(name);
        if (it == model.tensors.end()) continue;

        ggml_tensor * tensor = it->second;
        tensor->buffer = model.buffer;
        tensor->data = data_base + offset;
    }

    return true;
}

void free_model(audio_encoder_model & model) {
    if (model.buffer) {
        ggml_backend_buffer_free(model.buffer);
        model.buffer = nullptr;
    }
    if (model.ctx) {
        ggml_free(model.ctx);
        model.ctx = nullptr;
    }
    if (model.mmap.addr) {
        unmap_file(model.mmap);
    }
    model.tensors.clear();
    model.layers.clear();
}

} // namespace qwen3_asr
