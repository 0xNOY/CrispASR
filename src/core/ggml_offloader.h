#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <string>
#include <vector>
#include <unordered_map>
#include <cstdint>

struct ggml_offload_buffer_info {
    ggml_context* ctx = nullptr;
    ggml_backend_buffer_type_t buft = nullptr;
    ggml_backend_buffer_t* p_buf = nullptr;
};

class ggml_offloader {
public:
    ggml_offloader() = default;
    ~ggml_offloader() = default;

    // Register a tensor to track
    void register_tensor(const std::string& name, ggml_tensor* tensor);

    // Register a buffer allocated for a context using a specific buffer type
    void register_buffer(ggml_context* ctx, ggml_backend_buffer_type_t buft, ggml_backend_buffer_t* p_buf);

    // Sleep (offload VRAM weights to CPU RAM and free VRAM buffers)
    bool sleep();

    // Wake up (reallocate VRAM buffers and restore weights from CPU RAM)
    bool wake_up();

    bool is_asleep() const { return is_sleeping; }

    // Get total size of offloaded data in bytes
    size_t get_offloaded_size() const;

private:
    std::vector<ggml_offload_buffer_info> buffer_infos;
    std::unordered_map<std::string, std::vector<uint8_t>> offloaded_weights;
    std::unordered_map<std::string, ggml_tensor*> tensors;
    bool is_sleeping = false;
};
