#include "ggml_offloader.h"
#include <cstdio>
#include <cstring>

// Macros for logging matching CrispASR conventions
#ifndef CRISPASR_LOG_INFO
#define CRISPASR_LOG_INFO(fmt, ...) fprintf(stderr, "[INFO] " fmt, ##__VA_ARGS__)
#endif
#ifndef CRISPASR_LOG_ERROR
#define CRISPASR_LOG_ERROR(fmt, ...) fprintf(stderr, "[ERROR] " fmt, ##__VA_ARGS__)
#endif

void ggml_offloader::register_tensor(const std::string& name, ggml_tensor* tensor) {
    if (tensor) {
        tensors[name] = tensor;
    }
}

void ggml_offloader::register_buffer(ggml_context* ctx, ggml_backend_buffer_type_t buft, ggml_backend_buffer_t* p_buf) {
    if (ctx && buft && p_buf) {
        buffer_infos.push_back({ctx, buft, p_buf});
    }
}

bool ggml_offloader::sleep() {
    if (is_sleeping) {
        return true; // Already asleep
    }

    CRISPASR_LOG_INFO("%s: Offloading weights to system RAM...\n", __func__);
    size_t total_bytes = 0;

    // 1. Copy device tensor data to host (system RAM)
    for (auto& pair : tensors) {
        const std::string& name = pair.first;
        ggml_tensor* tensor = pair.second;

        if (!tensor || !tensor->buffer) {
            continue;
        }

        // No need to offload if the buffer is already on host (CPU)
        if (ggml_backend_buffer_is_host(tensor->buffer)) {
            continue;
        }

        size_t nbytes = ggml_nbytes(tensor);
        std::vector<uint8_t> weight_data(nbytes);

        // Read from device
        ggml_backend_tensor_get(tensor, weight_data.data(), 0, nbytes);
        offloaded_weights[name] = std::move(weight_data);
        total_bytes += nbytes;
    }

    // 2. Free VRAM backend buffers
    size_t freed_buffers = 0;
    for (auto& info : buffer_infos) {
        if (info.p_buf && *info.p_buf) {
            // Free only if it is a device buffer
            if (!ggml_backend_buffer_is_host(*info.p_buf)) {
                ggml_backend_buffer_free(*info.p_buf);
                *info.p_buf = nullptr; // Update the parent pointer to prevent double-free
                freed_buffers++;
            }
        }
    }

    is_sleeping = true;
    CRISPASR_LOG_INFO("%s: Sleep complete. Offloaded %.2f MB across %zu tensors. Freed %zu VRAM buffers.\n", __func__,
                      total_bytes / (1024.0 * 1024.0), offloaded_weights.size(), freed_buffers);

    return true;
}

bool ggml_offloader::wake_up() {
    if (!is_sleeping) {
        return true; // Already awake
    }

    CRISPASR_LOG_INFO("%s: Restoring weights from system RAM to VRAM...\n", __func__);

    // 1. Reallocate backend buffers
    size_t reallocated_buffers = 0;
    for (auto& info : buffer_infos) {
        if (info.p_buf && *info.p_buf == nullptr) {
            ggml_backend_buffer_t new_buf = ggml_backend_alloc_ctx_tensors_from_buft(info.ctx, info.buft);
            if (!new_buf) {
                CRISPASR_LOG_ERROR("%s: Failed to reallocate backend buffer!\n", __func__);
                return false;
            }
            *info.p_buf = new_buf;
            reallocated_buffers++;
        }
    }

    // 2. Restore tensor data
    size_t restored_bytes = 0;
    for (auto& pair : tensors) {
        const std::string& name = pair.first;
        ggml_tensor* tensor = pair.second;

        if (!tensor) {
            continue;
        }

        auto it = offloaded_weights.find(name);
        if (it != offloaded_weights.end()) {
            const std::vector<uint8_t>& weight_data = it->second;
            size_t nbytes = ggml_nbytes(tensor);

            if (weight_data.size() != nbytes) {
                CRISPASR_LOG_ERROR("%s: Size mismatch for tensor %s during wake up!\n", __func__, name.c_str());
                return false;
            }

            // Write to device
            ggml_backend_tensor_set(tensor, weight_data.data(), 0, nbytes);
            restored_bytes += nbytes;
        }
    }

    // 3. Clear host copy to free RAM
    offloaded_weights.clear();
    is_sleeping = false;

    CRISPASR_LOG_INFO("%s: Wake up complete. Restored %.2f MB. Reallocated %zu buffers.\n", __func__,
                      restored_bytes / (1024.0 * 1024.0), reallocated_buffers);

    return true;
}

size_t ggml_offloader::get_offloaded_size() const {
    size_t total = 0;
    for (auto& pair : offloaded_weights) {
        total += pair.second.size();
    }
    return total;
}
