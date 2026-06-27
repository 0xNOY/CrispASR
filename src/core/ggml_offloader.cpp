#include "ggml_offloader.h"
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <vector>

// File-local static logging functions to avoid polluting global macro namespace
static void offload_log_info(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    fprintf(stderr, "[INFO] ");
    vfprintf(stderr, fmt, args);
    va_end(args);
}

static void offload_log_error(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    fprintf(stderr, "[ERROR] ");
    vfprintf(stderr, fmt, args);
    va_end(args);
}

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

    offload_log_info("%s: Offloading weights to system RAM...\n", __func__);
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
                // Reset tensor data pointers associated with this buffer so they can be re-allocated during wake_up
                for (auto& pair : tensors) {
                    ggml_tensor* tensor = pair.second;
                    if (tensor && tensor->buffer == *info.p_buf) {
                        tensor->data = nullptr;
                        tensor->buffer = nullptr;
                    }
                }
                ggml_backend_buffer_free(*info.p_buf);
                *info.p_buf = nullptr; // Update the parent pointer to prevent double-free
                freed_buffers++;
            }
        }
    }

    is_sleeping = true;
    offload_log_info("%s: Sleep complete. Offloaded %.2f MB across %zu tensors. Freed %zu VRAM buffers.\n", __func__,
                     total_bytes / (1024.0 * 1024.0), offloaded_weights.size(), freed_buffers);

    return true;
}

bool ggml_offloader::wake_up() {
    if (!is_sleeping) {
        return true; // Already awake
    }

    offload_log_info("%s: Restoring weights from system RAM to VRAM...\n", __func__);

    // 1. Reallocate backend buffers
    size_t reallocated_buffers = 0;
    std::vector<size_t> reallocated_indices;
    for (size_t i = 0; i < buffer_infos.size(); ++i) {
        auto& info = buffer_infos[i];
        if (info.p_buf && *info.p_buf == nullptr) {
            ggml_backend_buffer_t new_buf = ggml_backend_alloc_ctx_tensors_from_buft(info.ctx, info.buft);
            if (!new_buf) {
                offload_log_error("%s: Failed to reallocate backend buffer!\n", __func__);
                // Rollback: free all buffers that were successfully allocated in this attempt
                for (size_t idx : reallocated_indices) {
                    auto& roll_info = buffer_infos[idx];
                    if (roll_info.p_buf && *roll_info.p_buf) {
                        ggml_backend_buffer_free(*roll_info.p_buf);
                        *roll_info.p_buf = nullptr;
                    }
                }
                return false;
            }
            *info.p_buf = new_buf;
            reallocated_indices.push_back(i);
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
                offload_log_error("%s: Size mismatch for tensor %s during wake up!\n", __func__, name.c_str());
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

    offload_log_info("%s: Wake up complete. Restored %.2f MB. Reallocated %zu buffers.\n", __func__,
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

void ggml_offloader_register_all_tensors(ggml_offloader& offloader, ggml_context* ctx) {
    if (!ctx) {
        return;
    }
    for (struct ggml_tensor* t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (t->name[0] != '\0') {
            offloader.register_tensor(t->name, t);
        }
    }
}
