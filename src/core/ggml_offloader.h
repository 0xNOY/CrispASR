#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <string>
#include <vector>
#include <unordered_map>
#include <cstdint>

/// @brief Struct holding backend buffer allocation info for offloader.
struct ggml_offload_buffer_info {
    ggml_context* ctx = nullptr;               ///< GGML context representing the tensors
    ggml_backend_buffer_type_t buft = nullptr; ///< Backend buffer type for reallocation
    ggml_backend_buffer_t* p_buf = nullptr;    ///< Pointer to parent's buffer variable to update in-place
};

/// @brief Utility class to offload/restore GGML backend weights to/from system memory.
class ggml_offloader {
public:
    ggml_offloader() = default;
    ~ggml_offloader() = default;

    /// @brief Registers a tensor to be tracked by the offloader.
    /// @param name The unique name of the tensor.
    /// @param tensor The GGML tensor pointer.
    void register_tensor(const std::string& name, ggml_tensor* tensor);

    /// @brief Registers a backend buffer to be tracked by the offloader.
    /// @param ctx The GGML context holding the tensors.
    /// @param buft The type of the buffer.
    /// @param p_buf Pointer to the parent's buffer handle which is modified during sleep/wake_up.
    void register_buffer(ggml_context* ctx, ggml_backend_buffer_type_t buft, ggml_backend_buffer_t* p_buf);

    /// @brief Offloads VRAM weight tensors to CPU RAM and frees the tracked VRAM buffers.
    /// @return True on success, false otherwise.
    bool sleep();

    /// @brief Reallocates VRAM buffers and restores weights from CPU RAM.
    /// @return True on success, false otherwise.
    bool wake_up();

    /// @brief Checks if the offloader is currently in sleep mode.
    /// @return True if asleep, false otherwise.
    bool is_asleep() const { return is_sleeping; }

    /// @brief Gets the total size of currently offloaded data in bytes.
    /// @return Size in bytes.
    size_t get_offloaded_size() const;

private:
    std::vector<ggml_offload_buffer_info> buffer_infos;
    std::unordered_map<std::string, std::vector<uint8_t>> offloaded_weights;
    std::unordered_map<std::string, ggml_tensor*> tensors;
    bool is_sleeping = false;
};

/// @brief Registers all tensors within a ggml_context to the offloader.
void ggml_offloader_register_all_tensors(ggml_offloader& offloader, ggml_context* ctx);
