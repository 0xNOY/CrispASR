#pragma once

/// @brief Lightweight C-style virtual interface for offloading backend contexts.
/// Decouples offloader implementations from memory layout and struct inheritance.
struct ca_offload_interface {
    void* context = nullptr;                      ///< Pointer to the backend context cookie
    bool (*sleep)(void* context) = nullptr;       ///< Function pointer to trigger sleep
    bool (*wake_up)(void* context) = nullptr;     ///< Function pointer to trigger wake_up
    bool (*is_sleeping)(void* context) = nullptr; ///< Function pointer to check sleep state
};
