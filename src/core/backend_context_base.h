#pragma once

#include "ggml_offloader.h"

/// @brief Base structure that must be placed as the FIRST member of any GGML-based backend context
/// to enable generic sleep/wake_up operations.
struct ca_backend_context_base {
    ggml_offloader offloader;
};
