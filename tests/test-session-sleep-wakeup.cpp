// test-session-sleep-wakeup.cpp — unit tests for the Sleep/Wake Up APIs
// added in implementation of the VRAM-to-RAM offloader feature.
//
// Strategy: call sleep, wake_up, and is_sleeping APIs with null handles
// and verify the null-guard paths return appropriate errors. No model is
// loaded.
//
// Coverage: session-level and context-level sleep/wake_up/is_sleeping APIs.

#include <catch2/catch_test_macros.hpp>

#include "crispasr.h"
#include "crispasr_session.h"
#include <vector>
#include <cstdio>
#include <string>

TEST_CASE("session sleep/wake_up: null-handle tests", "[unit][sleep]") {
    REQUIRE(crispasr_session_sleep(nullptr) == -1);
    REQUIRE(crispasr_session_wake_up(nullptr) == -1);
}

TEST_CASE("whisper sleep/wake_up: null-handle tests", "[unit][sleep]") {
    REQUIRE(whisper_sleep(nullptr) == -1);
    REQUIRE(whisper_wake_up(nullptr) == -1);
    REQUIRE(whisper_is_sleeping(nullptr) == false);
}

TEST_CASE("whisper sleep/wake_up: live model integration test", "[sleep][.live]") {
    // Path resolved dynamically via environment variable
    const char* model_path_env = std::getenv("CRISPASR_MODEL_WHISPER");
    std::string model_path = model_path_env ? model_path_env : "";
    if (!model_path.empty()) {
        if (std::FILE* f = std::fopen(model_path.c_str(), "r")) {
            std::fclose(f);

            whisper_context_params cparams = whisper_context_default_params();
            cparams.use_gpu = true; // Use GPU to test offloading benefit

            struct whisper_context* ctx = whisper_init_from_file_with_params(model_path.c_str(), cparams);
            REQUIRE(ctx != nullptr);

            // 1. Freshly loaded model should not be asleep
            REQUIRE(whisper_is_sleeping(ctx) == false);

            // 2. Put model to sleep (frees VRAM)
            REQUIRE(whisper_sleep(ctx) == 0);
            REQUIRE(whisper_is_sleeping(ctx) == true);

            // 3. Manually wake it up
            REQUIRE(whisper_wake_up(ctx) == 0);
            REQUIRE(whisper_is_sleeping(ctx) == false);

            // 4. Test automatic wake-up during inference
            REQUIRE(whisper_sleep(ctx) == 0);
            REQUIRE(whisper_is_sleeping(ctx) == true);

            // Run inference on 1 second of silence
            std::vector<float> pcm(16000, 0.0f);
            whisper_full_params wparams = whisper_full_default_params(CRISPASR_SAMPLING_GREEDY);

            int ret = whisper_full(ctx, wparams, pcm.data(), pcm.size());
            REQUIRE(ret == 0);

            // The model should be automatically awake after inference runs
            REQUIRE(whisper_is_sleeping(ctx) == false);

            whisper_free(ctx);
        } else {
            // Skip test silently if model is not available
            SUCCEED("Skipping live integration test (model not found at " + model_path + ")");
        }
    } else {
        SUCCEED("Skipping live integration test (CRISPASR_MODEL_WHISPER is not set)");
    }
}
