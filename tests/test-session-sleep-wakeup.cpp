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
#include "cohere.h"
#include <vector>
#include <cstdio>
#include <string>
#include <chrono>

TEST_CASE("session sleep/wake_up: null-handle tests", "[unit][sleep]") {
    REQUIRE(crispasr_session_sleep(nullptr) == -1);
    REQUIRE(crispasr_session_wake_up(nullptr) == -1);
}

TEST_CASE("whisper sleep/wake_up: null-handle tests", "[unit][sleep]") {
    REQUIRE(whisper_sleep(nullptr) == -1);
    REQUIRE(whisper_wake_up(nullptr) == -1);
    REQUIRE(whisper_is_sleeping(nullptr) == false);
}

TEST_CASE("cohere sleep/wake_up: null-handle tests", "[unit][sleep]") {
    REQUIRE(cohere_sleep(nullptr) == -1);
    REQUIRE(cohere_wake_up(nullptr) == -1);
    REQUIRE(cohere_is_sleeping(nullptr) == false);
}

TEST_CASE("whisper sleep/wake_up: live model integration test", "[sleep][.live]") {
    // Path resolved dynamically via environment variable
    const char* model_path_env = std::getenv("CRISPASR_MODEL_WHISPER");
    std::string model_path = model_path_env ? model_path_env : "";
    if (model_path.empty()) {
        SKIP("CRISPASR_MODEL_WHISPER not set");
        return;
    }

    whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = true; // Use GPU to test offloading benefit

    struct whisper_context* ctx = whisper_init_from_file_with_params(model_path.c_str(), cparams);
    REQUIRE(ctx != nullptr); // Fails the test if the file is missing or corrupted

    // 1. Freshly loaded model should not be asleep
    REQUIRE(whisper_is_sleeping(ctx) == false);

    // 2. Put model to sleep (frees VRAM)
    auto t_sleep_start = std::chrono::high_resolution_clock::now();
    REQUIRE(whisper_sleep(ctx) == 0);
    auto t_sleep_end = std::chrono::high_resolution_clock::now();
    double sleep_ms = std::chrono::duration<double, std::milli>(t_sleep_end - t_sleep_start).count();

    REQUIRE(whisper_is_sleeping(ctx) == true);
    printf("\n[MEASUREMENT] Whisper sleep (offload) took %.2f ms\n", sleep_ms);

    // 3. Manually wake it up
    auto t_wake_start = std::chrono::high_resolution_clock::now();
    REQUIRE(whisper_wake_up(ctx) == 0);
    auto t_wake_end = std::chrono::high_resolution_clock::now();
    double wake_ms = std::chrono::duration<double, std::milli>(t_wake_end - t_wake_start).count();

    REQUIRE(whisper_is_sleeping(ctx) == false);
    printf("[MEASUREMENT] Whisper wake_up (onload) took %.2f ms\n", wake_ms);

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
}

TEST_CASE("cohere sleep/wake_up: live model integration test", "[sleep][.live]") {
    // Path resolved dynamically via environment variable
    const char* model_path_env = std::getenv("CRISPASR_MODEL_COHERE");
    std::string model_path = model_path_env ? model_path_env : "";
    if (model_path.empty()) {
        SKIP("CRISPASR_MODEL_COHERE not set");
        return;
    }

    struct cohere_context_params cparams = cohere_context_default_params();
    cparams.use_gpu = true; // Use GPU to test offloading benefit

    struct cohere_context* ctx = cohere_init_from_file(model_path.c_str(), cparams);
    REQUIRE(ctx != nullptr);

    // 1. Freshly loaded model should not be asleep
    REQUIRE(cohere_is_sleeping(ctx) == false);

    // 2. Put model to sleep (frees VRAM)
    auto t_sleep_start = std::chrono::high_resolution_clock::now();
    REQUIRE(cohere_sleep(ctx) == 0);
    auto t_sleep_end = std::chrono::high_resolution_clock::now();
    double sleep_ms = std::chrono::duration<double, std::milli>(t_sleep_end - t_sleep_start).count();

    REQUIRE(cohere_is_sleeping(ctx) == true);
    printf("\n[MEASUREMENT] Cohere sleep (offload) took %.2f ms\n", sleep_ms);

    // 3. Manually wake it up
    auto t_wake_start = std::chrono::high_resolution_clock::now();
    REQUIRE(cohere_wake_up(ctx) == 0);
    auto t_wake_end = std::chrono::high_resolution_clock::now();
    double wake_ms = std::chrono::duration<double, std::milli>(t_wake_end - t_wake_start).count();

    REQUIRE(cohere_is_sleeping(ctx) == false);
    printf("[MEASUREMENT] Cohere wake_up (onload) took %.2f ms\n", wake_ms);

    // 4. Test automatic wake-up during inference
    REQUIRE(cohere_sleep(ctx) == 0);
    REQUIRE(cohere_is_sleeping(ctx) == true);

    // Run inference on 1 second of silence
    std::vector<float> pcm(16000, 0.0f);
    char* text = cohere_transcribe(ctx, pcm.data(), pcm.size(), "en");
    if (text) {
        printf("[MEASUREMENT] Transcribed text: %s\n", text);
        free(text);
    }

    // The model should be automatically awake after inference runs
    REQUIRE(cohere_is_sleeping(ctx) == false);

    cohere_free(ctx);
}
