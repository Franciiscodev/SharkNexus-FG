/*
 * Copyright (C) 2026 SharkSpace-HyperOS-Port
 * SPDX-License-Identifier: Apache-2.0
 *
 * NDK-safe ANativeWindow timing & BufferQueue tuning helper for stock HyperOS.
 *
 * Zero private ROM DT_NEEDED dependencies:
 *  - Producer throttling uses the official Android 17 (API 37) symbol
 *    ANativeWindow_setProducerThrottlingEnabled resolved dynamically via dlsym()
 *    from libnativewindow.so (already loaded in every EGL/Vulkan process).
 *  - Buffer count, refresh cycle duration, max buffer count, and swap interval
 *    use the stable Android ANativeWindow ABI offsets & opcodes binary-verified
 *    against both Android 12 (libgui.so) and HyperOS 4 / Android 17 (libvulkan.so):
 *      [win + 0x00] common.magic == 0x5f776e64 ('_wnd')
 *      [win + 0x04] common.version >= 0xA0 (0xC0 on arm64-v8a)
 *      [win + 0x70] setSwapInterval(ANativeWindow*, int)
 *      [win + 0x90] query(const ANativeWindow*, int what, int* value)
 *      [win + 0x98] perform(ANativeWindow*, int operation, ...)
 *    Verified opcodes:
 *      NATIVE_WINDOW_SET_BUFFER_COUNT           = 4  (perform)
 *      NATIVE_WINDOW_GET_REFRESH_CYCLE_DURATION = 23 (perform)
 *      NATIVE_WINDOW_DEFAULT_WIDTH              = 6  (query)
 *      NATIVE_WINDOW_DEFAULT_HEIGHT             = 7  (query)
 *      NATIVE_WINDOW_MAX_BUFFER_COUNT           = 21 (query)
 */
#ifndef SHARK_WINDOW_TIMING_H
#define SHARK_WINDOW_TIMING_H

#include <android/native_window.h>
#include <dlfcn.h>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace shark_win {

inline constexpr uint32_t kNativeWindowMagic = 0x5f776e64u;  // '_wnd'

// Binary-verified ANativeWindow struct offsets on arm64-v8a Android 12..17
inline constexpr size_t kOffSetSwapInterval = 0x70;
inline constexpr size_t kOffQuery           = 0x90;
inline constexpr size_t kOffPerform         = 0x98;

// Binary-verified ANativeWindow::query() & perform() opcodes
inline constexpr int kQueryDefaultWidth          = 6;
inline constexpr int kQueryDefaultHeight         = 7;
inline constexpr int kQueryMaxBufferCount        = 21;
inline constexpr int kOpSetBufferCount           = 4;
inline constexpr int kOpGetRefreshCycleDuration  = 23;

using SetSwapIntervalFn = int (*)(ANativeWindow*, int);
using QueryFn           = int (*)(const ANativeWindow*, int, int*);
using PerformFn         = int (*)(ANativeWindow*, int, ...);
using SetThrottlingFn   = int32_t (*)(ANativeWindow*, bool);

inline bool isValidWindow(const ANativeWindow* win) {
    if (!win) return false;
    const auto* base = reinterpret_cast<const uint8_t*>(win);
    uint32_t magic = 0;
    uint32_t version = 0;
    std::memcpy(&magic, base + 0x00, sizeof(magic));
    std::memcpy(&version, base + 0x04, sizeof(version));
    return magic == kNativeWindowMagic && version >= 0xA0u && version <= 0x200u;
}

template <typename Fn>
inline Fn loadSlot(const ANativeWindow* win, size_t offset) {
    if (!isValidWindow(win)) return nullptr;
    const auto* base = reinterpret_cast<const uint8_t*>(win);
    Fn fn = nullptr;
    std::memcpy(&fn, base + offset, sizeof(fn));
    return fn;
}

inline SetThrottlingFn resolveSetProducerThrottling() {
    static const SetThrottlingFn sFn = []() -> SetThrottlingFn {
        void* sym = dlsym(RTLD_DEFAULT, "ANativeWindow_setProducerThrottlingEnabled");
        if (!sym) {
            void* handle = dlopen("libnativewindow.so", RTLD_LAZY | RTLD_NOLOAD);
            if (handle) {
                sym = dlsym(handle, "ANativeWindow_setProducerThrottlingEnabled");
                dlclose(handle);
            }
        }
        return reinterpret_cast<SetThrottlingFn>(sym);
    }();
    return sFn;
}

/**
 * Disables/enables Android BufferQueue EGL producer throttling (API 37+).
 * Note: per Android NDK docs, this only takes effect in synchronous mode
 * (swapInterval >= 1); in async mode (swapInterval == 0) throttling stays on.
 */
inline bool setProducerThrottlingEnabled(ANativeWindow* win, bool enabled) {
    if (!isValidWindow(win)) return false;
    SetThrottlingFn fn = resolveSetProducerThrottling();
    if (!fn) return false;
    return fn(win, enabled) == 0;
}

inline bool queryInt(const ANativeWindow* win, int what, int* out) {
    if (!out) return false;
    QueryFn fn = loadSlot<QueryFn>(win, kOffQuery);
    if (!fn) return false;
    return fn(win, what, out) == 0;
}

/**
 * Expands the BufferQueue buffer count (clamped to MAX_BUFFER_COUNT) so
 * real + synthetic frames never stall waiting for a free buffer slot.
 */
inline bool setBufferCount(ANativeWindow* win, int count, int* appliedOut = nullptr) {
    PerformFn fn = loadSlot<PerformFn>(win, kOffPerform);
    if (!fn || count < 3) return false;
    int maxBuf = 0;
    if (queryInt(win, kQueryMaxBufferCount, &maxBuf) && maxBuf >= 3 && count > maxBuf) {
        count = maxBuf;
    }
    const bool ok = (fn(win, kOpSetBufferCount, count) == 0);
    if (appliedOut) *appliedOut = ok ? count : 0;
    return ok;
}

/**
 * Queries the real display refresh period in nanoseconds (e.g. 6.944 ms for
 * 144 Hz, 8.333 ms for 120 Hz, 16.666 ms for 60 Hz) from SurfaceFlinger.
 */
inline bool getRefreshCycleDuration(ANativeWindow* win, int64_t* outNs) {
    if (!outNs) return false;
    PerformFn fn = loadSlot<PerformFn>(win, kOffPerform);
    if (!fn) return false;
    int64_t ns = 0;
    if (fn(win, kOpGetRefreshCycleDuration, &ns) != 0) return false;
    // Plausibility guard: 20 Hz .. 500 Hz
    if (ns < 2000000LL || ns > 50000000LL) return false;
    *outNs = ns;
    return true;
}

inline bool setSwapInterval(ANativeWindow* win, int interval) {
    SetSwapIntervalFn fn = loadSlot<SetSwapIntervalFn>(win, kOffSetSwapInterval);
    if (!fn) return false;
    return fn(win, interval) == 0;
}

}  // namespace shark_win

#endif  // SHARK_WINDOW_TIMING_H
