/*
 * Copyright (C) 2025-2026 IRedDragonICY
 * Copyright (C) 2026 SharkSpace-HyperOS-Port
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 *
 * Crash-safety sentinel adapted from android_framefx/src/safety.cpp for
 * standalone Android NDK (zero AOSP private headers, SELinux-safe app cache).
 *
 * Writes the owning PID into a tiny sentinel file in the app's cache dir before
 * engaging an advanced graphics feature (Luwes compute, Game VRS, Lapis Vulkan
 * recorder, custom .cube LUT). Clean teardown (surface/swapchain destroy or
 * atexit) and settling (kSettleFrames clean presents) remove the marker.
 * If a marker already exists from a DEAD PID, the previous launch crashed
 * before settling — the marker is cleared and that feature is bypassed once.
 * If the stored PID is still ALIVE (multi-process app like 3DMark UI + :workload),
 * it is a live sibling process and NOT a crash.
 */
#ifndef SHARK_SAFETY_H
#define SHARK_SAFETY_H

#include <atomic>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <mutex>
#include <unistd.h>

#include <android/log.h>

namespace shark {
namespace safety {

enum class Feature : int {
    kLuwes = 0,
    kVrs   = 1,
    kLapis = 2,
    kLut   = 3,
    kDepth = 4,
    kSgsr2 = 5,
    kCount = 6,
};

inline const char* featureName(Feature f) {
    switch (f) {
        case Feature::kLuwes: return "luwes";
        case Feature::kVrs:   return "vrs";
        case Feature::kLapis: return "lapis";
        case Feature::kLut:   return "lut";
        case Feature::kDepth: return "depth";
        case Feature::kSgsr2: return "sgsr2";
        default:              return "unknown";
    }
}

namespace detail {

inline constexpr uint32_t kSettleFrames = 180;

struct State {
    std::mutex mu;
    bool checked[static_cast<int>(Feature::kCount)]  = {};
    bool allowed[static_cast<int>(Feature::kCount)]  = {};
    bool markerOn[static_cast<int>(Feature::kCount)] = {};
    char paths[static_cast<int>(Feature::kCount)][256] = {};
    bool exitHooked = false;
    std::atomic<bool>     anyArmed{false};
    std::atomic<bool>     settled{false};
    std::atomic<uint32_t> presents{0};
};

inline State& state() {
    static State s;
    return s;
}

inline bool buildMarkerPath(const char* procName, Feature f, char* out, size_t outSize) {
    if (!procName || procName[0] == '\0') return false;
    // Strip ":subprocess" suffix for the package cache directory, but keep a
    // clean suffix token in the filename so main UI and :workload processes
    // never collide on the same sentinel file.
    char pkg[128] = {};
    char sub[48] = {};
    size_t i = 0;
    while (procName[i] != '\0' && procName[i] != ':' && i < sizeof(pkg) - 1) {
        if (procName[i] == '/') return false;
        pkg[i] = procName[i];
        i++;
    }
    pkg[i] = '\0';
    if (pkg[0] == '\0' || !strchr(pkg, '.')) return false;

    if (procName[i] == ':') {
        size_t j = 0;
        for (size_t k = i + 1; procName[k] != '\0' && j < sizeof(sub) - 1; k++) {
            char c = procName[k];
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                (c >= '0' && c <= '9') || c == '_' || c == '-') {
                sub[j++] = c;
            }
        }
        sub[j] = '\0';
    }

    const unsigned userId = static_cast<unsigned>(getuid()) / 100000u;
    const int n = (sub[0] != '\0')
            ? snprintf(out, outSize,
                       "/data/user/%u/%s/cache/shark-afme-guard-%s-%s",
                       userId, pkg, featureName(f), sub)
            : snprintf(out, outSize,
                       "/data/user/%u/%s/cache/shark-afme-guard-%s",
                       userId, pkg, featureName(f));
    return n > 0 && static_cast<size_t>(n) < outSize;
}

inline bool isExistingPidAlive(const char* path) {
    const int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    char buf[32] = {};
    const ssize_t r = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (r <= 0) return false;
    const long pid = strtol(buf, nullptr, 10);
    if (pid <= 1 || pid == static_cast<long>(getpid())) return false;
    if (kill(static_cast<pid_t>(pid), 0) == 0) return true;
    return errno == EPERM;  // process exists under different credentials
}

}  // namespace detail

/** Remove any markers owned by this process on clean teardown. */
inline void disarmAll() {
    auto& s = detail::state();
    if (!s.anyArmed.load(std::memory_order_relaxed)) return;
    std::lock_guard<std::mutex> lock(s.mu);
    for (int i = 0; i < static_cast<int>(Feature::kCount); i++) {
        if (s.markerOn[i] && s.paths[i][0] != '\0') {
            unlink(s.paths[i]);
            s.markerOn[i] = false;
        }
    }
    s.anyArmed.store(false, std::memory_order_release);
}

/**
 * Check whether @p f is safe to enable for this process, arming its crash
 * sentinel on first call. Returns false if the previous launch crashed while
 * @p f was active (and clears the marker so a subsequent launch may retry).
 */
inline bool arm(const char* procName, Feature f) {
    const int idx = static_cast<int>(f);
    if (idx < 0 || idx >= static_cast<int>(Feature::kCount)) return true;

    auto& s = detail::state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.checked[idx]) return s.allowed[idx];
    s.checked[idx] = true;

    char path[256] = {};
    if (!detail::buildMarkerPath(procName, f, path, sizeof(path))) {
        s.allowed[idx] = true;
        return true;
    }

    if (access(path, F_OK) == 0) {
        if (detail::isExistingPidAlive(path)) {
            // Sibling process still alive — not a crash.
            s.allowed[idx] = true;
            return true;
        }
        unlink(path);
        __android_log_print(
                ANDROID_LOG_WARN, "AFME",
                "AFME-SAFETY: bypassed %s for %s (previous launch crashed before settling)",
                featureName(f), procName ? procName : "?");
        s.allowed[idx] = false;
        return false;
    }

    const int fd = open(path, O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0600);
    if (fd >= 0) {
        char pidBuf[32];
        const int len = snprintf(pidBuf, sizeof(pidBuf), "%ld\n",
                                 static_cast<long>(getpid()));
        if (len > 0) {
            const ssize_t written = write(fd, pidBuf, static_cast<size_t>(len));
            (void)written;
        }
        close(fd);
        snprintf(s.paths[idx], sizeof(s.paths[idx]), "%s", path);
        s.markerOn[idx] = true;
        s.anyArmed.store(true, std::memory_order_release);
        s.settled.store(false, std::memory_order_release);
        if (!s.exitHooked) {
            s.exitHooked = true;
            atexit(disarmAll);
        }
    }
    s.allowed[idx] = true;
    return true;
}

/**
 * Call once per presented frame. Once kSettleFrames clean presents have
 * completed, all armed sentinels are unlinked (zero steady-state overhead).
 */
inline void onPresent() {
    auto& s = detail::state();
    if (s.settled.load(std::memory_order_relaxed)) return;
    if (!s.anyArmed.load(std::memory_order_relaxed)) return;

    const uint32_t n = s.presents.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n < detail::kSettleFrames) return;

    std::lock_guard<std::mutex> lock(s.mu);
    if (s.settled.load(std::memory_order_relaxed)) return;
    int cleared = 0;
    for (int i = 0; i < static_cast<int>(Feature::kCount); i++) {
        if (s.markerOn[i] && s.paths[i][0] != '\0') {
            unlink(s.paths[i]);
            s.markerOn[i] = false;
            cleared++;
        }
    }
    s.anyArmed.store(false, std::memory_order_release);
    s.settled.store(true, std::memory_order_release);
    if (cleared > 0) {
        __android_log_print(ANDROID_LOG_INFO, "AFME",
                            "AFME-SAFETY: settled after %u presents (%d guard(s) cleared)",
                            n, cleared);
    }
}

}  // namespace safety
}  // namespace shark

#endif  // SHARK_SAFETY_H
