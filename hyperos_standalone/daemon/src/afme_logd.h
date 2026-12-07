/*
 * SPDX-FileCopyrightText: 2026 Shark Nexus FG - HyperOS Contributors
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */
#pragma once

#include "types.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace snge {

class AfmeLogdReader {
public:
    AfmeLogdReader() = default;
    ~AfmeLogdReader();

    AfmeLogdReader(const AfmeLogdReader&) = delete;
    AfmeLogdReader& operator=(const AfmeLogdReader&) = delete;

    void syncActive(bool active, int64_t target_pid, int64_t target_uid, int64_t now_ms);
    int fd() const { return sock_fd_; }
    void drainNonBlocking(int64_t now_ms);
    AfmeStats getStats(bool active, int64_t target_pid, int64_t target_uid, int64_t now_ms);

    static std::string buildLogdRequest(int64_t target_pid);
    static bool parseWirePacket(const uint8_t* data, size_t n, int64_t expected_uid, AfmeStats& out);
    static bool parseStatsMessage(std::string_view msg, AfmeStats& out);

private:
    void openSocket(int64_t target_pid, int64_t now_ms);
    void closeSocket();
    void pollFallbackLogcat(int64_t now_ms);

    int sock_fd_ = -1;
    bool active_ = false;
    int64_t filtered_pid_ = -1;
    int64_t expected_uid_ = 0;
    int64_t last_stats_ms_ = 0;
    int connect_failures_ = 0;
    int64_t next_reconnect_ms_ = 0;
    int64_t next_fallback_ms_ = 0;
    AfmeStats current_;
};

}  // namespace snge
