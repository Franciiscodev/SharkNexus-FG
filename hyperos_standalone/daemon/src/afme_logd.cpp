/*
 * SPDX-FileCopyrightText: 2026 Shark Nexus FG - HyperOS Contributors
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */
#include "afme_logd.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace snge {

namespace {

constexpr uint8_t kAndroidLogInfo = 4;

bool extractKeyUint(std::string_view msg, std::string_view key, int& out) {
    size_t pos = msg.find(key);
    if (pos == std::string_view::npos) return false;
    size_t i = pos + key.size();
    if (i >= msg.size() || msg[i] < '0' || msg[i] > '9') return false;
    int val = 0;
    while (i < msg.size() && msg[i] >= '0' && msg[i] <= '9') {
        if (val < 10000) val = val * 10 + (msg[i] - '0');
        ++i;
    }
    out = val;
    return true;
}

std::string extractLapisState(std::string_view msg) {
    size_t pos = msg.find("lapis=");
    if (pos == std::string_view::npos) return "off";
    size_t i = pos + 6;
    size_t start = i;
    while (i < msg.size() && msg[i] >= 'a' && msg[i] <= 'z') ++i;
    std::string_view tok = msg.substr(start, i - start);
    if (tok == "depth" || tok == "scene" || tok == "search") return std::string(tok);
    return "off";
}

}  // namespace

AfmeLogdReader::~AfmeLogdReader() {
    closeSocket();
}

void AfmeLogdReader::closeSocket() {
    if (sock_fd_ >= 0) {
        ::close(sock_fd_);
        sock_fd_ = -1;
    }
}

std::string AfmeLogdReader::buildLogdRequest(int64_t target_pid) {
    if (target_pid > 1) {
        return "stream tail=300 lids=0 pid=" + std::to_string(target_pid);
    }
    return "stream tail=300 lids=0";
}

void AfmeLogdReader::openSocket(int64_t target_pid, int64_t now_ms) {
    closeSocket();
#ifdef __linux__
    int fd = ::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        fd = ::socket(AF_UNIX, SOCK_SEQPACKET, 0);
        if (fd < 0) {
            ++connect_failures_;
            next_reconnect_ms_ = now_ms + 2000;
            return;
        }
        int flags = ::fcntl(fd, F_GETFL, 0);
        if (flags >= 0) ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
        ::fcntl(fd, F_SETFD, FD_CLOEXEC);
    }

    sockaddr_un addr {};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, "/dev/socket/logdr", sizeof(addr.sun_path) - 1);

    if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        ++connect_failures_;
        next_reconnect_ms_ = now_ms + 2000;
        return;
    }

    const std::string req = buildLogdRequest(target_pid);
    ssize_t wr = ::send(fd, req.data(), req.size(), MSG_NOSIGNAL);
    if (wr != static_cast<ssize_t>(req.size())) {
        ::close(fd);
        ++connect_failures_;
        next_reconnect_ms_ = now_ms + 2000;
        return;
    }

    sock_fd_ = fd;
    filtered_pid_ = (target_pid > 1) ? target_pid : 0;
    connect_failures_ = 0;
#else
    (void)target_pid;
    (void)now_ms;
    ++connect_failures_;
#endif
}

void AfmeLogdReader::syncActive(bool active, int64_t target_pid, int64_t target_uid, int64_t now_ms) {
    if (!active) {
        active_ = false;
        closeSocket();
        filtered_pid_ = -1;
        expected_uid_ = 0;
        last_stats_ms_ = 0;
        current_.reset();
        connect_failures_ = 0;
        next_reconnect_ms_ = 0;
        return;
    }
    active_ = true;
    expected_uid_ = (target_uid > 0) ? target_uid : 0;
    const int64_t desired_pid = (target_pid > 1) ? target_pid : 0;
    if (sock_fd_ >= 0 && desired_pid != filtered_pid_) {
        closeSocket();
        filtered_pid_ = -1;
        next_reconnect_ms_ = 0;
    }
    if (sock_fd_ < 0 && connect_failures_ < 3 && now_ms >= next_reconnect_ms_) {
        openSocket(desired_pid, now_ms);
        if (sock_fd_ >= 0) drainNonBlocking(now_ms);
    }
}

bool AfmeLogdReader::parseStatsMessage(std::string_view msg, AfmeStats& out) {
    if (msg.find("AFME-STATS") == std::string_view::npos) return false;
    int r = 0, g = 0, t = 0;
    extractKeyUint(msg, "real=", r);
    extractKeyUint(msg, "gen=", g);
    extractKeyUint(msg, "total=", t);
    out.real_fps = r;
    out.gen_fps = g;
    out.total_fps = t;
    out.lapis_state = extractLapisState(msg);
    return true;
}

bool AfmeLogdReader::parseWirePacket(const uint8_t* data, size_t n, int64_t expected_uid, AfmeStats& out) {
    if (!data || n < 26) return false;
    uint16_t len = 0, hdr_size = 0;
    std::memcpy(&len, data + 0, sizeof(len));
    std::memcpy(&hdr_size, data + 2, sizeof(hdr_size));
    if (hdr_size < 24 || len < 4) return false;
    if (static_cast<size_t>(hdr_size) + static_cast<size_t>(len) > n) return false;

    // For multi-process games (e.g. 3DMark :workload), filter by logger_entry.uid at offset 24
    if (expected_uid > 0 && hdr_size >= 28) {
        uint32_t pkt_uid = 0;
        std::memcpy(&pkt_uid, data + 24, sizeof(pkt_uid));
        if (static_cast<int64_t>(pkt_uid) != expected_uid) return false;
    }

    const uint8_t* payload = data + hdr_size;
    if (payload[0] != kAndroidLogInfo) return false;

    const char* tag_ptr = reinterpret_cast<const char*>(payload + 1);
    size_t max_payload = static_cast<size_t>(len) - 1;
    const void* nul = std::memchr(tag_ptr, '\0', max_payload);
    if (!nul) return false;

    size_t tag_len = static_cast<size_t>(static_cast<const char*>(nul) - tag_ptr);
    if (tag_len != 4 || std::memcmp(tag_ptr, "AFME", 4) != 0) return false;

    size_t msg_off = tag_len + 1;
    if (msg_off >= max_payload) return false;

    const char* msg_ptr = tag_ptr + msg_off;
    size_t msg_len = max_payload - msg_off;
    while (msg_len > 0 && (msg_ptr[msg_len - 1] == '\0' ||
                           msg_ptr[msg_len - 1] == '\n' ||
                           msg_ptr[msg_len - 1] == '\r')) {
        --msg_len;
    }
    return parseStatsMessage(std::string_view(msg_ptr, msg_len), out);
}

void AfmeLogdReader::drainNonBlocking(int64_t now_ms) {
    if (sock_fd_ < 0) return;
    uint8_t buf[5120];
    for (int i = 0; i < 512; ++i) {
        ssize_t n = ::recv(sock_fd_, buf, sizeof(buf), MSG_DONTWAIT);
        if (n > 0) {
            AfmeStats parsed;
            if (parseWirePacket(buf, static_cast<size_t>(n), expected_uid_, parsed)) {
                current_ = std::move(parsed);
                last_stats_ms_ = now_ms;
            }
            continue;
        }
        if (n == 0) {
            closeSocket();
            next_reconnect_ms_ = now_ms + 2000;
            return;
        }
        if (errno == EAGAIN || errno == EWOULDBLOCK) return;
        if (errno == EINTR) continue;
        closeSocket();
        next_reconnect_ms_ = now_ms + 2000;
        return;
    }
}

void AfmeLogdReader::pollFallbackLogcat(int64_t now_ms) {
#ifdef __ANDROID__
    if (now_ms < next_fallback_ms_) return;
    next_fallback_ms_ = now_ms + 2000;
    FILE* fp = ::popen("/system/bin/logcat -d -t 100 -s AFME:I 2>/dev/null", "r");
    if (!fp) return;
    char line[512];
    AfmeStats last;
    bool found = false;
    while (std::fgets(line, sizeof(line), fp)) {
        AfmeStats tmp;
        if (parseStatsMessage(line, tmp)) {
            last = std::move(tmp);
            found = true;
        }
    }
    ::pclose(fp);
    if (found) {
        current_ = std::move(last);
        last_stats_ms_ = now_ms;
    }
#else
    (void)now_ms;
    (void)next_fallback_ms_;
#endif
}

AfmeStats AfmeLogdReader::getStats(bool active, int64_t target_pid, int64_t target_uid, int64_t now_ms) {
    syncActive(active, target_pid, target_uid, now_ms);
    if (!active_) return current_;
    if (sock_fd_ >= 0) drainNonBlocking(now_ms);
    else if (connect_failures_ >= 3) pollFallbackLogcat(now_ms);
    // Clear stale FPS numbers if the 3D scene stopped rendering for >5s (e.g. returned to menu)
    if (last_stats_ms_ > 0 && (now_ms - last_stats_ms_) > 5000) {
        current_.reset();
        last_stats_ms_ = 0;
    }
    return current_;
}

}  // namespace snge
