/*
 * SPDX-FileCopyrightText: 2026 Shark Nexus FG - HyperOS Contributors
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */
#include "gpu_floor.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>
#include <vector>

namespace snge {

GpuFloor::GpuFloor(std::string sys_root) : sys_root_(std::move(sys_root)) {
    while (!sys_root_.empty() && sys_root_.back() == '/') sys_root_.pop_back();
}

void GpuFloor::setDevfreqDir(std::string dir) {
    devfreq_dir_ = std::move(dir);
}

std::string GpuFloor::resolvePath(const std::string& abs_path) const {
    if (sys_root_.empty()) return abs_path;
    if (!abs_path.empty() && abs_path[0] == '/') return sys_root_ + abs_path;
    return sys_root_ + "/" + abs_path;
}

bool GpuFloor::readText(const std::string& abs_path, std::string& out) const {
    out.clear();
    int fd = ::open(resolvePath(abs_path).c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    char buf[512];
    ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
    ::close(fd);
    if (n <= 0) return false;
    buf[n] = '\0';
    out.assign(buf, static_cast<size_t>(n));
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ')) {
        out.pop_back();
    }
    return !out.empty();
}

bool GpuFloor::writeText(const std::string& abs_path, const std::string& val) const {
    int fd = ::open(resolvePath(abs_path).c_str(), O_WRONLY | O_TRUNC | O_CLOEXEC);
    if (fd < 0) return false;
    ssize_t n = ::write(fd, val.data(), val.size());
    ::close(fd);
    return n == static_cast<ssize_t>(val.size());
}

bool GpuFloor::apply() {
    if (devfreq_dir_.empty()) return false;
    if (active_) return true;

    std::string avail_str;
    if (!readText(devfreq_dir_ + "/available_frequencies", avail_str)) return false;

    std::vector<uint64_t> freqs;
    const char* p = avail_str.c_str();
    while (*p) {
        while (*p && (*p < '0' || *p > '9')) ++p;
        if (!*p) break;
        char* end = nullptr;
        uint64_t v = std::strtoull(p, &end, 10);
        if (v > 0) freqs.push_back(v);
        p = end;
    }
    if (freqs.size() < 2) return false;
    std::sort(freqs.begin(), freqs.end());
    freqs.erase(std::unique(freqs.begin(), freqs.end()), freqs.end());

    // Pick ~65% tier (never touches thermal_pwrlevel)
    size_t idx = (freqs.size() * 65) / 100;
    if (idx >= freqs.size()) idx = freqs.size() - 1;
    std::string target = std::to_string(freqs[idx]);

    if (factory_min_.empty()) {
        if (!readText(devfreq_dir_ + "/min_freq", factory_min_)) {
            factory_min_ = std::to_string(freqs.front());
        }
    }

    if (writeText(devfreq_dir_ + "/min_freq", target)) {
        active_ = true;
        return true;
    }
    return false;
}

void GpuFloor::restore() {
    if (!active_ || devfreq_dir_.empty()) {
        active_ = false;
        return;
    }
    if (!factory_min_.empty()) {
        (void)writeText(devfreq_dir_ + "/min_freq", factory_min_);
    }
    active_ = false;
}

}  // namespace snge
