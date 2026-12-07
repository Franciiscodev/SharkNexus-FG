/*
 * SPDX-FileCopyrightText: 2026 Shark Nexus FG - HyperOS Contributors
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */
#include "proc_watch.h"

#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace snge {

namespace {

bool isAsciiSpace(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

bool isNumericName(const char* s) {
    if (!s || !*s) return false;
    for (const char* p = s; *p; ++p) {
        if (*p < '0' || *p > '9') return false;
    }
    return true;
}

}  // namespace

ProcWatch::ProcWatch(std::string sys_root) : sys_root_(std::move(sys_root)) {
    while (!sys_root_.empty() && sys_root_.back() == '/') sys_root_.pop_back();
}

std::string ProcWatch::resolvePath(const std::string& abs_path) const {
    if (sys_root_.empty()) return abs_path;
    if (!abs_path.empty() && abs_path[0] == '/') return sys_root_ + abs_path;
    return sys_root_ + "/" + abs_path;
}

bool ProcWatch::readFileTrimmed(const std::string& abs_path, std::string& out) const {
    out.clear();
    int fd = ::open(resolvePath(abs_path).c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    char buf[256];
    ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
    ::close(fd);
    if (n <= 0) return true;
    buf[n] = '\0';
    size_t s = 0, e = static_cast<size_t>(n);
    while (s < e && isAsciiSpace(buf[s])) ++s;
    while (e > s && isAsciiSpace(buf[e - 1])) --e;
    out.assign(buf + s, e - s);
    return true;
}

void ProcWatch::detectHardware(DaemonStatus& status) {
    // 1. Installed layers
    status.vk_ready = (::access(resolvePath("/product/lib64/vulkan/libVkLayer_AFME.so").c_str(), R_OK) == 0) ? 1 : 0;
    status.gl_ready = (::access(resolvePath("/data/local/debug/gles/libAFME_layer.so").c_str(), R_OK) == 0) ? 1 : 0;
    status.afme2_hw = (::access(resolvePath("/vendor/lib64/libframeestimationVK.so").c_str(), R_OK) == 0) ? 1 : 0;

    // 2. Backlight node
    backlight_node_.clear();
    std::string bl_dir = resolvePath("/sys/class/backlight");
    if (DIR* d = ::opendir(bl_dir.c_str())) {
        while (struct dirent* ent = ::readdir(d)) {
            if (ent->d_name[0] == '.') continue;
            std::string cand = "/sys/class/backlight/" + std::string(ent->d_name) + "/brightness";
            if (::access(resolvePath(cand).c_str(), R_OK) == 0) {
                backlight_node_ = cand;
                break;
            }
        }
        ::closedir(d);
    }

    // 3. GPU devfreq & model
    gpu_devfreq_dir_.clear();
    status.gpu_vendor = "none";
    if (::access(resolvePath("/sys/class/kgsl/kgsl-3d0/devfreq/min_freq").c_str(), R_OK) == 0) {
        gpu_devfreq_dir_ = "/sys/class/kgsl/kgsl-3d0/devfreq";
        status.gpu_vendor = "adreno";
    } else if (::access(resolvePath("/sys/class/kgsl/kgsl-3d0/gpu_model").c_str(), R_OK) == 0) {
        status.gpu_vendor = "adreno";
    }
    readFileTrimmed("/sys/class/kgsl/kgsl-3d0/gpu_model", status.gpu_model);
}

bool ProcWatch::isScreenOn() const {
    if (backlight_node_.empty()) return true;
    std::string v;
    if (!readFileTrimmed(backlight_node_, v) || v.empty()) return true;
    return v != "0";
}

int ProcWatch::detectPanelHz(int override_hz) const {
    if (override_hz >= 60 && override_hz <= 240) return override_hz;
    std::string v;
    if (readFileTrimmed("/sys/devices/virtual/mi_display/disp_feature/disp-DSI-0/dynamic_fps", v) && !v.empty()) {
        int hz = std::atoi(v.c_str());
        if (hz >= 90 && hz <= 240) return hz;
    }
    return 120;
}

bool ProcWatch::readCmdlineArgv0(const std::string& cmd_path, std::string& out) const {
    out.clear();
    int fd = ::open(cmd_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    char buf[256];
    ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
    ::close(fd);
    if (n <= 0) return false;
    buf[n] = '\0';
    size_t len = 0;
    while (len < static_cast<size_t>(n) && buf[len] != '\0' && buf[len] != '\n' && buf[len] != '\r') ++len;
    out.assign(buf, len);
    return !out.empty();
}

namespace {

bool matchesPkgOrSubproc(const std::string& argv0, const std::string& pkg) {
    if (argv0.size() < pkg.size()) return false;
    if (argv0.compare(0, pkg.size(), pkg) != 0) return false;
    return argv0.size() == pkg.size() || argv0[pkg.size()] == ':';
}

}  // namespace

bool ProcWatch::verifyPidMatches(int64_t pid, const std::string& expected_pkg) const {
    if (pid <= 1 || expected_pkg.empty()) return false;
    std::string argv0;
    if (!readCmdlineArgv0(resolvePath("/proc/" + std::to_string(pid) + "/cmdline"), argv0)) return false;
    return matchesPkgOrSubproc(argv0, expected_pkg);
}

int ProcWatch::countPkgProcesses(const std::string& pkg) const {
    if (pkg.empty()) return 0;
    std::string proc_dir = resolvePath("/proc");
    DIR* dir = ::opendir(proc_dir.c_str());
    if (!dir) return 0;
    std::string argv0;
    int count = 0;
    while (struct dirent* ent = ::readdir(dir)) {
        if (!isNumericName(ent->d_name)) continue;
        if (!readCmdlineArgv0(proc_dir + "/" + ent->d_name + "/cmdline", argv0)) continue;
        if (matchesPkgOrSubproc(argv0, pkg)) {
            ++count;
            if (count >= 2) break;
        }
    }
    ::closedir(dir);
    return count;
}

int ProcWatch::findRunningArmedGame(const std::vector<GameProfile>& games,
                                    int64_t& pid_out,
                                    bool& multi_proc_out) {
    pid_out = 0;
    multi_proc_out = false;
    // Fast-path check cached active game PID (re-checks subprocess spawn every 3 ticks)
    if (cached_active_pid_ > 1 && !cached_active_pkg_.empty()) {
        for (size_t i = 0; i < games.size(); ++i) {
            if (games[i].armed == 1 && games[i].pkg == cached_active_pkg_) {
                if (verifyPidMatches(cached_active_pid_, cached_active_pkg_)) {
                    ++cached_recheck_ticks_;
                    if (cached_recheck_ticks_ >= 3) {
                        cached_recheck_ticks_ = 0;
                        cached_multi_proc_ = countPkgProcesses(cached_active_pkg_) > 1;
                    }
                    pid_out = cached_active_pid_;
                    multi_proc_out = cached_multi_proc_;
                    return static_cast<int>(i);
                }
                break;
            }
        }
        cached_active_pid_ = 0;
        cached_active_pkg_.clear();
        cached_multi_proc_ = false;
        cached_recheck_ticks_ = 0;
    }

    bool any_armed = false;
    for (const auto& g : games) {
        if (g.armed == 1) { any_armed = true; break; }
    }
    if (!any_armed) return -1;

    std::string proc_dir = resolvePath("/proc");
    DIR* dir = ::opendir(proc_dir.c_str());
    if (!dir) return -1;

    std::string argv0;
    int found_idx = -1;
    int match_count = 0;
    while (struct dirent* ent = ::readdir(dir)) {
        if (!isNumericName(ent->d_name)) continue;
        if (!readCmdlineArgv0(proc_dir + "/" + ent->d_name + "/cmdline", argv0)) continue;
        if (found_idx < 0) {
            for (size_t i = 0; i < games.size(); ++i) {
                if (games[i].armed == 1 && matchesPkgOrSubproc(argv0, games[i].pkg)) {
                    found_idx = static_cast<int>(i);
                    pid_out = std::strtoll(ent->d_name, nullptr, 10);
                    cached_active_pid_ = pid_out;
                    cached_active_pkg_ = games[i].pkg;
                    match_count = 1;
                    break;
                }
            }
        } else if (matchesPkgOrSubproc(argv0, cached_active_pkg_)) {
            ++match_count;
            break;
        }
    }
    ::closedir(dir);
    if (found_idx >= 0) {
        cached_multi_proc_ = (match_count > 1);
        cached_recheck_ticks_ = 0;
        multi_proc_out = cached_multi_proc_;
    }
    return found_idx;
}

bool ProcWatch::isPackageRunning(const std::string& pkg, int64_t& cached_pid) const {
    if (pkg.empty()) return false;
    if (cached_pid > 1 && verifyPidMatches(cached_pid, pkg)) {
        return true;
    }
    cached_pid = 0;

    std::string proc_dir = resolvePath("/proc");
    DIR* dir = ::opendir(proc_dir.c_str());
    if (!dir) return false;

    std::string argv0;
    bool found = false;
    while (struct dirent* ent = ::readdir(dir)) {
        if (!isNumericName(ent->d_name)) continue;
        if (!readCmdlineArgv0(proc_dir + "/" + ent->d_name + "/cmdline", argv0)) continue;
        if (argv0 == pkg) {
            cached_pid = std::strtoll(ent->d_name, nullptr, 10);
            found = true;
            break;
        }
    }
    ::closedir(dir);
    return found;
}

}  // namespace snge
