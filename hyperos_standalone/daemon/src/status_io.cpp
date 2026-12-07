/*
 * SPDX-FileCopyrightText: 2026 Shark Nexus FG - HyperOS Contributors
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */
#include "status_io.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#ifdef __linux__
#include <sys/xattr.h>
#endif

namespace snge {

namespace {

constexpr char kCompanionPkg[] = "com.sharknexus.fgcompanion";

std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(c);
        } else if (static_cast<unsigned char>(c) >= 0x20) {
            out.push_back(c);
        }
    }
    return out;
}

bool writeAll(int fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = ::write(fd, data + off, len - off);
        if (n > 0) off += static_cast<size_t>(n);
        else if (n < 0 && errno == EINTR) continue;
        else return false;
    }
    return true;
}

}  // namespace

StatusIo::StatusIo(std::string sys_root) : sys_root_(std::move(sys_root)) {
    while (!sys_root_.empty() && sys_root_.back() == '/') sys_root_.pop_back();
}

std::string StatusIo::resolvePath(const std::string& abs_path) const {
    if (sys_root_.empty()) return abs_path;
    if (!abs_path.empty() && abs_path[0] == '/') return sys_root_ + abs_path;
    return sys_root_ + "/" + abs_path;
}

std::string StatusIo::formatJson(const DaemonStatus& st) {
    char buf[2048];
    std::snprintf(
        buf, sizeof(buf),
        "{\"version\":\"%s\",\"daemon_pid\":%lld,\"updated_ts\":%lld,"
        "\"vk_ready\":%d,\"gl_ready\":%d,\"afme2_hw\":%d,"
        "\"gpu_vendor\":\"%s\",\"gpu_model\":\"%s\",\"panel_hz\":%d,\"screen_on\":%d,"
        "\"armed_count\":%d,\"session_active\":%s,\"active_pkg\":\"%s\","
        "\"active_pid\":%lld,\"fg_paused\":%d,\"gpu_floor_active\":%d,"
        "\"mult\":%d,\"method\":%d,\"interp\":%d,\"hud_clean\":%d,\"sgsr\":%d,\"af\":%d,"
        "\"companion_enabled\":%d,\"companion_mode\":\"%s\","
        "\"real_fps\":%d,\"gen_fps\":%d,\"total_fps\":%d,\"lapis_state\":\"%s\"}\n",
        jsonEscape(st.version).c_str(),
        static_cast<long long>(st.daemon_pid),
        static_cast<long long>(st.updated_ts),
        st.vk_ready, st.gl_ready, st.afme2_hw,
        jsonEscape(st.gpu_vendor).c_str(),
        jsonEscape(st.gpu_model).c_str(),
        st.panel_hz, st.screen_on,
        st.armed_count,
        st.session_active ? "true" : "false",
        jsonEscape(st.active_pkg).c_str(),
        static_cast<long long>(st.active_pid),
        st.fg_paused, st.gpu_floor_active,
        st.active_profile.mult, st.active_profile.method, st.active_profile.interp,
        st.active_profile.hud_clean, st.active_profile.sgsr, st.active_profile.af,
        st.global_cfg.companion_enabled,
        jsonEscape(st.global_cfg.companion_mode).c_str(),
        st.stats.real_fps, st.stats.gen_fps, st.stats.total_fps,
        jsonEscape(st.stats.lapis_state).c_str());
    return buf;
}

std::string StatusIo::formatCompanionKv(const DaemonStatus& st) {
    char buf[1024];
    std::snprintf(
        buf, sizeof(buf),
        "version=%s\n"
        "daemon_pid=%lld\n"
        "updated_ts=%lld\n"
        "vk_ready=%d\n"
        "gl_ready=%d\n"
        "afme2_hw=%d\n"
        "gpu_model=%s\n"
        "panel_hz=%d\n"
        "armed_count=%d\n"
        "session_active=%d\n"
        "active_pkg=%s\n"
        "active_pid=%lld\n"
        "fg_paused=%d\n"
        "gpu_floor_active=%d\n"
        "mult=%d\n"
        "method=%d\n"
        "interp=%d\n"
        "hud_clean=%d\n"
        "sgsr=%d\n"
        "af=%d\n"
        "companion_enabled=%d\n"
        "companion_mode=%s\n"
        "real_fps=%d\n"
        "gen_fps=%d\n"
        "total_fps=%d\n"
        "lapis_state=%s\n",
        st.version.c_str(),
        static_cast<long long>(st.daemon_pid),
        static_cast<long long>(st.updated_ts),
        st.vk_ready, st.gl_ready, st.afme2_hw,
        st.gpu_model.c_str(),
        st.panel_hz, st.armed_count,
        st.session_active ? 1 : 0,
        st.active_pkg.c_str(),
        static_cast<long long>(st.active_pid),
        st.fg_paused, st.gpu_floor_active,
        st.active_profile.mult, st.active_profile.method, st.active_profile.interp,
        st.active_profile.hud_clean, st.active_profile.sgsr, st.active_profile.af,
        st.global_cfg.companion_enabled,
        st.global_cfg.companion_mode.c_str(),
        st.stats.real_fps, st.stats.gen_fps, st.stats.total_fps,
        st.stats.lapis_state.c_str());
    return buf;
}

bool StatusIo::publishWebStatus(const std::string& json_path, const DaemonStatus& st) const {
    const std::string full = resolvePath(json_path);
    const std::string tmp = full + ".tmp";
    const std::string payload = formatJson(st);
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (fd < 0) return false;
    bool ok = writeAll(fd, payload.data(), payload.size());
    (void)::fchmod(fd, 0644);
    ::close(fd);
    if (!ok) {
        ::unlink(tmp.c_str());
        return false;
    }
    return ::rename(tmp.c_str(), full.c_str()) == 0;
}

bool StatusIo::publishCompanionState(const DaemonStatus& st) {
    const std::string app_dir = resolvePath(std::string("/data/user/0/") + kCompanionPkg);
    struct stat dir_st {};
    if (::stat(app_dir.c_str(), &dir_st) != 0 || !S_ISDIR(dir_st.st_mode)) {
        comp_cached_ = false;
        return false;
    }

    if (!comp_cached_ ||
        comp_ino_ != static_cast<uint64_t>(dir_st.st_ino) ||
        comp_uid_ != static_cast<uint32_t>(dir_st.st_uid) ||
        comp_gid_ != static_cast<uint32_t>(dir_st.st_gid)) {
        comp_ino_ = static_cast<uint64_t>(dir_st.st_ino);
        comp_uid_ = static_cast<uint32_t>(dir_st.st_uid);
        comp_gid_ = static_cast<uint32_t>(dir_st.st_gid);
        comp_ctx_.clear();
#ifdef __linux__
        char cbuf[256];
        ssize_t n = ::lgetxattr(app_dir.c_str(), "security.selinux", cbuf, sizeof(cbuf));
        if (n > 0) comp_ctx_.assign(cbuf, cbuf + n);
#endif
        comp_cached_ = true;
    }

    const std::string files_dir = app_dir + "/files";
    const std::string tmp_path = files_dir + "/gfx_state.tmp";
    const std::string dst_path = files_dir + "/gfx_state";

    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (fd < 0 && errno == ENOENT) {
        if (::mkdir(files_dir.c_str(), 0771) != 0 && errno != EEXIST) return false;
        (void)::chown(files_dir.c_str(), static_cast<uid_t>(comp_uid_), static_cast<gid_t>(comp_gid_));
        (void)::chmod(files_dir.c_str(), 0771);
#ifdef __linux__
        if (!comp_ctx_.empty()) {
            (void)::lsetxattr(files_dir.c_str(), "security.selinux", comp_ctx_.data(), comp_ctx_.size(), 0);
        }
#endif
        fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0644);
    }
    if (fd < 0) return false;

    const std::string payload = formatCompanionKv(st);
    bool ok = writeAll(fd, payload.data(), payload.size());
    if (ok) {
        (void)::fchown(fd, static_cast<uid_t>(comp_uid_), static_cast<gid_t>(comp_gid_));
        (void)::fchmod(fd, 0644);
#ifdef __linux__
        if (!comp_ctx_.empty()) {
            (void)::fsetxattr(fd, "security.selinux", comp_ctx_.data(), comp_ctx_.size(), 0);
        }
#endif
    }
    ::close(fd);
    if (!ok) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    if (::rename(tmp_path.c_str(), dst_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    return true;
}

namespace {
#ifdef __ANDROID__
int runSubcmdSync(const char* bin, const char* const argv[]) {
    pid_t pid = ::fork();
    if (pid == 0) {
        ::execv(bin, const_cast<char* const*>(argv));
        ::_exit(127);
    }
    if (pid < 0) return -1;
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}
#endif
}  // namespace

void StatusIo::wakeCompanionService(bool want_running, bool ensure_perms) const {
#ifdef __ANDROID__
    if (!sys_root_.empty()) return;
    if (::access(std::string("/data/user/0/" + std::string(kCompanionPkg)).c_str(), F_OK) != 0) return;

    // Double-fork so ActivityManager IPC never stalls snge_daemon's main poll loop and leaves 0 zombies.
    pid_t mid = ::fork();
    if (mid == 0) {
        pid_t worker = ::fork();
        if (worker != 0) {
            ::_exit(0);
        }
        int devnull = ::open("/dev/null", O_RDWR);
        if (devnull >= 0) {
            ::dup2(devnull, 0);
            ::dup2(devnull, 1);
            ::dup2(devnull, 2);
            if (devnull > 2) ::close(devnull);
        }
        if (want_running && ensure_perms) {
            const char* a_pm[] = {"/system/bin/pm", "grant", kCompanionPkg,
                                  "android.permission.POST_NOTIFICATIONS", nullptr};
            (void)runSubcmdSync("/system/bin/pm", a_pm);

            const char* ops[] = {"POST_NOTIFICATION", "START_FOREGROUND",
                                 "RUN_IN_BACKGROUND", "RUN_ANY_IN_BACKGROUND", "10008"};
            for (const char* op : ops) {
                const char* a_op[] = {"/system/bin/cmd", "appops", "set", kCompanionPkg, op, "allow", nullptr};
                (void)runSubcmdSync("/system/bin/cmd", a_op);
            }
            const char* a_wl[] = {"/system/bin/cmd", "deviceidle", "whitelist",
                                  "+com.sharknexus.fgcompanion", nullptr};
            (void)runSubcmdSync("/system/bin/cmd", a_wl);
        }
        if (want_running) {
            // Root-invoked start-foreground-service bypasses Android 12-17 background FGS restrictions cleanly.
            const char* a_start[] = {
                "/system/bin/cmd", "activity", "start-foreground-service",
                "--user", "0",
                "-n", "com.sharknexus.fgcompanion/.GfxStatsService",
                nullptr
            };
            if (runSubcmdSync("/system/bin/cmd", a_start) != 0) {
                const char* a_am[] = {
                    "/system/bin/am", "start-foreground-service",
                    "--user", "0",
                    "-n", "com.sharknexus.fgcompanion/.GfxStatsService",
                    nullptr
                };
                (void)runSubcmdSync("/system/bin/am", a_am);
            }
        } else {
            const char* a_stop[] = {
                "/system/bin/cmd", "activity", "stop-service",
                "--user", "0",
                "-n", "com.sharknexus.fgcompanion/.GfxStatsService",
                nullptr
            };
            (void)runSubcmdSync("/system/bin/cmd", a_stop);
        }
        ::_exit(0);
    } else if (mid > 0) {
        int status = 0;
        while (::waitpid(mid, &status, 0) < 0 && errno == EINTR) {}
    }
#else
    (void)want_running;
    (void)ensure_perms;
#endif
}

bool StatusIo::consumeFileLines(const std::string& abs_path, std::vector<std::string>& out) const {
    const std::string full = resolvePath(abs_path);
    const std::string proc = full + ".proc";
    if (::rename(full.c_str(), proc.c_str()) != 0) return false;

    int fd = ::open(proc.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        ::unlink(proc.c_str());
        return false;
    }
    std::string data;
    char buf[1024];
    for (;;) {
        ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n > 0) {
            data.append(buf, static_cast<size_t>(n));
            if (data.size() > 8192) break;
        } else if (n == 0) {
            break;
        } else if (errno != EINTR) {
            break;
        }
    }
    ::close(fd);
    ::unlink(proc.c_str());

    size_t pos = 0;
    while (pos < data.size()) {
        size_t nl = data.find('\n', pos);
        if (nl == std::string::npos) nl = data.size();
        std::string line = data.substr(pos, nl - pos);
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
            line.pop_back();
        }
        if (!line.empty()) out.push_back(std::move(line));
        pos = (nl < data.size()) ? (nl + 1) : data.size();
    }
    return true;
}

std::vector<std::string> StatusIo::consumeCommands(const std::string& daemon_cmd_path) const {
    std::vector<std::string> cmds;
    (void)consumeFileLines(daemon_cmd_path, cmds);
    (void)consumeFileLines(std::string("/data/user/0/") + kCompanionPkg + "/files/gfx_cmd", cmds);
    return cmds;
}

}  // namespace snge
