/*
 * SPDX-FileCopyrightText: 2026 Shark Nexus FG - HyperOS Contributors
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */
#include "config_store.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <set>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace snge {

namespace {

bool isSafePkgName(const std::string& s) {
    if (s.size() < 3 || s.size() > 128) return false;
    bool has_dot = false;
    for (char c : s) {
        if (c == '.') {
            has_dot = true;
        } else if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                     (c >= '0' && c <= '9') || c == '_')) {
            return false;
        }
    }
    return has_dot;
}

int parseIntClamp(const std::string& s, int def_val, int lo, int hi) {
    if (s.empty()) return def_val;
    char* end = nullptr;
    long v = std::strtol(s.c_str(), &end, 10);
    if (!end || *end != '\0') return def_val;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return static_cast<int>(v);
}

std::string sanitizeLod(const std::string& s) {
    if (s.empty()) return "0.0";
    char* end = nullptr;
    float v = std::strtof(s.c_str(), &end);
    if (!end || *end != '\0') return "0.0";
    if (v < -4.0f) v = -4.0f;
    if (v > 4.0f) v = 4.0f;
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(v));
    return buf;
}

std::vector<std::string> splitPipe(const std::string& line) {
    std::vector<std::string> parts;
    size_t start = 0;
    for (;;) {
        size_t pos = line.find('|', start);
        if (pos == std::string::npos) {
            parts.push_back(line.substr(start));
            break;
        }
        parts.push_back(line.substr(start, pos - start));
        start = pos + 1;
    }
    return parts;
}

bool readFileAll(const std::string& path, std::string& out) {
    out.clear();
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    char buf[2048];
    for (;;) {
        ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n > 0) {
            out.append(buf, static_cast<size_t>(n));
            if (out.size() > 262144) break;
        } else if (n == 0) {
            break;
        } else if (errno != EINTR) {
            ::close(fd);
            return false;
        }
    }
    ::close(fd);
    return true;
}

bool runExecNoShell(const char* bin, const char* arg1, const char* arg2) {
#ifdef __ANDROID__
    pid_t pid = ::fork();
    if (pid == 0) {
        int devnull = ::open("/dev/null", O_RDWR);
        if (devnull >= 0) {
            ::dup2(devnull, 0);
            ::dup2(devnull, 1);
            ::dup2(devnull, 2);
            if (devnull > 2) ::close(devnull);
        }
        const char* argv[] = {bin, arg1, arg2, nullptr};
        ::execv(bin, const_cast<char* const*>(argv));
        ::_exit(127);
    } else if (pid > 0) {
        int status = 0;
        while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        return WIFEXITED(status) && WEXITSTATUS(status) == 0;
    }
    return false;
#else
    (void)bin;
    (void)arg1;
    (void)arg2;
    return true;
#endif
}

}  // namespace

ConfigStore::ConfigStore(std::string sys_root) : sys_root_(std::move(sys_root)) {
    while (!sys_root_.empty() && sys_root_.back() == '/') {
        sys_root_.pop_back();
    }
    if (::access("/system/bin/setprop", X_OK) == 0) {
        setprop_bin_ = "/system/bin/setprop";
    }
    static const char* kResetpropCandidates[] = {
        "/data/adb/ksu/bin/resetprop",
        "/data/adb/magisk/resetprop",
        "/data/adb/ap/bin/resetprop",
    };
    for (const char* p : kResetpropCandidates) {
        if (::access(p, X_OK) == 0) {
            resetprop_bin_ = p;
            break;
        }
    }
}

std::string ConfigStore::resolvePath(const std::string& abs_path) const {
    if (sys_root_.empty()) return abs_path;
    if (!abs_path.empty() && abs_path[0] == '/') return sys_root_ + abs_path;
    return sys_root_ + "/" + abs_path;
}

bool ConfigStore::parseGameLine(const std::string& line, GameProfile& out) {
    if (line.empty() || line[0] == '#') return false;
    auto p = splitPipe(line);
    if (p.size() < 2) return false;
    if (!isSafePkgName(p[0])) return false;

    GameProfile g;
    g.pkg = p[0];
    g.armed = parseIntClamp(p[1], 1, 0, 1);
    if (p.size() > 2) g.fg = parseIntClamp(p[2], 1, 0, 1);
    if (p.size() > 3) g.mult = parseIntClamp(p[3], 2, 2, 4);
    if (p.size() > 4) g.method = parseIntClamp(p[4], 1, 0, 2);
    if (p.size() > 5) g.interp = parseIntClamp(p[5], 0, 0, 1);
    if (p.size() > 6) g.hud_clean = parseIntClamp(p[6], 0, 0, 1);
    if (p.size() > 7) g.hud_mask = parseIntClamp(p[7], 1, 0, 1);
    if (p.size() > 8) g.anti_ghost = parseIntClamp(p[8], 1, 0, 1);
    if (p.size() > 9) g.vrs_fg = parseIntClamp(p[9], 1, 0, 1);
    if (p.size() > 10) g.sgsr = parseIntClamp(p[10], 0, 0, 2);
    if (p.size() > 11) {
        int af = parseIntClamp(p[11], 0, 0, 16);
        g.af = (af == 2 || af == 4 || af == 8 || af == 16) ? af : 0;
    }
    if (p.size() > 12) g.lod_bias = sanitizeLod(p[12]);
    if (p.size() > 13) g.game_vrs = parseIntClamp(p[13], 0, 0, 3);
    if (p.size() > 14) g.gpu_floor = parseIntClamp(p[14], 1, 0, 1);

    out = std::move(g);
    return true;
}

std::string ConfigStore::serializeGameLine(const GameProfile& g) {
    char buf[384];
    std::snprintf(buf, sizeof(buf),
                  "%s|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d|%s|%d|%d",
                  g.pkg.c_str(), g.armed, g.fg, g.mult, g.method, g.interp,
                  g.hud_clean, g.hud_mask, g.anti_ghost, g.vrs_fg,
                  g.sgsr, g.af, g.lod_bias.c_str(), g.game_vrs, g.gpu_floor);
    return buf;
}

int64_t ConfigStore::resolvePkgUid(const std::string& pkg) const {
    if (!isSafePkgName(pkg)) return 0;
    std::string app_dir = resolvePath("/data/user/0/" + pkg);
    struct stat st {};
    if (::stat(app_dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return 0;
    int64_t uid = static_cast<int64_t>(st.st_uid);
    if (sys_root_.empty() && uid < 10000) return 0;
    return uid;
}

bool ConfigStore::loadGames(const std::string& path, std::vector<GameProfile>& out) const {
    out.clear();
    std::string data;
    if (!readFileAll(resolvePath(path), data)) return false;

    size_t pos = 0;
    while (pos < data.size()) {
        size_t nl = data.find('\n', pos);
        if (nl == std::string::npos) nl = data.size();
        std::string line = data.substr(pos, nl - pos);
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        pos = (nl < data.size()) ? (nl + 1) : data.size();

        GameProfile g;
        if (parseGameLine(line, g)) {
            g.uid = resolvePkgUid(g.pkg);
            out.push_back(std::move(g));
        }
    }
    return true;
}

bool ConfigStore::saveGames(const std::string& path, const std::vector<GameProfile>& games) const {
    std::string full = resolvePath(path);
    std::string tmp = full + ".tmp";
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return false;
    std::string buf = "# pkg|armed|fg|mult|method|interp|hud_clean|hud_mask|anti_ghost|vrs_fg|sgsr|af|lod|gvrs|gpu_floor\n";
    for (const auto& g : games) {
        buf.append(serializeGameLine(g));
        buf.push_back('\n');
    }
    ssize_t n = ::write(fd, buf.data(), buf.size());
    ::close(fd);
    if (n != static_cast<ssize_t>(buf.size())) {
        ::unlink(tmp.c_str());
        return false;
    }
    return ::rename(tmp.c_str(), full.c_str()) == 0;
}

bool ConfigStore::loadGlobal(const std::string& path, GlobalConfig& out) const {
    GlobalConfig next;
    std::string data;
    if (!readFileAll(resolvePath(path), data)) {
        out = next;
        return false;
    }
    size_t pos = 0;
    while (pos < data.size()) {
        size_t nl = data.find('\n', pos);
        if (nl == std::string::npos) nl = data.size();
        std::string line = data.substr(pos, nl - pos);
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        pos = (nl < data.size()) ? (nl + 1) : data.size();

        size_t eq = line.find('=');
        if (eq == std::string::npos || eq == 0 || line[0] == '#') continue;
        std::string k = line.substr(0, eq);
        std::string v = line.substr(eq + 1);
        if (k == "companion_enabled") next.companion_enabled = parseIntClamp(v, 1, 0, 1);
        else if (k == "companion_mode") next.companion_mode = (v == "always") ? "always" : "active";
        else if (k == "display_hz_override") next.display_hz_override = parseIntClamp(v, 0, 0, 240);
    }
    out = std::move(next);
    return true;
}

void ConfigStore::syncArmedMarkers(const std::vector<GameProfile>& games) const {
    std::string misc_dir = resolvePath("/data/misc");
    std::string base_dir = resolvePath("/data/misc/framefx");
    std::string armed_dir = base_dir + "/armed";
    ::mkdir(resolvePath("/data").c_str(), 0755);
    ::mkdir(misc_dir.c_str(), 0755);
    ::mkdir(base_dir.c_str(), 0755);
    ::chmod(base_dir.c_str(), 0755);
    ::mkdir(armed_dir.c_str(), 0700);
    ::chmod(armed_dir.c_str(), 0700);

    std::set<std::string> wanted_uids;
    for (const auto& g : games) {
        if (g.armed == 1 && g.uid > 0) {
            wanted_uids.insert(std::to_string(g.uid));
        }
    }

    // Remove stale UID markers
    DIR* dir = ::opendir(armed_dir.c_str());
    if (dir) {
        while (struct dirent* ent = ::readdir(dir)) {
            if (ent->d_name[0] == '.') continue;
            if (wanted_uids.find(ent->d_name) == wanted_uids.end()) {
                ::unlink((armed_dir + "/" + ent->d_name).c_str());
            }
        }
        ::closedir(dir);
    }

    // Create missing UID markers (0644 inside 0700 root-owned directory — matches Shark Nexus 70_afme.sh)
    for (const std::string& uid_s : wanted_uids) {
        std::string marker = armed_dir + "/" + uid_s;
        int fd = ::open(marker.c_str(), O_WRONLY | O_CREAT | O_CLOEXEC, 0644);
        if (fd >= 0) {
            (void)::fchmod(fd, 0644);
            ::close(fd);
        }
    }
}

void ConfigStore::setProp(const char* key, const std::string& val) const {
    if (!sys_root_.empty()) return; // Do not touch host properties in unit test
    // Try native /system/bin/setprop first (matches Shark Nexus 70_afme.sh), fallback to resetprop
    if (!setprop_bin_.empty() && runExecNoShell(setprop_bin_.c_str(), key, val.c_str())) {
        return;
    }
    if (!resetprop_bin_.empty()) {
        (void)runExecNoShell(resetprop_bin_.c_str(), key, val.c_str());
    }
}

void ConfigStore::applyAfmeProps(const std::vector<GameProfile>& games,
                                 const GameProfile* active_game,
                                 bool fg_paused,
                                 int panel_hz) const {
    std::string armed_csv;
    bool any_armed = false;
    for (const auto& g : games) {
        if (g.armed != 1) continue;
        any_armed = true;
        if (armed_csv.empty()) {
            armed_csv = g.pkg;
        } else if (armed_csv.size() + 1 + g.pkg.size() <= 88) {
            armed_csv.push_back(',');
            armed_csv.append(g.pkg);
        }
    }

    if (!any_armed) {
        setProp("persist.sys.afme.enable", "0");
        setProp("persist.sys.afme.app", "");
        setProp("persist.sys.afme.session", "0");
        return;
    }

    // Ensure active game is always first in persist.sys.afme.app (within 88-char property limit)
    if (active_game != nullptr && !active_game->pkg.empty()) {
        std::string prioritized = active_game->pkg;
        for (const auto& g : games) {
            if (g.armed != 1 || g.pkg == active_game->pkg) continue;
            if (prioritized.size() + 1 + g.pkg.size() <= 88) {
                prioritized.push_back(',');
                prioritized.append(g.pkg);
            }
        }
        armed_csv = std::move(prioritized);
    }

    const GameProfile* p = active_game;
    if (p == nullptr) {
        for (const auto& g : games) {
            if (g.armed == 1) { p = &g; break; }
        }
    }

    setProp("persist.sys.afme.app", armed_csv);
    setProp("persist.sys.afme.display_hz", std::to_string(panel_hz > 0 ? panel_hz : 120));
    // Core pacing & GLES private-context props (100% parity with Shark Nexus 70_afme.sh)
    setProp("persist.sys.afme.smooth_motion", "1");
    setProp("persist.sys.afme.spacing", "1");
    setProp("persist.sys.afme.limiter", "1");
    setProp("persist.sys.afme.gl_unthrottle", "1");
    setProp("persist.sys.afme.gl_private_ctx", "1");
    setProp("persist.sys.afme.swap_interval", "-1");
    // Standalone FG edition: keep Live Filters / 3D LUT / DepthFX hard-disabled
    setProp("persist.sys.afme.filter", "0");
    setProp("persist.sys.afme.filter.live", "0");
    setProp("persist.sys.afme.lut", "0");
    setProp("persist.sys.afme.depth_fx", "0");

    if (p != nullptr) {
        setProp("persist.sys.afme.fg", (p->fg == 1 && !fg_paused) ? "1" : "0");
        setProp("persist.sys.afme.multiplier", std::to_string(p->mult));
        setProp("persist.sys.afme.method", std::to_string(p->method));
        setProp("persist.sys.afme.interpolate", std::to_string(p->interp));
        setProp("persist.sys.afme.hud_clean", std::to_string(p->hud_clean));
        setProp("persist.sys.afme.hud_mask", std::to_string(p->hud_mask));
        setProp("persist.sys.afme.anti_ghost", std::to_string(p->anti_ghost));
        setProp("persist.sys.afme.vrs_fg", std::to_string(p->vrs_fg));
        setProp("persist.sys.sgsr.mode", std::to_string(p->sgsr));
        setProp("persist.sys.afme.af", std::to_string(p->af));
        setProp("persist.sys.afme.lod_bias", p->lod_bias);
        setProp("persist.sys.afme.game_vrs", std::to_string(p->game_vrs));
    }
    setProp("persist.sys.afme.session", (active_game != nullptr) ? "1" : "0");
    setProp("persist.sys.afme.enable", "1");
}

void ConfigStore::disarmAllPropsAndMarkers() const {
    std::vector<GameProfile> empty;
    syncArmedMarkers(empty);
    setProp("persist.sys.afme.enable", "0");
    setProp("persist.sys.afme.app", "");
    setProp("persist.sys.afme.session", "0");
    setProp("persist.sys.afme.fg", "0");
    setProp("persist.sys.sgsr.mode", "0");
    setProp("persist.sys.afme.af", "0");
    setProp("persist.sys.afme.lod_bias", "0.0");
    setProp("persist.sys.afme.game_vrs", "0");
    setProp("persist.sys.afme.hud_clean", "0");
}

}  // namespace snge
