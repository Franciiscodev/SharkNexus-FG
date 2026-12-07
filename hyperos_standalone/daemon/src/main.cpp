/*
 * SPDX-FileCopyrightText: 2026 Shark Nexus FG - HyperOS Contributors
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 *
 * snge_daemon — Lightweight C++20 root daemon for Shark Nexus FG - HyperOS (v1.0.0)
 * Manages per-game AFME arming (/data/misc/framefx/armed/<uid> 0700), persist.sys.afme.*,
 * optional Adreno GPU devfreq floor, server-side PID-filtered /dev/socket/logdr AFME-STATS,
 * WebUI JSON status (/dev/.snge/status.json), and zero-su Companion App IPC.
 */
#include "afme_logd.h"
#include "config_store.h"
#include "gpu_floor.h"
#include "proc_watch.h"
#include "status_io.h"
#include "types.h"

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <poll.h>
#include <string>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#ifdef __ANDROID__
#include <android/log.h>
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "SharkNexusFG", __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, "SharkNexusFG", __VA_ARGS__)
#else
#define LOGI(...) do { std::fprintf(stderr, "[SharkNexusFG] " __VA_ARGS__); std::fprintf(stderr, "\n"); } while (0)
#define LOGW(...) do { std::fprintf(stderr, "[SharkNexusFG WARN] " __VA_ARGS__); std::fprintf(stderr, "\n"); } while (0)
#endif

namespace {

int g_sig_write_fd = -1;

void signalHandler(int sig) {
    if (g_sig_write_fd < 0) return;
    char ch = (sig == SIGUSR1) ? 'U' : 'T';
    ssize_t unused = ::write(g_sig_write_fd, &ch, 1);
    (void)unused;
}

int64_t monotonicMs() {
    timespec ts {};
    ::clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000LL + static_cast<int64_t>(ts.tv_nsec) / 1000000LL;
}

int64_t realtimeSec() {
    timespec ts {};
    ::clock_gettime(CLOCK_REALTIME, &ts);
    return static_cast<int64_t>(ts.tv_sec);
}

bool createSelfPipe(int fds[2]) {
    if (::pipe(fds) != 0) return false;
    for (int i = 0; i < 2; ++i) {
        int fl = ::fcntl(fds[i], F_GETFL, 0);
        if (fl >= 0) ::fcntl(fds[i], F_SETFL, fl | O_NONBLOCK);
        ::fcntl(fds[i], F_SETFD, FD_CLOEXEC);
    }
    return true;
}

void protectFromOomKiller() {
#ifdef __linux__
    int fd = ::open("/proc/self/oom_score_adj", O_WRONLY | O_CLOEXEC);
    if (fd >= 0) {
        const char* val = "-1000\n";
        ssize_t unused = ::write(fd, val, 6);
        (void)unused;
        ::close(fd);
    }
#endif
}

void detachFromTerminal() {
    (void)::setsid();
    int devnull = ::open("/dev/null", O_RDWR);
    if (devnull >= 0) {
        ::dup2(devnull, 0);
        ::dup2(devnull, 1);
        ::dup2(devnull, 2);
        if (devnull > 2) ::close(devnull);
    }
}

// Returns open lock fd if acquired exclusively, or -1 if another instance is already running.
int acquireSingletonLockAndPid(const std::string& pidfile, const std::string& lockfile) {
    int lfd = ::open(lockfile.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (lfd < 0) return -1;
    if (::flock(lfd, LOCK_EX | LOCK_NB) != 0) {
        ::close(lfd);
        return -1;
    }
    int fd = ::open(pidfile.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd >= 0) {
        char buf[32];
        int len = std::snprintf(buf, sizeof(buf), "%lld\n", static_cast<long long>(::getpid()));
        if (len > 0) {
            ssize_t unused = ::write(fd, buf, static_cast<size_t>(len));
            (void)unused;
        }
        ::close(fd);
    }
    return lfd;
}

}  // namespace

int main(int argc, char** argv) {
    std::string cfg_dir = "/data/adb/shark_gfx";
    std::string run_dir = "/dev/.snge";
    std::string sys_root;
    bool run_once = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cfg-dir") == 0 && i + 1 < argc) cfg_dir = argv[++i];
        else if (std::strcmp(argv[i], "--run-dir") == 0 && i + 1 < argc) run_dir = argv[++i];
        else if (std::strcmp(argv[i], "--sys-root") == 0 && i + 1 < argc) sys_root = argv[++i];
        else if (std::strcmp(argv[i], "--once") == 0) run_once = true;
    }

    auto resolve = [&](const std::string& p) {
        if (sys_root.empty()) return p;
        return sys_root + p;
    };

    ::mkdir(resolve(cfg_dir).c_str(), 0700);
    ::mkdir(resolve(run_dir).c_str(), 0755);

    const std::string games_conf = cfg_dir + "/games.conf";
    const std::string global_conf = cfg_dir + "/global.conf";
    const std::string pidfile = run_dir + "/snge_daemon.pid";
    const std::string lockfile = run_dir + "/snge_daemon.lock";
    const std::string status_json = run_dir + "/status.json";
    const std::string cmd_file = run_dir + "/cmd";

    int sig_pipe[2] = {-1, -1};
    int lock_fd = -1;
    if (!run_once) {
        if (sys_root.empty()) {
            detachFromTerminal();
            protectFromOomKiller();
        }
        lock_fd = acquireSingletonLockAndPid(resolve(pidfile), resolve(lockfile));
        if (lock_fd < 0) {
            return 0; // Another snge_daemon instance already holds the lock
        }
        if (!createSelfPipe(sig_pipe)) {
            LOGW("Failed to create signal pipe");
            ::close(lock_fd);
            return 1;
        }
        g_sig_write_fd = sig_pipe[1];

        // Ignore SIGHUP and SIGPIPE so shell exits (service.sh / ksu.exec) or logdr disconnects
        // NEVER terminate snge_daemon.
        ::signal(SIGHUP, SIG_IGN);
        ::signal(SIGPIPE, SIG_IGN);

        struct sigaction sa {};
        sa.sa_handler = signalHandler;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = SA_RESTART;
        ::sigaction(SIGUSR1, &sa, nullptr);
        ::sigaction(SIGTERM, &sa, nullptr);
        ::sigaction(SIGINT, &sa, nullptr);
    }

    snge::ConfigStore store(sys_root);
    snge::ProcWatch watch(sys_root);
    snge::GpuFloor gpu_floor(sys_root);
    snge::AfmeLogdReader afme_logd;
    snge::StatusIo io(sys_root);

    snge::DaemonStatus status;
    status.daemon_pid = static_cast<int64_t>(::getpid());
    watch.detectHardware(status);
    gpu_floor.setDevfreqDir(watch.gpuDevfreqDir());

    std::vector<snge::GameProfile> games;
    std::string prev_active_pkg;
    bool prev_session_active = false;
    bool prev_companion_want = false;
    bool companion_perms_done = false;
    int64_t companion_pid = 0;
    int64_t next_companion_retry_ms = 0;
    bool fg_paused = false;

    auto reloadConfigs = [&]() {
        (void)store.loadGlobal(global_conf, status.global_cfg);
        (void)store.loadGames(games_conf, games);
        int armed_n = 0;
        for (const auto& g : games) {
            if (g.armed == 1) ++armed_n;
        }
        status.armed_count = armed_n;
        store.syncArmedMarkers(games);
        status.panel_hz = watch.detectPanelHz(status.global_cfg.display_hz_override);
    };

    auto applyForActive = [&](const snge::GameProfile* active_g) {
        store.applyAfmeProps(games, active_g, fg_paused, status.panel_hz);
        if (active_g != nullptr && active_g->gpu_floor == 1 && !fg_paused) {
            (void)gpu_floor.apply();
        } else {
            gpu_floor.restore();
        }
        status.gpu_floor_active = gpu_floor.isActive() ? 1 : 0;
    };

    reloadConfigs();
    applyForActive(nullptr);

    LOGI("Started Shark Nexus FG snge_daemon v%s (pid=%lld, vk=%d, gl=%d, afme2_hw=%d, gpu=%s, armed=%d)",
         status.version.c_str(), static_cast<long long>(status.daemon_pid),
         status.vk_ready, status.gl_ready, status.afme2_hw,
         status.gpu_model.c_str(), status.armed_count);

    auto tick = [&](int64_t now_ms, bool force_prop_sync) -> int {
        // 1. Consume any queued commands from WebUI or Companion App
        auto cmds = io.consumeCommands(cmd_file);
        for (const std::string& cmd : cmds) {
            if (cmd == "RELOAD") {
                reloadConfigs();
                force_prop_sync = true;
            } else if (cmd == "TOGGLE_FG") {
                fg_paused = !fg_paused;
                force_prop_sync = true;
                LOGI("Companion quick-action: TOGGLE_FG -> paused=%d", fg_paused ? 1 : 0);
            } else if (cmd == "DISARM_ACTIVE" && !status.active_pkg.empty()) {
                for (auto& g : games) {
                    if (g.pkg == status.active_pkg) g.armed = 0;
                }
                (void)store.saveGames(games_conf, games);
                reloadConfigs();
                fg_paused = false;
                force_prop_sync = true;
                LOGI("Disarmed active game: %s", status.active_pkg.c_str());
            } else if (cmd == "DISARM_ALL") {
                for (auto& g : games) g.armed = 0;
                (void)store.saveGames(games_conf, games);
                reloadConfigs();
                fg_paused = false;
                gpu_floor.restore();
                store.disarmAllPropsAndMarkers();
                force_prop_sync = true;
                LOGI("DISARM_ALL completed");
            }
        }

        // 2. Detect screen & running armed game
        const bool screen_on = watch.isScreenOn();
        status.screen_on = screen_on ? 1 : 0;
        status.updated_ts = realtimeSec();
        status.panel_hz = watch.detectPanelHz(status.global_cfg.display_hz_override);

        int64_t running_pid = 0;
        bool multi_proc = false;
        int idx = watch.findRunningArmedGame(games, running_pid, multi_proc);
        const snge::GameProfile* active_g = (idx >= 0) ? &games[static_cast<size_t>(idx)] : nullptr;

        status.session_active = (active_g != nullptr);
        if (active_g != nullptr) {
            if (active_g->pkg != prev_active_pkg) {
                fg_paused = false; // Reset pause toggle on new game session
                force_prop_sync = true;
            }
            status.active_pkg = active_g->pkg;
            status.active_pid = running_pid;
            status.active_uid = active_g->uid;
            status.active_profile = *active_g;
        } else {
            if (!prev_active_pkg.empty()) {
                fg_paused = false;
                force_prop_sync = true;
            }
            status.active_pkg.clear();
            status.active_pid = 0;
            status.active_uid = 0;
            status.active_profile = snge::GameProfile{};
        }
        status.fg_paused = fg_paused ? 1 : 0;

        if (force_prop_sync || status.session_active != prev_session_active) {
            applyForActive(active_g);
        }

        // 3. Stream AFME-STATS while armed game runs & screen is on.
        //    Single-process games use server-side pid=<pid>; multi-process apps (e.g. 3DMark :workload)
        //    stream with logger_entry.uid filtering so renderer subprocesses are always captured.
        const bool logd_active = status.session_active && screen_on && (status.active_pid > 1);
        const int64_t logd_pid = multi_proc ? 0 : status.active_pid;
        status.stats = afme_logd.getStats(logd_active, logd_pid, status.active_uid, now_ms);

        // 4. Publish JSON for WebUI + SELinux-labeled KV for Companion
        (void)io.publishWebStatus(status_json, status);
        (void)io.publishCompanionState(status);

        // 5. Start/stop Companion persistent notification service directly via root FGS
        //    and auto-recover if HyperOS kills the Companion process while an armed game is active.
        const bool companion_want = (status.global_cfg.companion_enabled == 1) &&
            (status.session_active || status.global_cfg.companion_mode == "always");
        if (companion_want != prev_companion_want) {
            io.wakeCompanionService(companion_want, !companion_perms_done);
            if (companion_want) {
                companion_perms_done = true;
                next_companion_retry_ms = now_ms + 6000;
            }
            prev_companion_want = companion_want;
        } else if (companion_want && screen_on && now_ms >= next_companion_retry_ms) {
            if (!watch.isPackageRunning("com.sharknexus.fgcompanion", companion_pid)) {
                LOGI("Companion process not running while active — re-launching FGS");
                io.wakeCompanionService(true, !companion_perms_done);
                companion_perms_done = true;
                next_companion_retry_ms = now_ms + 8000;
            } else {
                next_companion_retry_ms = now_ms + 5000;
            }
        }

        prev_active_pkg = status.active_pkg;
        prev_session_active = status.session_active;

        if (!screen_on) return 3000;
        if (status.session_active) return 1000;
        return 2000;
    };

    if (run_once) {
        (void)tick(monotonicMs(), true);
        return 0;
    }

    int cadence_ms = tick(monotonicMs(), true);
    int64_t next_tick_ms = monotonicMs() + cadence_ms;
    bool running = true;

    while (running) {
        int64_t now_ms = monotonicMs();
        int timeout_ms = 50;
        if (next_tick_ms > now_ms) {
            int64_t diff = next_tick_ms - now_ms;
            timeout_ms = (diff > 5000) ? 5000 : static_cast<int>(diff);
        } else {
            timeout_ms = 0;
        }

        pollfd pfds[2];
        nfds_t nfds = 1;
        pfds[0].fd = sig_pipe[0];
        pfds[0].events = POLLIN;
        pfds[0].revents = 0;

        int logd_fd = afme_logd.fd();
        if (logd_fd >= 0) {
            pfds[1].fd = logd_fd;
            pfds[1].events = POLLIN;
            pfds[1].revents = 0;
            nfds = 2;
        }

        int rc = ::poll(pfds, nfds, timeout_ms);
        now_ms = monotonicMs();

        bool reload_req = false;
        bool stop_req = false;
        if (rc > 0) {
            if (pfds[0].revents & POLLIN) {
                char sbuf[64];
                for (;;) {
                    ssize_t sn = ::read(sig_pipe[0], sbuf, sizeof(sbuf));
                    if (sn <= 0) break;
                    for (ssize_t i = 0; i < sn; ++i) {
                        if (sbuf[i] == 'U') reload_req = true;
                        else if (sbuf[i] == 'T') stop_req = true;
                    }
                }
            }
            if (nfds == 2 && (pfds[1].revents & (POLLIN | POLLHUP | POLLERR))) {
                afme_logd.drainNonBlocking(now_ms);
            }
        }

        if (stop_req) {
            running = false;
            break;
        }
        if (reload_req) {
            reloadConfigs();
            cadence_ms = tick(now_ms, true);
            next_tick_ms = now_ms + cadence_ms;
        } else if (now_ms >= next_tick_ms) {
            cadence_ms = tick(now_ms, false);
            next_tick_ms = now_ms + cadence_ms;
        }
    }

    gpu_floor.restore();
    if (prev_companion_want) {
        io.wakeCompanionService(false, false);
    }
    ::unlink(resolve(pidfile).c_str());
    ::close(sig_pipe[0]);
    ::close(sig_pipe[1]);
    if (lock_fd >= 0) ::close(lock_fd);
    return 0;
}
