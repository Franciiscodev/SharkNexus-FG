/*
 * SPDX-FileCopyrightText: 2026 Shark Nexus FG - HyperOS Contributors
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */
#pragma once

#include "types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace snge {

class ProcWatch {
public:
    explicit ProcWatch(std::string sys_root = "");

    void detectHardware(DaemonStatus& status);
    bool isScreenOn() const;
    int detectPanelHz(int override_hz) const;

    // Finds first running armed game from list (returns index into games, or -1 if none running).
    // Sets multi_proc_out=true when the armed package has >1 running process (e.g. pkg + pkg:workload).
    int findRunningArmedGame(const std::vector<GameProfile>& games,
                             int64_t& pid_out,
                             bool& multi_proc_out);

    // Zero-fork check whether a package process (e.g. Companion app) is currently running.
    bool isPackageRunning(const std::string& pkg, int64_t& cached_pid) const;

    std::string gpuDevfreqDir() const { return gpu_devfreq_dir_; }

private:
    std::string resolvePath(const std::string& abs_path) const;
    bool readFileTrimmed(const std::string& abs_path, std::string& out) const;
    bool readCmdlineArgv0(const std::string& cmd_path, std::string& out) const;
    bool verifyPidMatches(int64_t pid, const std::string& expected_pkg) const;
    int countPkgProcesses(const std::string& pkg) const;

    std::string sys_root_;
    std::string backlight_node_;
    std::string gpu_devfreq_dir_;
    std::string cached_active_pkg_;
    int64_t cached_active_pid_ = 0;
    bool cached_multi_proc_ = false;
    int cached_recheck_ticks_ = 0;
};

}  // namespace snge
