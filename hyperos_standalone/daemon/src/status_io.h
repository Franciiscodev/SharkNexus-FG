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

class StatusIo {
public:
    explicit StatusIo(std::string sys_root = "");

    static std::string formatJson(const DaemonStatus& st);
    static std::string formatCompanionKv(const DaemonStatus& st);

    bool publishWebStatus(const std::string& json_path, const DaemonStatus& st) const;
    bool publishCompanionState(const DaemonStatus& st);
    void wakeCompanionService(bool want_running, bool ensure_perms = false) const;

    // Reads & atomically consumes queued commands from /dev/.snge/cmd or companion files/gfx_cmd
    std::vector<std::string> consumeCommands(const std::string& daemon_cmd_path) const;

private:
    std::string resolvePath(const std::string& abs_path) const;
    bool consumeFileLines(const std::string& abs_path, std::vector<std::string>& out) const;

    std::string sys_root_;
    bool comp_cached_ = false;
    uint64_t comp_ino_ = 0;
    uint32_t comp_uid_ = 0;
    uint32_t comp_gid_ = 0;
    std::vector<char> comp_ctx_;
};

}  // namespace snge
