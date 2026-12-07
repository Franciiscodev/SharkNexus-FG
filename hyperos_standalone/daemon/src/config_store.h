/*
 * SPDX-FileCopyrightText: 2026 Shark Nexus FG - HyperOS Contributors
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */
#pragma once

#include "types.h"

#include <string>
#include <vector>

namespace snge {

class ConfigStore {
public:
    explicit ConfigStore(std::string sys_root = "");

    bool loadGames(const std::string& path, std::vector<GameProfile>& out) const;
    bool loadGlobal(const std::string& path, GlobalConfig& out) const;
    bool saveGames(const std::string& path, const std::vector<GameProfile>& games) const;

    // Resolves UID from /data/user/0/<pkg> via stat() (0 forks). Returns 0 if not installed.
    int64_t resolvePkgUid(const std::string& pkg) const;

    // Reconciles /data/misc/framefx/armed/<uid> marker files (0700 root:root) with armed games.
    void syncArmedMarkers(const std::vector<GameProfile>& games) const;

    // Applies persist.sys.afme.* + persist.sys.sgsr.mode properties for active game or idle state.
    void applyAfmeProps(const std::vector<GameProfile>& games,
                        const GameProfile* active_game,
                        bool fg_paused,
                        int panel_hz) const;

    // Clears all armed markers and disables persist.sys.afme.enable (e.g. DISARM_ALL / shutdown).
    void disarmAllPropsAndMarkers() const;

    // Pure line parser exposed for host unit tests
    static bool parseGameLine(const std::string& line, GameProfile& out);
    static std::string serializeGameLine(const GameProfile& g);

private:
    std::string resolvePath(const std::string& abs_path) const;
    void setProp(const char* key, const std::string& val) const;

    std::string sys_root_;
    std::string setprop_bin_;
    std::string resetprop_bin_;
};

}  // namespace snge
