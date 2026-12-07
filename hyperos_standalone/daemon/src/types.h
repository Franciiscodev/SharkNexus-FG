/*
 * SPDX-FileCopyrightText: 2026 Shark Nexus FG - HyperOS Contributors
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace snge {

struct GameProfile {
    std::string pkg;
    int armed = 1;
    int fg = 1;
    int mult = 2;         // 2 / 3 / 4
    int method = 1;       // 0=Auto, 1=Motion, 2=Luwes (matches Shark Nexus default: Motion)
    int interp = 0;       // 0=Extrapolate, 1=Interpolate (Luwes)
    int hud_clean = 0;    // Lapis Vulkan HUD-Clean
    int hud_mask = 1;     // HUD Ghost Mask
    int anti_ghost = 1;   // Anti-Ghost
    int vrs_fg = 1;       // 2x2 VRS on FG passes
    int sgsr = 0;         // 0=Off, 1=SGSR1, 2=SGSR2
    int af = 0;           // 0/2/4/8/16
    std::string lod_bias = "0.0";
    int game_vrs = 0;     // 0=Off, 1=2x1, 2=2x2, 3=4x4
    int gpu_floor = 1;    // 0/1 GPU devfreq floor (matches Shark Nexus default: ON)
    int64_t uid = 0;
};

struct GlobalConfig {
    int companion_enabled = 1;
    std::string companion_mode = "active"; // "active" (only during armed game) or "always"
    int display_hz_override = 0;           // 0=auto, else 60/90/120/144/165
};

struct AfmeStats {
    int real_fps = 0;
    int gen_fps = 0;
    int total_fps = 0;
    std::string lapis_state = "off";

    void reset() {
        real_fps = 0;
        gen_fps = 0;
        total_fps = 0;
        lapis_state = "off";
    }
};

struct DaemonStatus {
    std::string version = "1.0.0";
    int64_t daemon_pid = 0;
    int64_t updated_ts = 0;
    int vk_ready = 0;
    int gl_ready = 0;
    int afme2_hw = 0;
    std::string gpu_vendor = "none";
    std::string gpu_model;
    int panel_hz = 120;
    int screen_on = 1;

    int armed_count = 0;
    bool session_active = false;
    std::string active_pkg;
    int64_t active_pid = 0;
    int64_t active_uid = 0;
    int fg_paused = 0;
    int gpu_floor_active = 0;

    GameProfile active_profile;
    GlobalConfig global_cfg;
    AfmeStats stats;
};

}  // namespace snge
