/*
 * SPDX-FileCopyrightText: 2026 Shark Nexus FG - HyperOS Contributors
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */
#pragma once

#include <string>

namespace snge {

class GpuFloor {
public:
    explicit GpuFloor(std::string sys_root = "");

    void setDevfreqDir(std::string dir);
    bool apply();
    void restore();
    bool isActive() const { return active_; }

private:
    std::string resolvePath(const std::string& abs_path) const;
    bool readText(const std::string& abs_path, std::string& out) const;
    bool writeText(const std::string& abs_path, const std::string& val) const;

    std::string sys_root_;
    std::string devfreq_dir_;
    std::string factory_min_;
    bool active_ = false;
};

}  // namespace snge
