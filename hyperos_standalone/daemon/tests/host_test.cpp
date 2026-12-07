/*
 * SPDX-FileCopyrightText: 2026 Shark Nexus FG - HyperOS Contributors
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */
#include "afme_logd.h"
#include "config_store.h"
#include "gpu_floor.h"
#include "proc_watch.h"
#include "status_io.h"
#include "types.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

void mkdirP(const std::string& p) {
    std::string cur;
    for (char c : p) {
        cur.push_back(c);
        if (c == '/' && cur.size() > 1) ::mkdir(cur.c_str(), 0755);
    }
    ::mkdir(cur.c_str(), 0755);
}

void writeFile(const std::string& p, const std::string& s) {
    size_t sl = p.rfind('/');
    if (sl != std::string::npos) mkdirP(p.substr(0, sl));
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    assert(ofs.good());
    ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
}

std::string readFile(const std::string& p) {
    std::ifstream ifs(p, std::ios::binary);
    assert(ifs.good());
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

}  // namespace

int main() {
    // 1. ConfigStore parse & serialize round-trip
    snge::GameProfile g;
    assert(snge::ConfigStore::parseGameLine(
        "com.miHoYo.GenshinImpact|1|1|3|2|1|1|1|1|1|2|8|-0.50|2|1", g));
    assert(g.pkg == "com.miHoYo.GenshinImpact");
    assert(g.armed == 1 && g.mult == 3 && g.method == 2 && g.interp == 1);
    assert(g.hud_clean == 1 && g.sgsr == 2 && g.af == 8 && g.lod_bias == "-0.50" && g.gpu_floor == 1);
    assert(snge::ConfigStore::serializeGameLine(g) ==
           "com.miHoYo.GenshinImpact|1|1|3|2|1|1|1|1|1|2|8|-0.50|2|1");

    // Reject invalid pkg names (path traversal / shell injection)
    snge::GameProfile bad;
    assert(!snge::ConfigStore::parseGameLine("../etc/passwd|1", bad));
    assert(!snge::ConfigStore::parseGameLine("com.bad;rm -rf /|1", bad));

    // 2. AFME logd server-side PID filter & wire parser
    assert(snge::AfmeLogdReader::buildLogdRequest(14819) == "stream tail=300 lids=0 pid=14819");
    assert(snge::AfmeLogdReader::buildLogdRequest(0) == "stream tail=300 lids=0");
    snge::AfmeStats st;
    assert(snge::AfmeLogdReader::parseStatsMessage("AFME-STATS real=60 gen=60 total=120 lapis=depth", st));
    assert(st.real_fps == 60 && st.gen_fps == 60 && st.total_fps == 120 && st.lapis_state == "depth");

    // 3. End-to-end mock sys-root test
    const std::string root = "/tmp/snge_host_test_" + std::to_string(::getpid());
    (void)std::system(("rm -rf " + root).c_str());

    writeFile(root + "/product/lib64/vulkan/libVkLayer_AFME.so", "vk");
    writeFile(root + "/data/local/debug/gles/libAFME_layer.so", "gl");
    writeFile(root + "/vendor/lib64/libframeestimationVK.so", "afme2");
    writeFile(root + "/sys/class/kgsl/kgsl-3d0/gpu_model", "Adreno735\n");
    writeFile(root + "/sys/class/kgsl/kgsl-3d0/devfreq/available_frequencies",
              "255000000 400000000 550000000 700000000 900000000 1000000000\n");
    writeFile(root + "/sys/class/kgsl/kgsl-3d0/devfreq/min_freq", "255000000\n");
    writeFile(root + "/sys/class/backlight/panel0/brightness", "600\n");
    mkdirP(root + "/data/user/0/com.miHoYo.GenshinImpact");
    mkdirP(root + "/data/user/0/com.sharknexus.fgcompanion");
    writeFile(root + "/proc/5555/cmdline", std::string("com.miHoYo.GenshinImpact\0", 25));
    writeFile(root + "/data/adb/shark_gfx/games.conf",
              "com.miHoYo.GenshinImpact|1|1|2|2|1|1|1|1|1|2|4|-0.50|0|1\n");
    writeFile(root + "/data/adb/shark_gfx/global.conf",
              "companion_enabled=1\ncompanion_mode=active\n");

    snge::ConfigStore store(root);
    snge::ProcWatch watch(root);
    snge::GpuFloor floor(root);
    snge::StatusIo io(root);

    snge::DaemonStatus ds;
    watch.detectHardware(ds);
    assert(ds.vk_ready == 1 && ds.gl_ready == 1 && ds.afme2_hw == 1);
    assert(ds.gpu_model == "Adreno735");
    floor.setDevfreqDir(watch.gpuDevfreqDir());

    std::vector<snge::GameProfile> games;
    assert(store.loadGames("/data/adb/shark_gfx/games.conf", games));
    assert(games.size() == 1);
    store.syncArmedMarkers(games);

    // Verify 0700 armed dir & marker file created
    struct stat ast {};
    assert(::stat((root + "/data/misc/framefx/armed").c_str(), &ast) == 0);
    assert((ast.st_mode & 0777) == 0700);

    int64_t rpid = 0;
    bool multi_proc = false;
    int idx = watch.findRunningArmedGame(games, rpid, multi_proc);
    assert(idx == 0 && rpid == 5555 && !multi_proc);

    // Spawn a :workload subprocess and verify multi-process detection
    writeFile(root + "/proc/5599/cmdline", std::string("com.miHoYo.GenshinImpact:workload\0", 34));
    for (int t = 0; t < 3; ++t) {
        idx = watch.findRunningArmedGame(games, rpid, multi_proc);
    }
    assert(idx == 0 && multi_proc);

    assert(floor.apply());
    assert(readFile(root + "/sys/class/kgsl/kgsl-3d0/devfreq/min_freq") == "700000000");
    floor.restore();
    assert(readFile(root + "/sys/class/kgsl/kgsl-3d0/devfreq/min_freq") == "255000000");

    ds.session_active = true;
    ds.active_pkg = games[0].pkg;
    ds.active_pid = rpid;
    ds.active_profile = games[0];
    ds.stats = st;
    mkdirP(root + "/dev/.snge");
    assert(io.publishWebStatus("/dev/.snge/status.json", ds));
    assert(io.publishCompanionState(ds));

    std::string json = readFile(root + "/dev/.snge/status.json");
    assert(json.find("\"total_fps\":120") != std::string::npos);
    assert(json.find("\"afme2_hw\":1") != std::string::npos);
    std::string kv = readFile(root + "/data/user/0/com.sharknexus.fgcompanion/files/gfx_state");
    assert(kv.find("total_fps=120\n") != std::string::npos);
    assert(kv.find("lapis_state=depth\n") != std::string::npos);

    (void)std::system(("rm -rf " + root).c_str());
    std::printf("ALL SNGE_DAEMON HOST TESTS PASSED!\n");
    return 0;
}
