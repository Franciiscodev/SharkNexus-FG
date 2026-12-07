# Changes Log (Shark Nexus FG — HyperOS Standalone)

This document records all modifications made to upstream AFME files in [`third_party/afme/`](third_party/afme/) and all new components added in [`hyperos_standalone/`](hyperos_standalone/) on branch `hyperos-standalone` (forked from `Yasvara/android_frameworks_libs_framefx` commit `16a2771` on `yasvara-17.0`), fulfilling **Apache-2.0 §4(b)** ("state changes") and **`LicenseRef-IRedDragonICY-NC-1.0` §4(c)** ("state clearly what you changed and when").

All upstream files on branch `yasvara-17.0` (`lapis/`, `luwes/`, `kelir/`, `src/`, `lepas/`, `video/`, `sounds/`, `LICENSE`, `README.md`) remain **unmodified**.

---

## 1. Modifications to Upstream AFME Files (`third_party/afme/`)

Every change inside `third_party/afme/` is guarded by `#ifdef SHARK_HYPEROS_PORT` or `#ifdef SHARK_DISABLE_LIVE_FILTERS` and tagged inline with `// [SHARK-PATCH]`. Original `Copyright (C) 2025-2026 IRedDragonICY` and SPDX/license headers are preserved verbatim.

### `third_party/afme/afme_core.h` & `third_party/afme/afme_core.cpp` (2026-12-01 – 2026-12-06)
- **Per-process package gate for stock HyperOS (`SHARK_HYPEROS_PORT`):** Added `isTargetProcess()` reading `/proc/self/cmdline` against `persist.sys.afme.app` (with fast-path UID marker check at `/data/misc/framefx/armed/<uid>`) so stock HyperOS processes outside the armed game remain untouched passthrough (`0 ns` overhead) even when the implicit Vulkan OEM layer is registered system-wide.
- **Additional runtime controls (`SHARK_HYPEROS_PORT`):** Added `kLuwes` (`method=2`) optical-flow mode, Lapis HUD-clean mode/telemetry state (`0=off, 1=search, 2=scene, 3=depth`), interpolation toggle, LOD bias, and VRS FG controls.
- **Standalone filter-free build guard (`SHARK_DISABLE_LIVE_FILTERS`, 2026-12-06):** Forces `lutMode = 0` and `depthFx = 0` at compile time when building `Shark Nexus FG - HyperOS` so Live Filters, 3D LUT, and DepthFX are completely disabled.
- **HyperOS VRR / 144 Hz / 165 Hz pacing refinements (`SHARK_HYPEROS_PORT`):** Improved GPU-bound `gameWorkMs_` accounting, non-divisor panel cap handling (e.g., 60 fps cap on 144 Hz panels), and passthrough EMA warm-up.

### `third_party/afme/afme_layer.cpp` (2026-12-01 – 2026-12-06)
- **Android GLES Layer ABI integration (`AndroidGLESLayer_Initialize` / `AndroidGLESLayer_GetProcAddress`):**
  - Restores `prctl(PR_SET_DUMPABLE, 0, 0, 0, 0)` immediately inside `AndroidGLESLayer_Initialize()` after `libEGL` completes layer loading (pairing with the one-shot `PR_SET_DUMPABLE` pulse in `afme_zygisk.cpp` so app processes do not remain dumpable at runtime).
  - Returns untouched native driver function pointers inside `AndroidGLESLayer_GetProcAddress()` for non-armed processes (`0 ns` overhead).
- **Private GLES 3.2 compute context & GPU fence sync (`SHARK_HYPEROS_PORT`):** Integrated upstream Luwes 4-level GLES 3.2 compute optical flow (`method=2`, including true interpolation mode and Adreno 6xx/7xx/8xx fallback) with `EGLSyncKHR` GPU-side synchronization and GMEM invalidation.
- **NDK `ANativeWindow` timing & HyperOS VRR/LTPO guard (`SHARK_HYPEROS_PORT`):** Captures `ANativeWindow*` on surface creation, adopts measured refresh cycles cleanly, and guards against transient HyperOS LTPO refresh dips causing oscillation.

### `third_party/afme/afme_vk_layer.cpp` (2026-12-01 – 2026-12-06)
- **Implicit OEM Vulkan layer passthrough (`SHARK_HYPEROS_PORT`):** Ensures non-armed processes bypass hooks cleanly when `libVkLayer_AFME.so` is loaded via `ro.vulkan.layers.oem`.
- **Upstream Luwes + Lapis + Depth-SGSR integration (`SHARK_HYPEROS_PORT`):**
  - Added GLES 3.2 compute optical-flow path (`method=2`) using embedded upstream `luwes/shaders/*.{vert,frag,comp}`.
  - Wired Vulkan command/render-pass recording (`shark_lapis_vk.cpp`) into upstream Rust/C++ `lapis/` (`liblapis_rs.a` + `lapis/classifier.cpp`) for HUD-clean 3D scene separation (`S`) and optional depth AHB + SGSR 2 (`shark_vk_depth.cpp`, `shark_depth_sgsr.cpp`).
  - Added circular ring of `sync_fd` import semaphores, optimized half-res MobFGSR motion grid + fragment warp with HW VRS 2×2, and HyperOS VRR/LTPO refresh-cycle guard.

### `third_party/afme/afme_filter.h` (unchanged)
- Preserved unmodified; in the standalone build (`SHARK_DISABLE_LIVE_FILTERS=1`), its declarations are satisfied by the zero-overhead no-op stub [`hyperos_standalone/layers/port/afme_filter_stub.cpp`](hyperos_standalone/layers/port/afme_filter_stub.cpp) instead of compiling live color/grading shaders.

---

## 2. New Components Added for Stock HyperOS (`hyperos_standalone/`)

All new files below were authored on **2026-12-06** (building on port adapters written **2026-12-01 – 2026-12-02**) and isolated strictly inside `hyperos_standalone/`:

### Zygisk GLES Layer Bridge (`hyperos_standalone/layers/port/zygisk/`)
- **`afme_zygisk.cpp`:** Minimal Zygisk companion library (`zygisk/arm64-v8a.so`) required on stock HyperOS because stock ROMs lack `framefx`'s custom `libEGL` platform hook.
  - Checks `/data/misc/framefx/armed/<uid>` (root-owned `0700` directory, least-privilege isolation) during `preAppSpecialize()`.
  - For non-armed processes (including `system_server`), performs no action and unloads immediately via `DLCLOSE_MODULE_LIBRARY` (`0 B` resident RAM, `debug.gles.layers` remains empty system-wide).
  - For armed processes when `persist.sys.afme.enable == 1`, invokes `android::GraphicsEnv::getInstance().setDebugLayersGLES("libAFME_layer.so")` in-process and issues a one-shot `prctl(PR_SET_DUMPABLE, 1)` pulse during `postAppSpecialize()` solely so stock `libEGL.so` loads `/data/local/debug/gles/libAFME_layer.so` in the system linker namespace; `libAFME_layer.so` immediately restores `PR_SET_DUMPABLE = 0` inside `AndroidGLESLayer_Initialize()`, and `afme_zygisk` unloads via `DLCLOSE_MODULE_LIBRARY`.
- **`zygisk.hpp`:** Official unmodified Zygisk v5 public API header.

### HyperOS Vulkan/Lapis Adapters & Filter Stub (`hyperos_standalone/layers/port/`)
- **`afme_filter_stub.cpp`:** Zero-overhead no-op implementation of `afme::Filter` / `afme::FilterStack` for the filter-free standalone build (`-DSHARK_DISABLE_LIVE_FILTERS=1`).
- **`shark_lapis_vk.cpp`, `shark_vk_depth.cpp`, `shark_depth_sgsr.cpp`, `include/*`:** Vulkan render-pass recorder feeding upstream `lapis/`, depth AHB transfer, SGSR 2 adapter, crash safety guards, and `ANativeWindow` timing helpers.
- **`embed_luwes_shaders.py`:** Build-time script embedding upstream `luwes/shaders/` as C++ raw string literals.

### Unified Standalone NDK Build (`hyperos_standalone/CMakeLists.txt`, `build_module.sh`)
- Compiles `libAFME_layer.so`, `libVkLayer_AFME.so`, `libafme_zygisk.so`, and `snge_daemon` for `arm64-v8a` (API 29+, `16 KB` ELF page alignment `-Wl,-z,max-page-size=16384`, stripped), linking directly against upstream `lapis/` and `luwes/shaders/`.

### Lightweight Native C++20 Daemon (`hyperos_standalone/daemon/`)
- **`snge_daemon`:** Zero-fork native daemon monitoring armed packages (including multi-process games/benchmarks such as `pkg:workload`) via `/proc/<pid>/cmdline`, reconciling `/data/misc/framefx/armed/<uid>` (`0700`), applying full AFME pacing and GLES private-context properties via `/system/bin/setprop` (with `resetprop` fallback), managing optional reversible Adreno GPU devfreq floor, streaming `AFME-STATS` over `/dev/socket/logdr` (server-side `pid=<game_pid>` for single-process games and `logger_entry.uid` filtering + 5 s idle TTL for multi-process apps), and atomically publishing status JSON (`/dev/.snge/status.json`) and SELinux-labeled Companion state (`/data/user/0/com.sharknexus.fgcompanion/files/gfx_state`).
- **Continuous Uptime & Singleton Hardening (2026-12-07):** Ignores `SIGHUP`/`SIGPIPE`, detaches via `setsid()`, sets `/proc/self/oom_score_adj = -1000`, enforces a single live instance via `flock()` on `/dev/.snge/snge_daemon.lock`, and uses non-blocking double-fork IPC to launch/stop the Companion Foreground Service directly as root (`cmd activity start-foreground-service`) with automatic process watchdog recovery.
- **`tests/host_test.cpp`:** Host unit test suite validating parser, armed-dir permissions, multi-process `:workload` detection, GPU floor apply/restore, `logdr` request builder, and state serialization.

### Module Scripts (`hyperos_standalone/module_template/`)
- **`customize.sh`:** Adreno/arm64/API 29+ validation, anti-conflict guard against the full `sharkspace_hyperos_port` suite, optional `Vol+/Vol-` prompt for the Companion APK, and SELinux labeling (`u:object_r:system_lib_file:s0`).
- **`post-fs-data.sh`:** Stages `libVkLayer_AFME.so` into `tmpfs` (`/dev/.afme_vk_ovl`) before mounting an `overlay` on `/product/lib64` or `/product/lib64/vulkan` (fixing `EINVAL` on HyperOS 4 Global where `/data/adb/modules` uses `f2fs` casefold/projquota and `/product` uses `erofs`), guards mount visibility with `ksud umount remove`, registers `ro.vulkan.layers.oem=libVkLayer_AFME.so`, installs `libAFME_layer.so` to `/data/local/debug/gles/`, and sets `/data/misc/framefx/armed` to `0700 root:root`.
- **`service.sh` & `uninstall.sh`:** Resilient `snge_daemon` supervisor (`trap '' HUP`), Companion notification/FGS/HyperOS AutoStart (`10008`) allowlisting, and clean uninstall teardown.
- **`META-INF/com/google/android/{update-binary,updater-script}`:** Magisk/KernelSU/SukiSU/APatch flashable installer compatibility.

### Offline WebUI & Companion App (`hyperos_standalone/webroot/`, `hyperos_standalone/companion/`)
- **`webroot/{index.html,style.css,app.js}`:** 100% offline KernelSU/SukiSU/KsuWebUI/MMRL management UI (`STATUS`, `GAMES`, `SETTINGS`) with `AUTO / MOTION / LUWES` generation method selection (default `Motion` + GPU Floor ON), `/proc/<pid>` liveness checks, per-game FG configuration, diagnostics export, and upstream license attribution.
- **`companion/` (`SharkGfxCompanion.apk`, 21 KB):** Pure Java, zero-`.so`, zero-`su` companion app displaying a silent persistent notification (`IMPORTANCE_DEFAULT`, no sound/vibration, visible on HyperOS status bar) with live Real/Gen/Total FPS + Lapis status and quick `Pause FG` / `Disarm` controls while an armed game session is active.
