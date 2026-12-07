# Shark Nexus FG — HyperOS Standalone Edition

> **Upstream Attribution & License:** This repository is a clean git fork of **`framefx`** by **IRedDragonICY** (`Yasvara/android_frameworks_libs_framefx`), preserving all original commit history, authorship, copyright headers, and the unmodified [`LICENSE`](LICENSE) (**IRedDragonICY Noncommercial Copyleft License 1.0**, `LicenseRef-IRedDragonICY-NC-1.0`).
>
> Third-party AFME sources are isolated in [`third_party/afme/`](third_party/afme/) with their original copyright and license headers preserved intact. See [`NOTICE`](NOTICE), [`CREDITS.md`](CREDITS.md), and [`CHANGES.md`](CHANGES.md) for complete third-party attribution, unofficial Black Shark interoperability notice, and the chronological list of changes.
>
> This derivative work is **100% free, open-source, and noncommercial**, built strictly for GPU Frame Generation, upscaling, and live telemetry on stock HyperOS devices.

## What Was Added in This Fork (`hyperos_standalone/`)

All HyperOS standalone additions live strictly inside `hyperos_standalone/` and `third_party/afme/` while keeping upstream branch `yasvara-17.0` untouched:

1. **Filter-Free AFME Vulkan OEM + OpenGL ES Layers (`third_party/afme/`, `hyperos_standalone/layers/port/`, `CMakeLists.txt`):**
   - Upstream AFME sources are isolated in [`third_party/afme/`](third_party/afme/) with original `Apache-2.0` / `GPL-3.0-or-later` headers intact; changes are documented in [`CHANGES.md`](CHANGES.md).
   - Built with `-DSHARK_DISABLE_LIVE_FILTERS=1` (`hyperos_standalone/layers/port/afme_filter_stub.cpp`) — **zero Live Filters, zero 3D LUT, zero DepthFX**.
   - Retains **AFME 1.0 (`Extrapolate` + `MobFGSR`)**, **upstream Luwes GLES 3.2 Compute Optical Flow**, **upstream Rust Lapis HUD-Clean (Vulkan)**, **SGSR 1 & 2 Temporal**, **Anisotropic Filtering (`2×–16×`)**, **LOD Bias**, **Game VRS**, **VRS FG**, **HUD Mask**, and **Anti-Ghost**.
   - HyperOS 1–4 Global & China safe injection: `tmpfs` staging (`/dev/.afme_vk_ovl`) for `/product/lib64/vulkan` (`ro.vulkan.layers.oem=libVkLayer_AFME.so`) + Zygisk `preAppSpecialize()` reading `/data/misc/framefx/armed/<uid>` (`0700 root:root`, least-privilege isolation) with immediate `PR_SET_DUMPABLE=0` restoration inside `AndroidGLESLayer_Initialize()`.
   - Pure `arm64-v8a`, `16 KB ELF` page-aligned (`-Wl,-z,max-page-size=16384`), stripped.
2. **Lightweight Native C++20 Daemon (`hyperos_standalone/daemon/` → `bin/snge_daemon`):**
   - Zero-fork `/proc/<pid>/cmdline` armed-game detection (including multi-process apps such as `:workload`), `/data/misc/framefx/armed/<uid>` reconciliation, optional Adreno GPU devfreq floor, `flock` singleton + `SIGHUP`-immune supervisor, and `/dev/socket/logdr` streaming `AFME-STATS` (`pid=` server-side filter for single-process games, `logger_entry.uid` filter for multi-process apps).
   - Atomically mirrors status to `/dev/.snge/status.json` (WebUI) and `/data/user/0/com.sharknexus.fgcompanion/files/gfx_state` via `fsetxattr("security.selinux")`.
3. **Black Shark `IR4S`/`GXD` Offline WebUI (`hyperos_standalone/webroot/`):**
   - 100% offline KernelSU / SukiSU Ultra / KsuWebUI / MMRL interface (`STATUS`, `GAMES`, `SETTINGS`) with live Real/Gen/Total FPS + Lapis HUD, per-game arming & tuning, Companion controls, and diagnostics export.
4. **Ultra-Lightweight Dedicated Companion App (`hyperos_standalone/companion/` → `SharkGfxCompanion.apk`, ~21 KB):**
   - Pure Java, zero external libraries, zero `.so`, zero `su` prompts.
   - Sleeps completely (`0% CPU / 0 MB RAM`) when idle; wakes on armed game session to show a silent persistent notification with live **Real / Gen / Total FPS + Lapis status** and quick **`Pause FG` / `Disarm`** actions.

## Building from Source

Requirements: Android NDK 28+, CMake 3.22+, Ninja, Rust (`aarch64-linux-android` target), Android SDK `build-tools` (`aapt2`, `d8`, `zipalign`, `apksigner`), JDK 11+.

```sh
./hyperos_standalone/build_module.sh
```

Output: `hyperos_standalone/dist/SharkNexus-FG-HyperOS-v1.0.0.zip` (`~667 KB`).

## Installation

1. Flash `SharkNexus-FG-HyperOS-v1.0.0.zip` in **KernelSU / SukiSU Ultra / Magisk / APatch** (Snapdragon/Adreno `arm64`, Android 10–17 / HyperOS 1–4).
2. Enable **Zygisk Next / ReZygisk** for OpenGL ES games.
3. Open the module **WebUI** (or **KsuWebUI Standalone / MMRL** on Magisk) to arm games and tune per-game settings.

## Roadmap

- **v1.0.0:** AFME 1.0 + Luwes Flow + Lapis HUD-Clean + SGSR 1/2 + WebUI + 21 KB Companion.
- **v1.1.0 (Phase B):** Optional native **AFME 2.0** Vulkan backend (`luwes/afme.{h,cpp}` via `libframeestimationVK.so` + `VK_NV_optical_flow`) with automatic fallback to AFME 1.0 / Luwes Flow.
