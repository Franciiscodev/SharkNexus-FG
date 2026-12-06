# Credits & Third-Party Attribution

**Shark Nexus FG — HyperOS Standalone Edition** is a free, noncommercial community derivative work built upon the work of upstream open-source and source-available authors.

## Upstream Projects & Licenses

| Component | Author / Maintainer | Upstream Repository | License | Location in Repo |
| :--- | :--- | :--- | :--- | :--- |
| **framefx** (`lapis/`, `luwes/shaders/`) | **IRedDragonICY** (`Yasvara`) | [Yasvara/android_frameworks_libs_framefx](https://github.com/Yasvara/android_frameworks_libs_framefx) | **IRedDragonICY Noncommercial Copyleft License 1.0** (`LicenseRef-IRedDragonICY-NC-1.0`) — see [LICENSE](LICENSE) | Root (`lapis/`, `luwes/`, branch `yasvara-17.0` untouched) |
| **AFME** (Adreno Frame Motion Engine) | **IRedDragonICY** | AFME by IRedDragonICY (Yasvara / Android Frame Motion Engine) | **Apache-2.0** (`afme_core.h`, `afme_core.cpp`, `afme_filter.h`, `afme_layer.cpp`) and **GPL-3.0-or-later** (`afme_vk_layer.cpp`) — headers kept intact | [`third_party/afme/`](third_party/afme/) |
| **Qualcomm SGSR Shaders** | Qualcomm Innovation Center, Inc. | Qualcomm Snapdragon GSR SDK | **BSD-3-Clause** — see [`luwes/shaders/SGSR-LICENSE.txt`](luwes/shaders/SGSR-LICENSE.txt) | `luwes/shaders/` |
| **MobFGSR-derived shaders** | MobFGSR upstream authors | Referenced in [`third_party/afme/README.md`](third_party/afme/README.md) | Upstream MIT/BSD-style attribution retained | `third_party/afme/` |
| **Zygisk Module API (`zygisk.hpp`)** | John "topjohnwu" Wu | [topjohnwu/Magisk](https://github.com/topjohnwu/Magisk) | Permissive ISC-style license (header preserved verbatim) | [`hyperos_standalone/layers/port/zygisk/zygisk.hpp`](hyperos_standalone/layers/port/zygisk/zygisk.hpp) |

## HyperOS Standalone Port Maintainers

- **@frcdev** & **@Shark** — Stock HyperOS 1–4 Global & China packaging, `tmpfs` Vulkan OEM overlay staging, Zygisk GLES layer loader bridge, Lapis Vulkan recorder/depth adapters, zero-fork C++20 `snge_daemon`, offline WebUI, and 21 KB Companion app (`hyperos_standalone/`).

## Unofficial Interoperability Notice (Black Shark / JoyUI & HyperOS)

- **Black Shark / JoyUI:** This project is an **unofficial** community port and visual tribute inspired by Black Shark's `IR4S`/`GXD` gaming UI aesthetic for interoperability with the Shark Nexus HyperOS ecosystem. It is **not** affiliated with, endorsed by, or maintained by Black Shark Technology Co., Ltd. No proprietary Black Shark APKs, framework JARs, or vendor binaries are included in this standalone module.
- **HyperOS / MIUI:** HyperOS is a trademark of Xiaomi Corporation. All references are strictly descriptive of target OS compatibility.
- **Upstream Trademarks (`LICENSE` §9):** The names `"IRedDragonICY"` and `"Yasvara"` are used strictly for copyright and license attribution required under `LICENSE` §4 and Apache-2.0 §4.

## Compliance Notes

- **Complete Source & History:** Upstream branch `yasvara-17.0` and its full git commit history are preserved untouched; all standalone HyperOS work is isolated on branch `hyperos-standalone` inside `hyperos_standalone/`, `third_party/afme/`, and root documentation (`README_HYPEROS.md`, `NOTICE`, `CREDITS.md`, `CHANGES.md`).
- **State Changes:** Every modification to upstream AFME files is tagged inline with `// [SHARK-PATCH]` / `#ifdef SHARK_HYPEROS_PORT` / `#ifdef SHARK_DISABLE_LIVE_FILTERS` and documented chronologically in [`CHANGES.md`](CHANGES.md).
- **Noncommercial & No Cheats (`LICENSE` §2–§3):** Strictly noncommercial and strictly limited to GPU frame generation, spatial/temporal upscaling, HUD-clean compositing, and live FPS telemetry. No memory trainers, gameplay modifiers, or anti-cheat bypasses are included or permitted.
- **Licensor Notification (`LICENSE` §5):** Upstream author **IRedDragonICY** is notified prior to any public release, including explicit confirmation regarding the per-file license headers in `third_party/afme/`.
