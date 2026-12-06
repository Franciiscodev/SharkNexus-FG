#!/bin/sh
# SPDX-FileCopyrightText: 2026 Shark Nexus FG - HyperOS Contributors
# SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
# One-command reproducible build for Shark Nexus FG - HyperOS Standalone ZIP
set -eu

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
FORK_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
NDK="${ANDROID_NDK_HOME:-$HOME/Library/Android/sdk/ndk/28.2.13676358}"
CMAKE="${CMAKE_BIN:-$HOME/Library/Android/sdk/cmake/3.22.1/bin/cmake}"
NINJA="${NINJA_BIN:-$HOME/Library/Android/sdk/cmake/3.22.1/bin/ninja}"
BDIR="${SCRIPT_DIR}/build_arm64"
STAGE="${SCRIPT_DIR}/dist/staging"
OUT_ZIP="${SCRIPT_DIR}/dist/SharkNexus-FG-HyperOS-v1.0.0.zip"

echo "=== 1. Compiling arm64-v8a AFME VK + GLES + Zygisk + snge_daemon ==="
"$CMAKE" -S "$SCRIPT_DIR" -B "$BDIR" -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$NINJA" \
  -DCMAKE_TOOLCHAIN_FILE="${NDK}/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-29 \
  -DCMAKE_BUILD_TYPE=Release
"$CMAKE" --build "$BDIR" --target AFME_layer VkLayer_AFME afme_zygisk snge_daemon

echo "=== 2. Building SharkGfxCompanion.apk ==="
"${SCRIPT_DIR}/companion/build_apk.sh" "${SCRIPT_DIR}/companion/build/SharkGfxCompanion.apk"

echo "=== 3. Staging Magisk/KernelSU/SukiSU Module ==="
rm -rf "$STAGE" "$OUT_ZIP"
mkdir -p \
  "$STAGE/META-INF/com/google/android" \
  "$STAGE/afme_vulkan/vulkan" \
  "$STAGE/afme_gles" \
  "$STAGE/zygisk" \
  "$STAGE/bin" \
  "$STAGE/webroot" \
  "$STAGE/system/priv-app/SharkGfxCompanion"

cp -f "${SCRIPT_DIR}/module_template/META-INF/com/google/android/update-binary" "$STAGE/META-INF/com/google/android/"
cp -f "${SCRIPT_DIR}/module_template/META-INF/com/google/android/updater-script" "$STAGE/META-INF/com/google/android/"
cp -f "${SCRIPT_DIR}/module_template/module.prop" "$STAGE/"
cp -f "${SCRIPT_DIR}/module_template/customize.sh" "$STAGE/"
cp -f "${SCRIPT_DIR}/module_template/post-fs-data.sh" "$STAGE/"
cp -f "${SCRIPT_DIR}/module_template/service.sh" "$STAGE/"
cp -f "${SCRIPT_DIR}/module_template/uninstall.sh" "$STAGE/"

cp -f "${BDIR}/libVkLayer_AFME.so" "$STAGE/afme_vulkan/vulkan/libVkLayer_AFME.so"
cp -f "${BDIR}/libAFME_layer.so" "$STAGE/afme_gles/libAFME_layer.so"
cp -f "${BDIR}/libafme_zygisk.so" "$STAGE/zygisk/arm64-v8a.so"
cp -f "${BDIR}/snge_daemon" "$STAGE/bin/snge_daemon"
cp -f "${SCRIPT_DIR}/companion/build/SharkGfxCompanion.apk" "$STAGE/system/priv-app/SharkGfxCompanion/SharkGfxCompanion.apk"
cp -f "${SCRIPT_DIR}/webroot/index.html" "${SCRIPT_DIR}/webroot/style.css" "${SCRIPT_DIR}/webroot/app.js" "$STAGE/webroot/"

chmod 0755 "$STAGE/META-INF/com/google/android/update-binary" "$STAGE/customize.sh" "$STAGE/post-fs-data.sh" "$STAGE/service.sh" "$STAGE/uninstall.sh" "$STAGE/bin/snge_daemon" "$STAGE/zygisk/arm64-v8a.so"
chmod 0644 "$STAGE/META-INF/com/google/android/updater-script" "$STAGE/module.prop" "$STAGE/afme_vulkan/vulkan/libVkLayer_AFME.so" "$STAGE/afme_gles/libAFME_layer.so" "$STAGE/system/priv-app/SharkGfxCompanion/SharkGfxCompanion.apk" "$STAGE/webroot/"*

echo "=== 4. Packaging Standalone ZIP ==="
(cd "$STAGE" && zip -r9 -q "$OUT_ZIP" .)
unzip -tq "$OUT_ZIP"
unzip -l "$OUT_ZIP"
ls -lh "$OUT_ZIP"
shasum -a 256 "$OUT_ZIP"
