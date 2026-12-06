#!/system/bin/sh
# SPDX-FileCopyrightText: 2026 Shark Nexus FG - HyperOS Contributors
# SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
# Shark Nexus FG - HyperOS — post-fs-data early boot stage
# 1. Mounts libVkLayer_AFME.so via tmpfs staging overlay (/dev/.afme_vk_ovl) for HyperOS 1-4 Global & China.
# 2. Installs libAFME_layer.so to /data/local/debug/gles and locks /data/misc/framefx/armed at 0700.
# 3. Registers ro.vulkan.layers.oem=libVkLayer_AFME.so via resetprop.

MODDIR="${0%/*}"

RESETPROP="/data/adb/ksu/bin/resetprop"
[ -x "$RESETPROP" ] || RESETPROP="/data/adb/magisk/resetprop"
[ -x "$RESETPROP" ] || RESETPROP="/data/adb/ap/bin/resetprop"
[ -x "$RESETPROP" ] || RESETPROP="$(command -v resetprop 2>/dev/null)"

# ─── 1. Vulkan Native Layer (tmpfs staging avoids f2fs casefold + erofs EINVAL on HyperOS 4 Global) ───
if [ -f "$MODDIR/afme_vulkan/vulkan/libVkLayer_AFME.so" ] && [ ! -f /product/lib64/vulkan/libVkLayer_AFME.so ]; then
  mkdir -p /dev/.afme_vk_ovl
  cp -af "$MODDIR/afme_vulkan/." /dev/.afme_vk_ovl/
  chmod -R 0755 /dev/.afme_vk_ovl
  find /dev/.afme_vk_ovl -type f -exec chmod 0644 {} +
  chcon -R u:object_r:system_lib_file:s0 /dev/.afme_vk_ovl 2>/dev/null
  if [ -d /product/lib64/vulkan ]; then
    mount -t overlay -o ro,lowerdir=/dev/.afme_vk_ovl/vulkan:/product/lib64/vulkan overlay /product/lib64/vulkan 2>/dev/null
  else
    mount -t overlay -o ro,lowerdir=/dev/.afme_vk_ovl:/product/lib64 overlay /product/lib64 2>/dev/null
  fi
fi

[ -x /data/adb/ksud ] && /data/adb/ksud umount remove /product/lib64 2>/dev/null
[ -x /data/adb/ksud ] && /data/adb/ksud umount remove /product/lib64/vulkan 2>/dev/null

# ─── 2. OpenGL ES Native Layer + Least-Privilege 0700 Armed Marker Directory ─────────────────────────
mkdir -p /data/local/debug/gles /data/misc/framefx/armed 2>/dev/null
chmod 0755 /data/local/debug /data/local/debug/gles /data/misc/framefx 2>/dev/null
chmod 0700 /data/misc/framefx/armed 2>/dev/null
rm -f /data/misc/framefx/armed/* 2>/dev/null

if [ -f "$MODDIR/afme_gles/libAFME_layer.so" ]; then
  cp -f "$MODDIR/afme_gles/libAFME_layer.so" /data/local/debug/gles/libAFME_layer.so 2>/dev/null
  chmod 0644 /data/local/debug/gles/libAFME_layer.so 2>/dev/null
  chcon u:object_r:system_lib_file:s0 /data/local/debug/gles/libAFME_layer.so 2>/dev/null
fi

# ─── 3. Register Implicit OEM Vulkan Layer & Safe Boot Props ──────────────────────────────────────────
if [ -n "$RESETPROP" ] && [ -f /product/lib64/vulkan/libVkLayer_AFME.so ]; then
  cur_oem="$("$RESETPROP" ro.vulkan.layers.oem 2>/dev/null)"
  case "$cur_oem" in
    *libVkLayer_AFME.so*) ;;
    "") "$RESETPROP" ro.vulkan.layers.oem "libVkLayer_AFME.so" ;;
    *)  "$RESETPROP" ro.vulkan.layers.oem "${cur_oem}:libVkLayer_AFME.so" ;;
  esac
fi

if [ -n "$RESETPROP" ]; then
  "$RESETPROP" debug.vulkan.layers ""
  "$RESETPROP" debug.gles.layers ""
  "$RESETPROP" persist.sys.afme.enable "0"
  "$RESETPROP" persist.sys.afme.app ""
  "$RESETPROP" persist.sys.afme.session "0"
  "$RESETPROP" persist.sys.afme.filter "0"
  "$RESETPROP" persist.sys.afme.filter.live "0"
  "$RESETPROP" persist.sys.afme.lut "0"
  "$RESETPROP" persist.sys.afme.depth_fx "0"
fi
