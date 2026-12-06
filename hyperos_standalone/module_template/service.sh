#!/system/bin/sh
# SPDX-FileCopyrightText: 2026 Shark Nexus FG - HyperOS Contributors
# SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
# Shark Nexus FG - HyperOS — late-start boot service

MODDIR="${0%/*}"

[ -x /data/adb/ksud ] && /data/adb/ksud umount remove /product/lib64 2>/dev/null
[ -x /data/adb/ksud ] && /data/adb/ksud umount remove /product/lib64/vulkan 2>/dev/null
[ -d /data/misc/framefx/armed ] && chmod 0700 /data/misc/framefx/armed 2>/dev/null

if [ -f "$MODDIR/afme_gles/libAFME_layer.so" ] && [ ! -f /data/local/debug/gles/libAFME_layer.so ]; then
  mkdir -p /data/local/debug/gles /data/misc/framefx/armed 2>/dev/null
  chmod 0755 /data/local/debug /data/local/debug/gles /data/misc/framefx 2>/dev/null
  chmod 0700 /data/misc/framefx/armed 2>/dev/null
  cp -f "$MODDIR/afme_gles/libAFME_layer.so" /data/local/debug/gles/libAFME_layer.so 2>/dev/null
  chmod 0644 /data/local/debug/gles/libAFME_layer.so 2>/dev/null
  chcon u:object_r:system_lib_file:s0 /data/local/debug/gles/libAFME_layer.so 2>/dev/null
fi

while [ "$(getprop sys.boot_completed)" != "1" ]; do
  sleep 2
done
sleep 4

# Start lightweight C++20 snge_daemon immediately
if [ -f "$MODDIR/bin/snge_daemon" ]; then
  chmod 0755 "$MODDIR/bin/snge_daemon" 2>/dev/null
  if command -v nohup >/dev/null 2>&1; then
    nohup "$MODDIR/bin/snge_daemon" </dev/null >/dev/null 2>&1 &
  else
    "$MODDIR/bin/snge_daemon" </dev/null >/dev/null 2>&1 &
  fi
fi

# Grant notification & background permissions to Companion App (if installed)
COMP_PKG="com.sharknexus.fgcompanion"
if pm path "$COMP_PKG" >/dev/null 2>&1; then
  pm grant "$COMP_PKG" android.permission.POST_NOTIFICATIONS 2>/dev/null
  appops set "$COMP_PKG" RUN_IN_BACKGROUND allow 2>/dev/null
  appops set "$COMP_PKG" RUN_ANY_IN_BACKGROUND allow 2>/dev/null
  am set-standby-bucket "$COMP_PKG" active >/dev/null 2>&1
  cmd deviceidle whitelist "+$COMP_PKG" >/dev/null 2>&1
fi
