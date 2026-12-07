#!/system/bin/sh
# SPDX-FileCopyrightText: 2026 Shark Nexus FG - HyperOS Contributors
# SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
# Clean uninstall cleanup for Shark Nexus FG - HyperOS

if [ -f /dev/.snge/supervisor.pid ]; then
  kill -TERM "$(cat /dev/.snge/supervisor.pid 2>/dev/null)" 2>/dev/null
fi
if [ -f /dev/.snge/snge_daemon.pid ]; then
  kill -TERM "$(cat /dev/.snge/snge_daemon.pid 2>/dev/null)" 2>/dev/null
fi
rm -rf /dev/.snge /dev/.afme_vk_ovl 2>/dev/null
rm -f /data/local/debug/gles/libAFME_layer.so 2>/dev/null
rm -rf /data/misc/framefx/armed 2>/dev/null
rm -rf /data/system/package_cache/*/SharkGfxCompanion* /data/system/package_cache/*/com.sharknexus.fgcompanion* 2>/dev/null

RESETPROP="/data/adb/ksu/bin/resetprop"
[ -x "$RESETPROP" ] || RESETPROP="/data/adb/magisk/resetprop"
[ -x "$RESETPROP" ] || RESETPROP="/data/adb/ap/bin/resetprop"
[ -x "$RESETPROP" ] || RESETPROP="$(command -v resetprop 2>/dev/null)"
if [ -n "$RESETPROP" ]; then
  "$RESETPROP" persist.sys.afme.enable "0"
  "$RESETPROP" persist.sys.afme.app ""
  "$RESETPROP" persist.sys.afme.session "0"
fi
