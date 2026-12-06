#!/system/bin/sh
# SPDX-FileCopyrightText: 2026 Shark Nexus FG - HyperOS Contributors
# SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
# Shark Nexus FG - HyperOS Standalone Installer (Magisk / KernelSU / SukiSU Ultra)

ui_print "================================================"
ui_print "  Shark Nexus FG - HyperOS (v1.0.0 Standalone)  "
ui_print "  AFME VK OEM + GLES Zygisk | Luwes | Lapis     "
ui_print "  Adreno arm64 | 16 KB ELF | Zero Live Filters  "
ui_print "  Upstream: IRedDragonICY (framefx)             "
ui_print "  HyperOS Port: @frcdev & @Shark                "
ui_print "================================================"

if [ "$ARCH" != "arm64" ]; then
  abort "! Incompatible architecture ($ARCH). arm64 required."
fi

if [ "$API" -lt 29 ]; then
  abort "! Incompatible Android API ($API). Android 10+ (API >= 29) required."
fi

ui_print "- Device: $(getprop ro.product.model) ($(getprop ro.product.device))"
ui_print "- Android API: $API | Arch: $ARCH"

# Guard against conflict with full Shark Nexus Suite module
if [ -d /data/adb/modules/sharkspace_hyperos_port ] && [ ! -f /data/adb/modules/sharkspace_hyperos_port/disable ] && [ ! -f /data/adb/modules/sharkspace_hyperos_port/remove ]; then
  ui_print " "
  ui_print "! WARNING: Full 'Shark Nexus (HyperOS)' suite is already active."
  abort "! Disable or remove 'sharkspace_hyperos_port' before installing Shark Nexus FG standalone to avoid duplicate Vulkan OEM overlays."
fi

# Verify Snapdragon / Adreno GPU
IS_ADRENO=0
if [ -d /sys/class/kgsl/kgsl-3d0 ]; then
  IS_ADRENO=1
else
  egl_prop="$(getprop ro.hardware.egl 2>/dev/null | tr '[:upper:]' '[:lower:]')"
  hw_prop="$(getprop ro.hardware 2>/dev/null | tr '[:upper:]' '[:lower:]')"
  soc_prop="$(getprop ro.soc.manufacturer 2>/dev/null | tr '[:upper:]' '[:lower:]')"
  case "$egl_prop" in *adreno*) IS_ADRENO=1 ;; esac
  case "$hw_prop" in *qcom*|*qualcomm*) IS_ADRENO=1 ;; esac
  case "$soc_prop" in *qti*|*qualcomm*) IS_ADRENO=1 ;; esac
  case "$egl_prop" in *mali*|*powervr*|*immortalis*) IS_ADRENO=0 ;; esac
fi

if [ "$IS_ADRENO" -ne 1 ]; then
  abort "! Snapdragon / Adreno GPU required for Shark Nexus FG."
fi

choose_yes_default() {
  prompt="$1"
  ui_print " "
  ui_print "  $prompt"
  ui_print "  [Vol+] YES (default in 5s)   |   [Vol-] NO (skip)"
  if command -v timeout >/dev/null 2>&1 && command -v getevent >/dev/null 2>&1; then
    ev="$(timeout 5 getevent -lqc 1 2>/dev/null | grep -E 'KEY_VOLUMEUP|KEY_VOLUMEDOWN')"
    case "$ev" in
      *KEY_VOLUMEDOWN*)
        ui_print "  -> Skipped (Vol-)"
        return 1
        ;;
      *KEY_VOLUMEUP*)
        ui_print "  -> Selected YES (Vol+)"
        return 0
        ;;
      *)
        ui_print "  -> Timeout: Installing by default (YES)"
        return 0
        ;;
    esac
  fi
  return 0
}

if [ -d "$MODPATH/system/priv-app/SharkGfxCompanion" ]; then
  if ! choose_yes_default "Install Shark Nexus FG Companion App (21 KB — persistent AFME FPS notification)?"; then
    rm -rf "$MODPATH/system/priv-app/SharkGfxCompanion"
  fi
fi

# Permissions & SELinux labels (HyperOS 1-4 Global + China)
set_perm_recursive "$MODPATH" 0 0 0755 0644
[ -d "$MODPATH/system/priv-app" ] && set_perm_recursive "$MODPATH/system/priv-app" 0 0 0755 0644
[ -d "$MODPATH/afme_vulkan" ] && set_perm_recursive "$MODPATH/afme_vulkan" 0 0 0755 0644 u:object_r:system_lib_file:s0
[ -d "$MODPATH/afme_gles" ] && set_perm_recursive "$MODPATH/afme_gles" 0 0 0755 0644 u:object_r:system_lib_file:s0
[ -d "$MODPATH/zygisk" ] && set_perm_recursive "$MODPATH/zygisk" 0 0 0755 0755 u:object_r:system_lib_file:s0
[ -d "$MODPATH/bin" ] && set_perm_recursive "$MODPATH/bin" 0 0 0755 0755
[ -d "$MODPATH/webroot" ] && set_perm_recursive "$MODPATH/webroot" 0 0 0755 0644
[ -f "$MODPATH/post-fs-data.sh" ] && set_perm "$MODPATH/post-fs-data.sh" 0 0 0755
set_perm "$MODPATH/service.sh" 0 0 0755
[ -f "$MODPATH/uninstall.sh" ] && set_perm "$MODPATH/uninstall.sh" 0 0 0755

rm -rf /data/system/package_cache/*/SharkGfxCompanion* /data/system/package_cache/*/com.sharknexus.fgcompanion* 2>/dev/null

ui_print "------------------------------------------------"
ui_print "  Open the Module WebUI (KernelSU / SukiSU /    "
ui_print "  MMRL / KsuWebUI) to arm games & configure FG. "
ui_print "  Enable Zygisk Next / ReZygisk for GLES games. "
ui_print "================================================"
