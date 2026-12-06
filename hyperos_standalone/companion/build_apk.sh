#!/bin/sh
# SPDX-FileCopyrightText: 2026 Shark Nexus FG - HyperOS Contributors
# SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
# Builds SharkGfxCompanion.apk (< 100 KB, Pure Java, zero .so, 16 KB aligned)
set -eu

COMP_DIR="$(cd "$(dirname "$0")" && pwd)"
SDK="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
ANDROID_JAR="${ANDROID_JAR:-$SDK/platforms/android-35/android.jar}"
BT="${ANDROID_BUILD_TOOLS:-$SDK/build-tools/36.0.0}"
KEYSTORE="${SNGE_KEYSTORE:-/Users/frank/Documents/SharkSpace-HyperOS-Port/workspace/tools/shark_port.jks}"
KEY_ALIAS="${SNGE_KEY_ALIAS:-shark_port}"
KEY_PASS="${SNGE_KEY_PASS:-sharkport2026}"
OUT_APK="${1:-$COMP_DIR/build/SharkGfxCompanion.apk}"

if [ -d "/Applications/Android Studio.app/Contents/jbr/Contents/Home" ]; then
  export JAVA_HOME="/Applications/Android Studio.app/Contents/jbr/Contents/Home"
  export PATH="${JAVA_HOME}/bin:${PATH}"
fi

WORK="${COMP_DIR}/build/work"
rm -rf "$WORK"
mkdir -p "$WORK/res_flat" "$WORK/gen" "$WORK/classes" "$WORK/dex" "$(dirname "$OUT_APK")"

# 1. Compile vector drawables & link resources with aapt2
"$BT/aapt2" compile --dir "${COMP_DIR}/res" -o "$WORK/res_flat.zip"
"$BT/aapt2" link \
  -o "$WORK/res.apk" \
  -I "$ANDROID_JAR" \
  --manifest "${COMP_DIR}/AndroidManifest.xml" \
  --java "$WORK/gen" \
  --min-sdk-version 29 \
  --target-sdk-version 34 \
  "$WORK/res_flat.zip"

# 2. Compile Java sources + generated R.java
javac --release 11 -encoding UTF-8 -cp "$ANDROID_JAR" -d "$WORK/classes" \
  "$WORK/gen/com/sharknexus/fgcompanion/R.java" \
  "${COMP_DIR}/src/com/sharknexus/fgcompanion/"*.java

# 3. DEX with d8
"$BT/d8" --release --min-api 29 --lib "$ANDROID_JAR" --output "$WORK/dex" \
  "$WORK/classes/com/sharknexus/fgcompanion/"*.class

# 4. Pack classes.dex into APK, zipalign 16 KB & sign
cp "$WORK/res.apk" "$WORK/unsigned.apk"
(cd "$WORK/dex" && zip -jq "$WORK/unsigned.apk" classes.dex)
"$BT/zipalign" -P 16 -f 4 "$WORK/unsigned.apk" "$WORK/aligned.apk"
"$BT/zipalign" -c -P 16 4 "$WORK/aligned.apk"

"$BT/apksigner" sign \
  --ks "$KEYSTORE" \
  --ks-key-alias "$KEY_ALIAS" \
  --ks-pass "pass:${KEY_PASS}" \
  --key-pass "pass:${KEY_PASS}" \
  --min-sdk-version 29 \
  --v2-signing-enabled true \
  --v3-signing-enabled true \
  --v4-signing-enabled false \
  --out "$OUT_APK" \
  "$WORK/aligned.apk"
rm -f "${OUT_APK}.idsig"

"$BT/apksigner" verify --verbose --min-sdk-version 29 "$OUT_APK" | grep -E "Verifies|Verified using"
ls -lh "$OUT_APK"
