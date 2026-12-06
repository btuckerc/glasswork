#!/bin/bash
# From Linux: copy the working tree to the Mini, generate the project and build.
#   scripts/mini/sync-and-build.sh            # simulator build (compile check)
#   scripts/mini/sync-and-build.sh testflight # archive and upload to TestFlight
# The depth model (Resources/Models, gitignored; see AGENTS.md) and the PSF bank
# (Resources/PSF, from Tools/optics) must exist first.
# Signing reuses the team's setup on the Mini (see Herdwick's sync-and-build.sh): the Apple
# Distribution identity in the herdwick-build keychain, the ASC key ids in
# $SIGNING_DIR/asc.env, and the "Glasswork App Store" profile from app-store-setup.mjs.
set -euo pipefail
MODE=${1:-sim}
case "$MODE" in sim|testflight) ;; *) echo "usage: $0 [sim|testflight]" >&2; exit 64 ;; esac
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
for f in Resources/Models/depthpro2-b_768x1024_w1.mlpackage Resources/Models/depthpro2-b_1024x768_w1.mlpackage Resources/PSF/manifest.json; do
  [ -e "$ROOT/$f" ] || { echo "missing $f (see AGENTS.md)" >&2; exit 1; }
done
grep -q '"version": 2' "$ROOT/Resources/PSF/manifest.json" || { echo "Resources/PSF is not a v2 bank: run optics.build (see AGENTS.md)" >&2; exit 1; }
"$(dirname "$0")/sync.sh"
HOST=${MINI:-mini}

ssh "$HOST" MODE="$MODE" ASC_KEY_ID="${ASC_KEY_ID:-}" ASC_ISSUER_ID="${ASC_ISSUER_ID:-}" GLASSWORK_TESTERS="$(printf '%q' "${GLASSWORK_TESTERS:-}")" zsh -l <<'EOF'
set -euo pipefail
cd ~/src/glasswork
SIGNING_DIR=${SIGNING_DIR:-$HOME/.herdwick-signing}
xcodegen generate --quiet
if [ "$MODE" = sim ]; then
  xcodebuild -project Glasswork.xcodeproj -scheme Glasswork -destination 'generic/platform=iOS Simulator' \
    -derivedDataPath build/DerivedData build | xcbeautify --quiet
  exit
fi
KC=~/Library/Keychains/herdwick-build.keychain-db
KCP=$(< "$SIGNING_DIR/keychain-pass")
security unlock-keychain -p "$KCP" "$KC"
allow_codesign() { security set-key-partition-list -S apple-tool:,apple:,codesign: -s -k "$KCP" "$KC" >/dev/null 2>&1 || true; }
allow_codesign
if [ -z "$ASC_KEY_ID" ] || [ -z "$ASC_ISSUER_ID" ]; then
  source "$SIGNING_DIR/asc.env"
fi
export ASC_KEY_ID ASC_ISSUER_ID
if [ -n "${GLASSWORK_TESTERS:-}" ]; then
  export GLASSWORK_TESTERS
else
  unset GLASSWORK_TESTERS
fi
node scripts/mini/asc-ready.mjs
AUTH=(-authenticationKeyID "$ASC_KEY_ID" -authenticationKeyIssuerID "$ASC_ISSUER_ID"
      -authenticationKeyPath "$HOME/.appstoreconnect/private_keys/AuthKey_$ASC_KEY_ID.p8")
BUILD=$(date +%Y%m%d%H%M)
rm -rf build/Glasswork.xcarchive build/export
xcodebuild -project Glasswork.xcodeproj -scheme Glasswork -destination 'generic/platform=iOS' \
  -archivePath build/Glasswork.xcarchive -derivedDataPath build/DerivedData \
  CURRENT_PROJECT_VERSION="$BUILD" archive | xcbeautify --quiet
cat > build/ExportOptions.plist <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>method</key><string>app-store-connect</string>
  <key>destination</key><string>upload</string>
  <key>teamID</key><string>7F3KV9WTNW</string>
  <key>manageAppVersionAndBuildNumber</key><false/>
  <key>signingStyle</key><string>manual</string>
  <key>signingCertificate</key><string>Apple Distribution</string>
  <key>provisioningProfiles</key><dict>
    <key>dev.btuckerc.glasswork</key><string>Glasswork App Store</string>
  </dict>
</dict></plist>
PLIST
allow_codesign
xcodebuild -exportArchive -archivePath build/Glasswork.xcarchive -exportOptionsPlist build/ExportOptions.plist \
  -exportPath build/export "${AUTH[@]}" | xcbeautify --quiet
echo "Uploaded build $BUILD"
node scripts/mini/asc-build-status.mjs "$BUILD"
EOF
