#!/bin/bash
# From Linux: render a fixture photo with the Metal renderer in the iOS simulator and with the CPU
# ReferenceRenderer on the Mini, then fail if they differ by more than LIMIT (mean 8-bit abs diff).
#   scripts/mini/oracle-compare.sh [lens] [stop] [focus_m] [equiv|real]
# Fixture: a 4:3 photo at ~/gw-fixtures/example.jpg on the Mini (the simulator can't read external volumes).
# Run scripts/mini/sync-and-build.sh sim first.
set -euo pipefail
LENS=${1:-planar-50} STOP=${2:-1.4} FOCUS=${3:-11.19} MAPPING=${4:-equiv} LIMIT=${LIMIT:-4}
"$(dirname "$0")/sync.sh"
ssh "${MINI:-mini}" LENS="$LENS" STOP="$STOP" FOCUS="$FOCUS" MAPPING="$MAPPING" LIMIT="$LIMIT" zsh -l <<'R'
set -euo pipefail
F=~/gw-fixtures; OUT=~/src/glasswork/build/oracle; mkdir -p $OUT
cd ~/src/glasswork/Tools/oracle && swift build -c release -q
ORACLE=~/src/glasswork/Tools/oracle/.build/release/oracle
if [ ! -f $F/example-invdepth.bin ]; then
  xcrun coremlcompiler compile ~/src/glasswork/Resources/Models/depthpro2-b_768x1024_w1.mlpackage $OUT >/dev/null
  $ORACLE depth $OUT/depthpro2-b_768x1024_w1.mlmodelc $F/example.jpg $F/example-invdepth.bin
fi
UD=${SIM_UDID:-$(xcrun simctl list devices available -j | python3 -c 'import json,sys
d=json.load(sys.stdin)["devices"]
print(next(x["udid"] for v in d.values() for x in v if x["deviceTypeIdentifier"].endswith("iPhone-17-Pro")))')}
xcrun simctl boot $UD 2>/dev/null || true; xcrun simctl bootstatus $UD -b >/dev/null
xcrun simctl install $UD ~/src/glasswork/build/DerivedData/Build/Products/Debug-iphonesimulator/Glasswork.app
LOG=$OUT/launch.log; : > $LOG
xcrun simctl launch --console-pty --terminate-running-process $UD dev.btuckerc.glasswork \
  -GWFixture $F/example.jpg -GWInvDepth $F/example-invdepth.bin -GWLens $LENS -GWStop $STOP \
  -GWMapping $MAPPING -GWFocusMeters $FOCUS -GWColor native > $LOG 2>&1 &
until grep -aq "GW depth_png\|GW error" $LOG; do sleep 2; done
grep -a "GW error" $LOG && exit 1
grep -a "GW depth_ms" $LOG
cp "$(xcrun simctl get_app_container $UD dev.btuckerc.glasswork data)/Documents/GW-render.png" $OUT/gpu.png
$ORACLE render $F/example.jpg $F/example-invdepth.bin ~/src/glasswork/Resources/PSF $LENS $STOP $FOCUS $MAPPING $OUT/reference.png
$ORACLE diff $OUT/gpu.png $OUT/reference.png $LIMIT
R
