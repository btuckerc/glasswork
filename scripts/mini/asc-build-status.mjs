// Waits for an uploaded build to finish App Store Connect processing (every 30 s, up to
// ASC_PROCESS_WAIT minutes, default 30) and prints whether internal testers can install it.
// It never touches external groups: Glasswork ships to the internal group only.
// Usage: node scripts/mini/asc-build-status.mjs <build-number>
import { api } from "./asc.mjs";

const version = process.argv[2];
if (!version) { console.error("usage: asc-build-status.mjs <build-number>"); process.exit(64); }
const app = (await api("GET", "/v1/apps?filter[bundleId]=dev.btuckerc.glasswork&limit=1")).data[0];
const limit = Date.now() + Number(process.env.ASC_PROCESS_WAIT ?? 30) * 60_000;
for (;;) {
  const build = (await api("GET", `/v1/builds?filter[app]=${app.id}&filter[version]=${version}&limit=1`)).data[0];
  const state = build?.attributes.processingState ?? "NOT_FOUND";
  if (state === "VALID") {
    const detail = (await api("GET", `/v1/builds/${build.id}/buildBetaDetail`)).data.attributes;
    console.log(`Build ${version}: VALID; internal ${detail.internalBuildState}`);
    process.exit(0);
  }
  if (state === "FAILED" || state === "INVALID") { console.error(`Build ${version}: ${state}`); process.exit(1); }
  if (Date.now() > limit) { console.error(`Build ${version}: still ${state}; giving up.`); process.exit(1); }
  await new Promise((resolve) => setTimeout(resolve, 30_000));
}

