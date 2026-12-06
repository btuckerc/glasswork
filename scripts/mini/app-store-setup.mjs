// One-time (idempotent) App Store Connect setup for Glasswork, run on the Mini:
//   node scripts/mini/app-store-setup.mjs
// Registers the bundle id, makes sure the app record exists (created by fastlane `produce`
// with the Apple ID session from apple-login.sh, since the API can't create apps), keeps its
// App Store name in step, recreates the App Store provisioning profile and installs it for
// Xcode, and makes sure an internal TestFlight group exists holding only the testerEmails allowlist.
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { api } from "./asc.mjs";
import { assertTesterScope, removeStrays, testerEmails } from "./testers.mjs";

const bundleId = "dev.btuckerc.glasswork";
// The home-screen name is "Glasswork" (CFBundleDisplayName).
const appName = process.env.APP_NAME ?? "Glasswork: Lens Emulation";
const profileName = "Glasswork App Store";
const groupName = "Internal";
const signing = process.env.SIGNING_DIR ?? `${homedir()}/.herdwick-signing`;

let bundle = (await api("GET", `/v1/bundleIds?filter[identifier]=${bundleId}`)).data
  .find((candidate) => candidate.attributes.identifier === bundleId);
if (!bundle) {
  bundle = (await api("POST", "/v1/bundleIds", {
    data: { type: "bundleIds", attributes: { identifier: bundleId, name: "Glasswork", platform: "IOS" } },
  })).data;
  console.log(`Registered ${bundleId}`);
}

const findApp = async () => (await api("GET", `/v1/apps?filter[bundleId]=${bundleId}`)).data[0];
let app = await findApp();
if (!app) {
  // The API can't create apps; fastlane does it through the Apple ID session that
  // apple-login.sh keeps (about a month). The env file is shell-quoted, so let the shell read it.
  const envFile = `${signing}/apple-id.env`;
  if (!existsSync(envFile)) throw new Error(`No ${envFile}; run apple-login.sh in a terminal first`);
  execFileSync("bash", ["-c", `set -a; . "$0"; set +a; exec fastlane produce create --username "$FASTLANE_USER" \
    --app_identifier ${bundleId} --app_name "$1" --sku glasswork --language en-US --app_version 1.0 --skip_devcenter`,
    envFile, appName], {
    stdio: ["ignore", "inherit", "inherit"],
    env: { ...process.env, PATH: `/opt/homebrew/bin:${process.env.PATH}`, FASTLANE_SKIP_UPDATE_CHECK: "1", FASTLANE_HIDE_CHANGELOG: "1" },
  });
  app = await findApp();
  if (!app) throw new Error("App record still missing after fastlane produce");
}

// The App Store name lives on the app info's en-US localization.
const info = (await api("GET", `/v1/apps/${app.id}/appInfos`)).data[0];
const local = (await api("GET", `/v1/appInfos/${info.id}/appInfoLocalizations`)).data
  .find((l) => l.attributes.locale === "en-US");
if (local.attributes.name !== appName) {
  await api("PATCH", `/v1/appInfoLocalizations/${local.id}`, {
    data: { type: "appInfoLocalizations", id: local.id, attributes: { name: appName } },
  });
}
console.log(`App ${appName} (${app.id})`);

const certificates = (await api("GET", "/v1/certificates?filter[certificateType]=DISTRIBUTION")).data;
if (certificates.length === 0) throw new Error("No Apple Distribution certificate");
for (const old of (await api("GET", `/v1/profiles?filter[name]=${encodeURIComponent(profileName)}`)).data) {
  await api("DELETE", `/v1/profiles/${old.id}`);
}
const profile = (await api("POST", "/v1/profiles", {
  data: {
    type: "profiles",
    attributes: { name: profileName, profileType: "IOS_APP_STORE" },
    relationships: {
      bundleId: { data: { type: "bundleIds", id: bundle.id } },
      certificates: { data: certificates.map(({ id }) => ({ type: "certificates", id })) },
    },
  },
})).data;
const directory = `${homedir()}/Library/Developer/Xcode/UserData/Provisioning Profiles`;
mkdirSync(directory, { recursive: true });
writeFileSync(`${directory}/${profile.attributes.uuid}.mobileprovision`, Buffer.from(profile.attributes.profileContent, "base64"));
console.log(`${profileName}: ${profile.attributes.uuid}`);

let group = (await api("GET", `/v1/apps/${app.id}/betaGroups`)).data.find((g) => g.attributes.isInternalGroup);
if (!group) {
  group = (await api("POST", "/v1/betaGroups", {
    data: {
      type: "betaGroups",
      attributes: { name: groupName, isInternalGroup: true, hasAccessToAllBuilds: true },
      relationships: { app: { data: { type: "apps", id: app.id } } },
    },
  })).data;
  console.log(`Created internal group ${groupName}`);
}
const users = (await api("GET", "/v1/users?limit=50")).data;
const testers = (await api("GET", `/v1/betaGroups/${group.id}/betaTesters?limit=200`)).data;
await removeStrays(app.id);
const have = new Set(testers.map((t) => t.attributes.email?.toLowerCase()));
for (const user of users) {
  const email = user.attributes.username?.toLowerCase();
  if (!email || have.has(email) || !testerEmails.has(email)) continue;
  // A user limited to some apps can only test the ones they can see.
  if (!user.attributes.allAppsVisible) {
    await api("POST", `/v1/users/${user.id}/relationships/visibleApps`, { data: [{ type: "apps", id: app.id }] });
  }
  try {
    await api("POST", "/v1/betaTesters", {
      data: {
        type: "betaTesters",
        attributes: { email, firstName: user.attributes.firstName, lastName: user.attributes.lastName },
        relationships: { betaGroups: { data: [{ type: "betaGroups", id: group.id }] } },
      },
    });
    console.log(`Added ${email} to ${group.attributes.name}`);
  } catch (error) {
    // Users whose role doesn't allow internal testing are refused with a 409.
    console.log(`Skipped ${email}: ${error.message}`);
  }
}
// Adding a tester to a new app's group doesn't email them; without an invitation the app never
// shows up in their TestFlight.
for (const tester of (await api("GET", `/v1/betaGroups/${group.id}/betaTesters?limit=200`)).data) {
  if (tester.attributes.state !== "NOT_INVITED" || !testerEmails.has(tester.attributes.email?.toLowerCase())) continue;
  try {
    await api("POST", "/v1/betaTesterInvitations", {
      data: {
        type: "betaTesterInvitations",
        relationships: {
          app: { data: { type: "apps", id: app.id } },
          betaTester: { data: { type: "betaTesters", id: tester.id } },
        },
      },
    });
  } catch (error) {
    // Before the first build is processed Apple refuses invitations; rerun after the upload.
    if (error.status !== 409 || !/installable build/i.test(error.message)) throw error;
    console.log(`Invite for ${tester.attributes.email} waits for a processed build; rerun after upload.`);
    continue;
  }
  console.log(`Invited ${tester.attributes.email}`);
}
await assertTesterScope(app.id);
console.log(`Tester scope OK: ${[...testerEmails].join(", ")}`);
