// The TestFlight tester allowlist and its enforcement, shared by app-store-setup.mjs (which
// cleans every group) and asc-ready.mjs (which refuses to upload unless the scope is clean).
import { existsSync, readFileSync } from "node:fs";
import { homedir } from "node:os";
import { api } from "./asc.mjs";

const signingDir = process.env.SIGNING_DIR ?? `${homedir()}/.herdwick-signing`;
const testersFile = `${signingDir}/glasswork-testers`;

function loadTesterEmails() {
  const raw = process.env.GLASSWORK_TESTERS
    ?? (existsSync(testersFile) ? readFileSync(testersFile, "utf8") : "");
  const emails = new Set(
    raw
      .split(/[\r\n,]+/)
      .map((entry) => entry.trim())
      .filter((entry) => entry && !entry.startsWith("#"))
      .map((entry) => entry.toLowerCase()),
  );
  if (emails.size === 0) {
    throw new Error(
      `No TestFlight testers configured; set GLASSWORK_TESTERS or list one email per line in ${testersFile}`,
    );
  }
  return emails;
}

export const testerEmails = loadTesterEmails();

const allowed = (tester) => testerEmails.has(tester.attributes.email?.toLowerCase());
const groupsOf = async (appId) => (await api("GET", `/v1/apps/${appId}/betaGroups?limit=200`)).data;
const membersOf = async (groupId) => (await api("GET", `/v1/betaGroups/${groupId}/betaTesters?limit=200`)).data;

/** Removes every non-allowlisted tester from every beta group of the app. */
export async function removeStrays(appId) {
  for (const group of await groupsOf(appId)) {
    const strays = (await membersOf(group.id)).filter((t) => !allowed(t));
    if (!strays.length) continue;
    await api("DELETE", `/v1/betaGroups/${group.id}/relationships/betaTesters`, {
      data: strays.map((t) => ({ type: "betaTesters", id: t.id })),
    });
    console.log(`Removed ${strays.map((t) => t.attributes.email).join(", ")} from ${group.attributes.name}`);
  }
}

/** Throws unless the app has no external group and every member of every group is allowlisted. */
export async function assertTesterScope(appId) {
  for (const group of await groupsOf(appId)) {
    if (!group.attributes.isInternalGroup) throw new Error(`External TestFlight group "${group.attributes.name}" exists; Glasswork is internal-only`);
    const strays = (await membersOf(group.id)).filter((t) => !allowed(t));
    if (strays.length) throw new Error(`Group "${group.attributes.name}" has non-allowlisted testers: ${strays.map((t) => t.attributes.email).join(", ")}; run app-store-setup.mjs`);
  }
}
