/**
 * Generated regions of README.md.
 *
 * Small on purpose. The README is the one document that gets rewritten
 * wholesale rather than edited, and a marker pair only survives an edit - so
 * the generated surface is kept to identity, screenshots, configuration,
 * features, and documentation links. The workflow prose is handwritten.
 */
import { table } from "./context.mjs";

const SIGNUP = "https://www.backblaze.com/sign-up/ai-cloud-storage";

function header(ctx) {
  return [
    `# ${ctx.name}`,
    "",
    `${ctx.tagline} ${ctx.purpose}`,
    "",
    `The sample reads and writes through the [Backblaze B2](${ctx.link(SIGNUP)}) S3-compatible API.`,
  ].join("\n");
}

/**
 * Screenshots, and nothing at all when there are none.
 *
 * An empty `screenshots` array is the scaffolding case: a fresh app has not
 * taken its own screenshots yet and deletes the kit's, and an embed pointing
 * at a deleted PNG fails the doc-link check. So no embeds, no heading, and
 * (below) no `demo-image` on the deploy button.
 */
function screenshots(ctx) {
  const blocks = [];

  if (ctx.screenshots.length > 0) {
    for (const shot of ctx.screenshots) {
      blocks.push(shot.caption, "", `![${shot.alt}](${shot.path})`, "");
    }
  }

  if (ctx.deploys("vercel")) {
    blocks.push(
      "> **Deploy your own in one click** → [Deploy to Vercel](infra/vercel/README.md). One project, one origin, no CORS to wire up.",
      "",
    );
  }

  return blocks.join("\n").trimEnd();
}

function credentials(ctx) {
  return [
    "Set the following values in `.env`:",
    ...ctx.requiredVars.map(
      (variable) => `- \`${variable.name}\` - ${variable.note}`,
    ),
    "",
    "Set `ALLOWED_KEY_PREFIX=litdata/` to scope the Files page to the key's prefix.",
  ].join("\n");
}

function coreFeatures(ctx) {
  return ctx.features
    .map((feature) => `- [${feature.title}](${feature.doc}) - ${feature.summary}`)
    .join("\n");
}

const DOC_MAP_ROWS = [
  ["[AGENTS.md](AGENTS.md)", "Agent table of contents - start here"],
  ["[ARCHITECTURE.md](ARCHITECTURE.md)", "System layout, layering, data flows"],
  ["[docs/commands.md](docs/commands.md)", "Terminal workflow, developer commands and deployment"],
  ["[docs/evidence.md](docs/evidence.md)", "Byte integrity, benchmark accounting and storage attribution"],
  ["[docs/design-system.md](docs/design-system.md)", "Design tokens, primitives, loader, error/empty states"],
  ["[docs/app-workflows.md](docs/app-workflows.md)", "User journeys"],
  ["[docs/dev-workflows.md](docs/dev-workflows.md)", "Engineering workflows, command index, releases"],
  ["[docs/verification.md](docs/verification.md)", "What each gate checks, and failure recovery"],
  ["[docs/frontend-conventions.md](docs/frontend-conventions.md)", "Frontend conventions, screens, data fetching"],
  ["[docs/SECURITY.md](docs/SECURITY.md)", "Security principles"],
  ["[docs/RELIABILITY.md](docs/RELIABILITY.md)", "Reliability expectations"],
  ["[docs/api/openapi.json](docs/api/openapi.json)", "The checked-in API contract the client seam is generated from"],
];

const TARGET_LABEL = { vercel: "Vercel deployment contract", railway: "Railway delivery contract" };

function documentationMap(ctx) {
  const rows = [
    DOC_MAP_ROWS[0],
    DOC_MAP_ROWS[1],
    ["[docs/features/](docs/features/)", `Feature docs (${ctx.features.map((feature) => feature.title.toLowerCase()).join(", ")})`],
    ...DOC_MAP_ROWS.slice(2),
    ...ctx.deployment_targets.map((target) => [
      `[infra/${target}/README.md](infra/${target}/README.md)`,
      TARGET_LABEL[target] ?? `${target} delivery contract`,
    ]),
    ["[docs/exec-plans/](docs/exec-plans/)", "Execution plans, tech debt, and the sample manifest"],
  ];

  return table(["Doc", "Purpose"], rows);
}

export const readmeDoc = {
  file: "README.md",
  regions: {
    "readme-header": header,
    "readme-screenshots": screenshots,
    "readme-credentials": credentials,
    "readme-core-features": coreFeatures,
    "readme-doc-map": documentationMap,
  },
};
