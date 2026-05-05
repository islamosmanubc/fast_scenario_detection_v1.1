import { spawn } from "node:child_process";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const validTargets = new Set(["api", "worker", "web", "up", "down", "logs", "dev"]);
const target = process.argv[2];

if (!validTargets.has(target)) {
  console.error(`Unknown dev target '${target ?? ""}'. Expected one of: ${[...validTargets].join(", ")}`);
  process.exit(1);
}

const scriptDir = dirname(fileURLToPath(import.meta.url));
const repoRoot = join(scriptDir, "..", "..");

function parseEnvValue(value) {
  const trimmed = value.trim();
  if (trimmed.length < 2) {
    return trimmed;
  }

  const quote = trimmed[0];
  if ((quote === "\"" || quote === "'") && trimmed.at(-1) === quote) {
    return trimmed.slice(1, -1);
  }

  return trimmed;
}

function loadDotEnv(envPath) {
  let content;
  try {
    content = readFileSync(envPath, "utf8");
  } catch (error) {
    if (error?.code === "ENOENT") {
      return;
    }
    throw error;
  }

  for (const rawLine of content.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#")) {
      continue;
    }

    const equalsIndex = line.indexOf("=");
    if (equalsIndex <= 0) {
      continue;
    }

    const key = line.slice(0, equalsIndex).trim();
    if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(key) || Object.hasOwn(process.env, key)) {
      continue;
    }

    process.env[key] = parseEnvValue(line.slice(equalsIndex + 1));
  }
}

loadDotEnv(join(repoRoot, ".env"));

const isWindows = process.platform === "win32";
const extension = isWindows ? "ps1" : "sh";
const scriptPath = join(scriptDir, `${target}.${extension}`);
const command = isWindows ? "powershell" : "sh";
const args = isWindows ? ["-ExecutionPolicy", "Bypass", "-File", scriptPath] : [scriptPath];

const child = spawn(command, args, {
  cwd: repoRoot,
  env: process.env,
  stdio: "inherit",
});

child.on("exit", (code, signal) => {
  if (signal) {
    process.kill(process.pid, signal);
    return;
  }
  process.exit(code ?? 0);
});
