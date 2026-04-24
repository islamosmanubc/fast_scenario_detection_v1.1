import { spawn } from "node:child_process";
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
