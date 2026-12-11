/**
 * The three qmd builds test/contentless-migration.test.ts runs side by side,
 * each as a source tree it can start in its own process:
 *
 *   baseline  the fork at BASELINE_SHA, before any store version gate
 *   bridge    baseline plus test/fixtures/contentless-migration/bridge-b.patch,
 *             the frozen source change of bridge build B (max user_version 2)
 *   current   this working tree, build C (max user_version 3)
 *
 * Trees are materialized under <repo>/.qmd-test-builds (git-ignored) so bare
 * imports resolve to the repo's node_modules. The baseline comes from
 * `git archive`, so the run needs the full history: a shallow clone fails here
 * with the fetch instruction rather than skipping.
 */
import { execFileSync, spawn, spawnSync, type SpawnSyncReturns } from "node:child_process";
import { createHash } from "node:crypto";
import { copyFileSync, existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

export const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
/** origin/main when the bridge was cut: the last commit with no store version gate. */
export const BASELINE_SHA = "3098bec85df346f8ca28620301b8d71d98854163";
export const BRIDGE_PATCH = join(REPO_ROOT, "test/fixtures/contentless-migration/bridge-b.patch");

const BUILDS_DIR = join(REPO_ROOT, ".qmd-test-builds");
const DRIVER_SOURCE = join(REPO_ROOT, "test/_helpers/contentless-driver.ts");
const TREE_PATHS = ["src", "package.json", "tsconfig.json"];

export type Build = { name: "baseline" | "bridge" | "current"; root: string; driver: string };

function git(args: string[], input?: Buffer): Buffer {
  return execFileSync("git", ["-C", REPO_ROOT, ...args], { input, maxBuffer: 256 * 1024 * 1024 });
}

function writeDriver(root: string, importPrefix: string): string {
  const driver = join(root, "qmd-contentless-driver.ts");
  writeFileSync(driver, readFileSync(DRIVER_SOURCE, "utf8").replaceAll("../../src/", importPrefix));
  return driver;
}

function materialize(dirName: string, patchPath: string | null): string {
  const root = join(BUILDS_DIR, dirName);
  if (existsSync(join(root, "src"))) return root;
  try {
    git(["cat-file", "-e", `${BASELINE_SHA}^{commit}`]);
  } catch {
    throw new Error(
      `baseline commit ${BASELINE_SHA} is not in this clone; fetch the full history (git fetch --unshallow) ` +
      `so the baseline and bridge builds can be rebuilt from it`,
    );
  }
  mkdirSync(BUILDS_DIR, { recursive: true });
  const staging = `${root}.staging-${process.pid}`;
  rmSync(staging, { recursive: true, force: true });
  mkdirSync(staging, { recursive: true });
  const archive = git(["archive", BASELINE_SHA, ...TREE_PATHS]);
  execFileSync("tar", ["-x", "-C", staging], { input: archive });
  if (patchPath) git(["apply", `--directory=${staging.slice(REPO_ROOT.length + 1)}`, patchPath]);
  try {
    renameSync(staging, root);
  } catch (err) {
    // Another process materialized the same tree first; theirs is identical.
    rmSync(staging, { recursive: true, force: true });
    if (!existsSync(join(root, "src"))) throw err;
  }
  return root;
}

export function baselineBuild(): Build {
  const root = materialize(`baseline-${BASELINE_SHA.slice(0, 7)}`, null);
  return { name: "baseline", root, driver: writeDriver(root, "./src/") };
}

/**
 * Bridge build B. QMD_TEST_BRIDGE_PATCH=none runs the baseline in its place:
 * the RED run of the bridge cases, against the behaviour before the gate.
 */
export function bridgeBuild(): Build {
  const useBaseline = process.env.QMD_TEST_BRIDGE_PATCH === "none";
  if (useBaseline) {
    const build = baselineBuild();
    return { ...build, name: "bridge" };
  }
  const patchHash = createHash("sha256").update(readFileSync(BRIDGE_PATCH)).digest("hex").slice(0, 8);
  const root = materialize(`bridge-${BASELINE_SHA.slice(0, 7)}-${patchHash}`, BRIDGE_PATCH);
  return { name: "bridge", root, driver: writeDriver(root, "./src/") };
}

export function currentBuild(): Build {
  return { name: "current", root: REPO_ROOT, driver: DRIVER_SOURCE };
}

/** The tsx entry that runs TypeScript under Node; Bun runs it directly. */
function runtimeCommand(driver: string): string[] {
  if ("Bun" in globalThis) return [process.execPath, driver];
  return [process.execPath, join(REPO_ROOT, "node_modules/tsx/dist/cli.mjs"), driver];
}

export type DriverRun = { status: number | null; signal: NodeJS.Signals | null; stdout: string; stderr: string; json: Record<string, any> | null };

/** True when the driver died to SIGKILL: Node's tsx wrapper relays it as exit code 137. */
export function wasKilled(run: Pick<DriverRun, "status" | "signal">): boolean {
  return run.signal === "SIGKILL" || run.status === 137;
}

/** A disposable HOME/XDG so a build never reads or writes a real index or config. */
export function sandboxEnv(dir: string, extra: Record<string, string> = {}): NodeJS.ProcessEnv {
  const home = join(dir, "home");
  mkdirSync(join(home, "cache"), { recursive: true });
  mkdirSync(join(home, "config"), { recursive: true });
  return {
    PATH: process.env.PATH,
    HOME: home,
    XDG_CACHE_HOME: join(home, "cache"),
    XDG_CONFIG_HOME: join(home, "config"),
    QMD_CONFIG_DIR: join(home, "config", "qmd"),
    QMD_SQLITE_BUSY_TIMEOUT: "20000",
    ...extra,
  };
}

export function runDriver(build: Build, dbPath: string, command: string, argument: string | undefined, env: NodeJS.ProcessEnv): DriverRun {
  const [exe, ...args] = runtimeCommand(build.driver);
  const result: SpawnSyncReturns<string> = spawnSync(exe!, [...args, command, dbPath, ...(argument === undefined ? [] : [argument])], {
    cwd: build.root,
    env,
    encoding: "utf8",
    timeout: 120_000,
  });
  const lastLine = result.stdout.trim().split("\n").filter(Boolean).pop();
  let json: Record<string, any> | null = null;
  try {
    json = lastLine ? JSON.parse(lastLine) : null;
  } catch {
    json = null;
  }
  return { status: result.status, signal: result.signal, stdout: result.stdout, stderr: result.stderr, json };
}

/** Start a driver without waiting, for two builds racing on one store. */
export function spawnDriver(build: Build, dbPath: string, command: string, argument: string | undefined, env: NodeJS.ProcessEnv) {
  const [exe, ...args] = runtimeCommand(build.driver);
  return spawnAsync(exe!, [...args, command, dbPath, ...(argument === undefined ? [] : [argument])], build.root, env);
}


function spawnAsync(exe: string, args: string[], cwd: string, env: NodeJS.ProcessEnv): Promise<DriverRun> {
  return new Promise((resolvePromise) => {
    const child = spawn(exe, args, { cwd, env });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (chunk) => (stdout += chunk));
    child.stderr.on("data", (chunk) => (stderr += chunk));
    child.on("close", (status, signal) => {
      const lastLine = stdout.trim().split("\n").filter(Boolean).pop();
      let json: Record<string, any> | null = null;
      try {
        json = lastLine ? JSON.parse(lastLine) : null;
      } catch {
        json = null;
      }
      resolvePromise({ status, signal, stdout, stderr, json });
    });
  });
}

/** SHA-256 of one store file, or "absent". */
export function fileDigest(path: string): string {
  return existsSync(path) ? createHash("sha256").update(readFileSync(path)).digest("hex") : "absent";
}

/** Digest of the database file and its WAL: the bytes a refused open must not change. */
export function storeDigest(dbPath: string): { db: string; wal: string } {
  return { db: fileDigest(dbPath), wal: fileDigest(`${dbPath}-wal`) };
}

/** Copy a store file family (database, WAL) the way a crashed process leaves it. */
export function copyStore(from: string, to: string): void {
  copyFileSync(from, to);
  if (existsSync(`${from}-wal`)) copyFileSync(`${from}-wal`, `${to}-wal`);
}
