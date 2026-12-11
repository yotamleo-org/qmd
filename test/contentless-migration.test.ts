/**
 * Store schema versions across the bridge (B) and contentless (C) builds
 * (HIMMEL-12554, B2-01).
 *
 * Build B is the baseline plus a refusal: it opens stores up to
 * PRAGMA user_version 2 and refuses any higher stamp before it writes a byte.
 * Build C (the working tree) is the one that creates `documents_fts` as a
 * contentless-delete table at user_version 3. Each build runs in its own
 * process (test/_helpers/qmd-builds.ts), on disposable store files with a
 * disposable HOME and XDG, and never on a live index.
 *
 * Every "unchanged" claim is the SHA-256 of the database file and its WAL
 * before and after the open.
 */
import { describe, test, expect, beforeAll, afterAll } from "vitest";
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  REPO_ROOT,
  baselineBuild,
  bridgeBuild,
  copyStore,
  runDriver,
  sandboxEnv,
  storeDigest,
  wasKilled,
  type Build,
} from "./_helpers/qmd-builds.js";

const QUERIES = ["alpha", "ranking", "stemming", "tombstone", "duplicate", "東京", "retrieval"];

const SEED_DOCS = [
  { collection: "notes", path: "alpha.md", title: "Alpha guide", body: "alpha retrieval pipeline tokenizer ranking notes" },
  { collection: "notes", path: "beta.md", title: "Beta notes", body: "beta ranking weights porter stemming running runs" },
  { collection: "notes", path: "dup-one.md", title: "Duplicate one", body: "shared duplicate body with a unique duplicate token" },
  { collection: "notes", path: "dup-two.md", title: "Duplicate two", body: "shared duplicate body with a unique duplicate token" },
  { collection: "notes", path: "cjk.md", title: "日本語のメモ", body: "全文検索のテスト 東京タワー と 大阪城" },
  { collection: "docs", path: "guide/intro.md", title: "Guide intro", body: "intro guide for the ranking pipeline of docs" },
  { collection: "notes", path: "gone.md", title: "Gone", body: "tombstone of an inactive document", active: false },
];

let root = "";
let baseline: Build;
let bridge: Build;
let v2Fixture = "";
let v1Fixture = "";

function freshDir(name: string): string {
  return mkdtempSync(join(root, `${name}-`));
}

/** A copy of a fixture store in its own directory, the way a restored backup lands. */
function fixtureCopy(fixture: string, name: string): { dir: string; db: string; env: NodeJS.ProcessEnv } {
  const dir = freshDir(name);
  const db = join(dir, "index.sqlite");
  copyStore(fixture, db);
  return { dir, db, env: sandboxEnv(dir) };
}

/** A copy whose WAL carries an uncheckpointed `user_version` stamp, as a crash leaves it. */
function stampedCopy(fixture: string, version: number, name: string): { dir: string; db: string; env: NodeJS.ProcessEnv } {
  const copy = fixtureCopy(fixture, name);
  const stamped = runDriver(baseline, copy.db, "stamp-kill", String(version), copy.env);
  expect(wasKilled(stamped)).toBe(true);
  return copy;
}

beforeAll(() => {
  root = mkdtempSync(join(tmpdir(), "qmd-contentless-"));
  baseline = baselineBuild();
  bridge = bridgeBuild();

  const seedDir = freshDir("seed-v2");
  v2Fixture = join(seedDir, "index.sqlite");
  const seeded = runDriver(baseline, v2Fixture, "seed", JSON.stringify({ docs: SEED_DOCS, vectors: true }), sandboxEnv(seedDir));
  expect(seeded.status, seeded.stderr).toBe(0);
  expect(seeded.json?.userVersion).toBe(2);

  const legacyDir = freshDir("seed-v1");
  v1Fixture = join(legacyDir, "index.sqlite");
  const legacyEnv = sandboxEnv(legacyDir);
  const legacySeed = runDriver(baseline, v1Fixture, "seed", JSON.stringify({ docs: SEED_DOCS }), legacyEnv);
  expect(legacySeed.status, legacySeed.stderr).toBe(0);
  const rewound = runDriver(baseline, v1Fixture, "legacy-vectors", undefined, legacyEnv);
  expect(rewound.status, rewound.stderr).toBe(0);
  expect(rewound.json?.userVersion).toBe(1);
});

afterAll(() => {
  rmSync(root, { recursive: true, force: true });
});

describe("baseline fixtures", () => {
  test("the v2 fixture is a content-bearing store with active and inactive documents and vectors", () => {
    const digest = runDriver(baseline, v2Fixture, "digest", JSON.stringify(QUERIES), sandboxEnv(freshDir("probe")));
    expect(digest.status, digest.stderr).toBe(0);
    expect(digest.json?.userVersion).toBe(2);
    expect(digest.json?.ftsSql).not.toMatch(/content\s*=/i);
    expect(digest.json?.triggers).toEqual(["documents_ad", "documents_ai", "documents_au"]);
    expect(digest.json?.marker).toBe("1");
    expect(digest.json?.hits["alpha"]).toEqual(["notes/alpha.md"]);
    expect(digest.json?.hits["tombstone"]).toEqual([]);
    expect(digest.json?.hits["duplicate"]).toHaveLength(2);
    expect(digest.json?.hits["東京"]).toEqual(["notes/cjk.md"]);
  });

  test("the v1 fixture holds its vectors in the legacy hash_seq table", () => {
    const db = runDriver(baseline, v1Fixture, "digest", "[]", sandboxEnv(freshDir("probe")));
    expect(db.json?.userVersion).toBe(1);
    expect(db.json?.tables).toContain("vectors_vec");
    expect(db.json?.vectorRows).toBe(0);
  });
});

describe("bridge build B (max user_version 2)", () => {
  test.each([3, 4, 99])("refuses a user_version %i store before any write, leaving the database and its WAL byte for byte", (version) => {
    const copy = stampedCopy(v2Fixture, version, `bridge-refuse-${version}`);
    const before = storeDigest(copy.db);
    expect(before.wal).not.toBe("absent");

    const run = runDriver(bridge, copy.db, "open", undefined, copy.env);

    expect(run.status).not.toBe(0);
    expect(run.stderr).toMatch(new RegExp(`user_version ${version}.*newer than this build supports`));
    expect(storeDigest(copy.db)).toEqual(before);
  });

  test("refuses a v3 store for the CLI, the MCP stdio server and the MCP HTTP server before any write", () => {
    const dir = freshDir("bridge-surfaces");
    const env = sandboxEnv(dir);
    // The CLI names its store by index: <XDG_CACHE_HOME>/qmd/<index>.sqlite.
    mkdirSync(join(env.XDG_CACHE_HOME!, "qmd"), { recursive: true });
    const named = join(env.XDG_CACHE_HOME!, "qmd", "frozen.sqlite");
    copyStore(v2Fixture, named);
    expect(wasKilled(runDriver(baseline, named, "stamp-kill", "3", env))).toBe(true);
    const before = storeDigest(named);

    for (const args of [["--index", "frozen", "status"], ["--index", "frozen", "mcp"], ["--index", "frozen", "mcp", "--http", "--port", "0"]]) {
      const spawned = runCli(bridge, args, env);
      expect(spawned.status, `${args.join(" ")}\n${spawned.stderr}`).not.toBe(0);
      expect(spawned.stderr).toMatch(/newer than this build supports/);
      expect(storeDigest(named)).toEqual(before);
    }
  });

  test("a refused open of a settled store creates no file beside it", () => {
    const dir = freshDir("bridge-no-sidecars");
    const env = sandboxEnv(dir);
    const db = join(dir, "index.sqlite");
    copyStore(v2Fixture, db);
    const stamped = runDriver(baseline, db, "open", undefined, env);
    expect(stamped.status, stamped.stderr).toBe(0);
    // Close the store cleanly at version 3: the WAL is checkpointed away.
    const raw = runDriver(baseline, db, "stamp-kill", "3", env);
    expect(wasKilled(raw)).toBe(true);
    const checkpoint = runDriver(baseline, db, "digest", "[]", env);
    expect(checkpoint.status, checkpoint.stderr).toBe(0);
    expect(readdirSync(dir).filter((name) => name.startsWith("index.sqlite"))).toEqual(["index.sqlite"]);
    const before = storeDigest(db);

    const run = runDriver(bridge, db, "open", undefined, env);

    expect(run.status).not.toBe(0);
    expect(readdirSync(dir).filter((name) => name.startsWith("index.sqlite"))).toEqual(["index.sqlite"]);
    expect(storeDigest(db)).toEqual(before);
  });

  test("opens the baseline v2 store and answers the same ranked hits as the baseline", () => {
    const copy = fixtureCopy(v2Fixture, "bridge-v2");
    const baselineRun = runDriver(baseline, copy.db, "digest", JSON.stringify(QUERIES), copy.env);
    const run = runDriver(bridge, copy.db, "open", undefined, copy.env);
    const bridgeDigest = runDriver(bridge, copy.db, "digest", JSON.stringify(QUERIES), copy.env);

    expect(run.status, run.stderr).toBe(0);
    expect(run.json?.userVersion).toBe(2);
    expect(bridgeDigest.json).toEqual(baselineRun.json);
  });

  test("moves a v1 store with legacy vectors to v2 exactly as the baseline does", () => {
    const viaBridge = fixtureCopy(v1Fixture, "bridge-v1");
    const viaBaseline = fixtureCopy(v1Fixture, "baseline-v1");

    const opened = runDriver(bridge, viaBridge.db, "open", undefined, viaBridge.env);
    const reference = runDriver(baseline, viaBaseline.db, "open", undefined, viaBaseline.env);

    expect(opened.status, opened.stderr).toBe(0);
    expect(opened.json?.userVersion).toBe(2);
    expect(opened.json?.tables).not.toContain("vectors_vec");
    expect(opened.json?.vectorRows).toBeGreaterThan(0);
    expect(opened.json?.userVersion).toBe(reference.json?.userVersion);
    const a = runDriver(bridge, viaBridge.db, "digest", JSON.stringify(QUERIES), viaBridge.env);
    const b = runDriver(baseline, viaBaseline.db, "digest", JSON.stringify(QUERIES), viaBaseline.env);
    expect(a.json).toEqual(b.json);
  });

  test("creates a fresh store at the content-bearing v2 layout", () => {
    const dir = freshDir("bridge-fresh");
    const run = runDriver(bridge, join(dir, "index.sqlite"), "open", undefined, sandboxEnv(dir));
    expect(run.status, run.stderr).toBe(0);
    expect(run.json?.userVersion).toBe(2);
    expect(run.json?.ftsSql).not.toMatch(/content\s*=/i);
  });
});

describe("every store opener passes the version gate", () => {
  test("the only code that opens a SQLite file is db.ts, the store gate and the state-file lock openers", () => {
    const sources = readdirSync(join(REPO_ROOT, "src"), { recursive: true, encoding: "utf8" })
      .filter((file) => file.endsWith(".ts"))
      .map((file) => ({ file, text: readFileSync(join(REPO_ROOT, "src", file), "utf8") }));
    const opener = (pattern: RegExp) => sources.filter(({ text }) => pattern.test(text)).map(({ file }) => file).sort();

    // Raw constructors live in db.ts alone.
    expect(opener(/\bnew (?:_?Database|BunDatabase)\(/)).toEqual(["db.ts"]);
    // Store databases open through the gated opener, from createStore alone.
    expect(opener(/\bopenStoreDatabase\(/)).toEqual(["db.ts", "store.ts"]);
    // The ungated opener serves state files that hold no index: lock and pid databases.
    expect(opener(/\bopenDatabase\(/)).toEqual(["cli/embed-lock.ts", "cli/mcp-pid.ts", "collections.ts", "db.ts", "trust.ts"]);
  });
});

function runCli(build: Build, args: string[], env: NodeJS.ProcessEnv) {
  const cli = join(build.root, "src/cli/qmd.ts");
  const [exe, ...prefix] = "Bun" in globalThis
    ? [process.execPath]
    : [process.execPath, join(REPO_ROOT, "node_modules/tsx/dist/cli.mjs")];
  return spawnSyncText(exe!, [...prefix, cli, ...args], build.root, env);
}

function spawnSyncText(exe: string, args: string[], cwd: string, env: NodeJS.ProcessEnv) {
  const result = spawnSync(exe, args, { cwd, env, encoding: "utf8", timeout: 60_000, input: "" });
  return { status: result.status, signal: result.signal, stdout: result.stdout, stderr: result.stderr };
}
