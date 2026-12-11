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
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  REPO_ROOT,
  baselineBuild,
  bridgeBuild,
  copyStore,
  currentBuild,
  runDriver,
  sandboxEnv,
  spawnDriver,
  storeDigest,
  wasKilled,
  type Build,
  type DriverRun,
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
const current = currentBuild();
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

const MAINTENANCE = { QMD_MAINTENANCE_MIGRATE_V3: "1" };

function expectV3(run: DriverRun) {
  expect(run.json?.userVersion).toBe(3);
  expect(run.json?.ftsSql).toMatch(/content\s*=\s*''/);
  expect(run.json?.ftsSql).toMatch(/contentless_delete\s*=\s*1/);
  expect(run.json?.triggers).toEqual(["documents_ad", "documents_ai", "documents_au"]);
  expect(run.json?.marker).toBe("1");
}

/** The store is complete: integrity ok, one posting per active document, no shadow left. */
function expectComplete(db: string, env: NodeJS.ProcessEnv, shadowsLeft: "none" | "any" = "none") {
  const check = runDriver(current, db, "check", undefined, env);
  expect(check.status, check.stderr).toBe(0);
  expect(check.json?.integrity).toEqual(["ok"]);
  expect(check.json?.ftsIntegrity).toBe("ok");
  expect(check.json?.postingIds).toEqual(check.json?.activeIds);
  if (shadowsLeft === "none") expect(check.json?.shadowTables).toEqual([]);
  return check;
}

/** The canonical rows, vectors and ranked hits a migration must not change. */
function logicalState(build: Build, db: string, env: NodeJS.ProcessEnv) {
  const digest = runDriver(build, db, "digest", JSON.stringify(QUERIES), env);
  expect(digest.status, digest.stderr).toBe(0);
  const { documents, content, contentVectors, hits } = digest.json!;
  return { documents, content, contentVectors, hits };
}

describe("feature probe", () => {
  test("this SQLite creates, deletes from and matches a contentless-delete FTS5 table", async () => {
    const { openDatabase } = await import("../src/db.js");
    const db = openDatabase(":memory:");
    try {
      db.exec(`CREATE VIRTUAL TABLE probe USING fts5(filepath, title, body, content='', contentless_delete=1, tokenize='porter unicode61')`);
      db.exec(`INSERT INTO probe(rowid, filepath, title, body) VALUES (1, 'a/one.md', 'one', 'running fast'), (2, 'a/two.md', 'two', 'walking slow')`);
      expect(db.prepare(`SELECT rowid FROM probe WHERE probe MATCH 'run'`).all()).toHaveLength(1);
      db.exec(`DELETE FROM probe WHERE rowid = 1`);
      expect(db.prepare(`SELECT rowid FROM probe WHERE probe MATCH 'run'`).all()).toHaveLength(0);
      expect(db.prepare(`SELECT rowid FROM probe WHERE probe MATCH 'walk'`).all()).toHaveLength(1);
      expect(db.prepare(`SELECT body FROM probe WHERE rowid = 2`).get()).toEqual({ body: null });
    } finally {
      db.close();
    }
  });

  test("an engine without contentless_delete is reported before anything is written", async () => {
    const { contentlessDeleteUnsupportedReason } = await import("../src/store.js");
    const unsupported = {
      exec: (sql: string) => {
        if (/contentless_delete/.test(sql)) throw new Error('unrecognized option: "contentless_delete"');
      },
      prepare: () => ({ all: () => [], get: () => undefined, run: () => ({ changes: 0, lastInsertRowid: 0 }) }),
    };
    expect(contentlessDeleteUnsupportedReason(unsupported as never)).toMatch(/contentless_delete/);
  });
});

describe("store probe", () => {
  test("a schema with no rows and no FTS table is not an index; a document row makes it one", async () => {
    const { openDatabase, probeStoreFile } = await import("../src/db.js");
    const dir = freshDir("probe-rows");
    const path = join(dir, "partial.sqlite");
    const db = openDatabase(path);
    db.exec(`CREATE TABLE content (hash TEXT PRIMARY KEY, doc TEXT NOT NULL, created_at TEXT NOT NULL)`);
    db.exec(`CREATE TABLE documents (id INTEGER PRIMARY KEY, collection TEXT, path TEXT, title TEXT, hash TEXT, created_at TEXT, modified_at TEXT, active INTEGER)`);
    // A crash after the tables and before the index leaves exactly this.
    expect(probeStoreFile(path)).toEqual({ userVersion: 0, hasStore: false });
    db.exec(`INSERT INTO content VALUES ('h', 'body', 'now')`);
    expect(probeStoreFile(path)).toEqual({ userVersion: 0, hasStore: true });
    db.close();
    expect(probeStoreFile(path)).toEqual({ userVersion: 0, hasStore: true });
  });

  test("a partly initialized empty store is created at v3, not refused as a legacy index", async () => {
    const { openDatabase } = await import("../src/db.js");
    const dir = freshDir("probe-partial");
    const db = join(dir, "index.sqlite");
    const env = sandboxEnv(dir);
    const partial = openDatabase(db);
    partial.exec(`CREATE TABLE content (hash TEXT PRIMARY KEY, doc TEXT NOT NULL, created_at TEXT NOT NULL)`);
    partial.close();

    const run = runDriver(current, db, "open", undefined, env);

    expect(run.status, run.stderr).toBe(0);
    expect(run.json?.userVersion).toBe(3);
  });
});

describe("build C (max user_version 3): fresh stores", () => {
  test("creates a fresh store as a contentless-delete table at v3 with its triggers and CJK marker", () => {
    const dir = freshDir("c-fresh");
    const db = join(dir, "index.sqlite");
    const env = sandboxEnv(dir);

    const created = runDriver(current, db, "open", undefined, env);

    expect(created.status, created.stderr).toBe(0);
    expectV3(created);
    expectComplete(db, env);
  });

  test("a v3 store answers weighted ranked hits and reopens without maintenance", () => {
    const dir = freshDir("c-fresh-seed");
    const db = join(dir, "index.sqlite");
    const env = sandboxEnv(dir);

    const seeded = runDriver(current, db, "seed", JSON.stringify({ docs: SEED_DOCS, vectors: true }), env);
    const reopened = runDriver(current, db, "open", undefined, env);
    const state = logicalState(current, db, env);

    expect(seeded.status, seeded.stderr).toBe(0);
    expect(reopened.status, reopened.stderr).toBe(0);
    expectV3(reopened);
    expect(state.hits["alpha"]).toEqual(["notes/alpha.md"]);
    expect(state.hits["duplicate"]).toHaveLength(2);
    expect(state.hits["東京"]).toEqual(["notes/cjk.md"]);
    expect(state.hits["tombstone"]).toEqual([]);
    expectComplete(db, env);
  });

  test("the bridge refuses a v3 store from build C and leaves its bytes alone", () => {
    const dir = freshDir("c-fresh-bridge");
    const db = join(dir, "index.sqlite");
    const env = sandboxEnv(dir);
    expect(runDriver(current, db, "open", undefined, env).status).toBe(0);
    expect(wasKilled(runDriver(current, db, "stamp-kill", "3", env))).toBe(true);
    const before = storeDigest(db);

    const refused = runDriver(bridge, db, "open", undefined, env);

    expect(refused.status).not.toBe(0);
    expect(refused.stderr).toMatch(/user_version 3.*newer than this build supports/);
    expect(storeDigest(db)).toEqual(before);
  });

  test.each([4, 99])("refuses a future user_version %i store before any write", (version) => {
    const copy = fixtureCopy(v2Fixture, `c-future-${version}`);
    expect(wasKilled(runDriver(baseline, copy.db, "stamp-kill", String(version), copy.env))).toBe(true);
    const before = storeDigest(copy.db);

    const run = runDriver(current, copy.db, "open", undefined, { ...copy.env, ...MAINTENANCE });

    expect(run.status).not.toBe(0);
    expect(run.stderr).toMatch(new RegExp(`user_version ${version}.*newer than this build supports`));
    expect(storeDigest(copy.db)).toEqual(before);
  });
});

describe("build C: an ordinary open never touches a store below v3", () => {
  test.each([
    ["v2", () => v2Fixture, 2],
    ["v1 with legacy vectors", () => v1Fixture, 1],
  ] as const)("refuses an existing %s store (rc != 0) with the database and WAL SHA-256 unchanged", (_name, fixture, version) => {
    const copy = fixtureCopy(fixture(), `c-ordinary-${version}`);
    expect(wasKilled(runDriver(baseline, copy.db, "stamp-kill", String(version), copy.env))).toBe(true);
    const before = storeDigest(copy.db);
    expect(before.wal).not.toBe("absent");

    const run = runDriver(current, copy.db, "open", undefined, copy.env);

    expect(run.status).not.toBe(0);
    expect(run.stderr).toMatch(/refusing to open .*user_version .*maintenance/s);
    expect(storeDigest(copy.db)).toEqual(before);
  });

  test.each(["", "0", "true", "yes", "11"])("treats QMD_MAINTENANCE_MIGRATE_V3=%j as no maintenance", (value) => {
    const copy = fixtureCopy(v2Fixture, "c-ordinary-env");
    const before = storeDigest(copy.db);

    const run = runDriver(current, copy.db, "open", undefined, { ...copy.env, QMD_MAINTENANCE_MIGRATE_V3: value });

    expect(run.status).not.toBe(0);
    expect(storeDigest(copy.db)).toEqual(before);
  });

  test("refuses the CLI, the MCP stdio server and the MCP HTTP server on a v2 store", () => {
    const dir = freshDir("c-surfaces");
    const env = sandboxEnv(dir);
    mkdirSync(join(env.XDG_CACHE_HOME!, "qmd"), { recursive: true });
    const named = join(env.XDG_CACHE_HOME!, "qmd", "legacy.sqlite");
    copyStore(v2Fixture, named);
    expect(wasKilled(runDriver(baseline, named, "stamp-kill", "2", env))).toBe(true);
    const before = storeDigest(named);

    for (const args of [["--index", "legacy", "status"], ["--index", "legacy", "mcp"], ["--index", "legacy", "mcp", "--http", "--port", "0"]]) {
      const spawned = runCli(current, args, env);
      expect(spawned.status, `${args.join(" ")}\n${spawned.stderr}`).not.toBe(0);
      expect(spawned.stderr).toMatch(/maintenance/);
      expect(storeDigest(named)).toEqual(before);
    }
  });

  test("the bridge keeps opening the same v2 store that build C refused", () => {
    const copy = fixtureCopy(v2Fixture, "c-ordinary-bridge");
    expect(runDriver(current, copy.db, "open", undefined, copy.env).status).not.toBe(0);

    const opened = runDriver(bridge, copy.db, "open", undefined, copy.env);

    expect(opened.status, opened.stderr).toBe(0);
    expect(opened.json?.userVersion).toBe(2);
  });
});

describe("build C: maintenance migration v2 -> v3", () => {
  test.each([
    ["v2", () => v2Fixture, 2],
    ["v1 with legacy vectors", () => v1Fixture, 1],
    ["v0", () => v2Fixture, 0],
  ] as const)("migrates a %s store to v3 with the canonical rows, vectors and ranked hits unchanged", (_name, fixture, version) => {
    const copy = fixtureCopy(fixture(), `c-migrate-${version}`);
    if (version === 0) expect(wasKilled(runDriver(baseline, copy.db, "stamp-kill", "0", copy.env))).toBe(true);
    const reference = fixtureCopy(fixture(), `c-migrate-ref-${version}`);
    if (version === 0) expect(wasKilled(runDriver(baseline, reference.db, "stamp-kill", "0", reference.env))).toBe(true);
    // The baseline reads the same store as the logical reference: what its own open leaves.
    expect(runDriver(baseline, reference.db, "open", undefined, reference.env).status).toBe(0);
    const expected = logicalState(baseline, reference.db, reference.env);

    const migrated = runDriver(current, copy.db, "open", undefined, { ...copy.env, ...MAINTENANCE });

    expect(migrated.status, migrated.stderr).toBe(0);
    expectV3(migrated);
    expect(migrated.json?.tables).not.toContain("vectors_vec");
    expect(migrated.json?.vectorRows).toBeGreaterThan(0);
    expectComplete(copy.db, copy.env);
    expect(logicalState(current, copy.db, copy.env)).toEqual(expected);
  });

  test("a migrated store reopens without maintenance, and the bridge refuses it", () => {
    const copy = fixtureCopy(v2Fixture, "c-migrate-reopen");
    expect(runDriver(current, copy.db, "open", undefined, { ...copy.env, ...MAINTENANCE }).status).toBe(0);

    const ordinary = runDriver(current, copy.db, "open", undefined, copy.env);
    const again = runDriver(current, copy.db, "open", undefined, { ...copy.env, ...MAINTENANCE });
    const refused = runDriver(bridge, copy.db, "open", undefined, copy.env);

    expect(ordinary.status, ordinary.stderr).toBe(0);
    expect(again.status, again.stderr).toBe(0);
    expectV3(ordinary);
    expect(refused.status).not.toBe(0);
    expect(refused.stderr).toMatch(/user_version 3.*newer than this build supports/);
  });

  test("two maintenance openers racing converge: one publishes, the other skips, nothing is left behind", async () => {
    const copy = fixtureCopy(v2Fixture, "c-migrate-race");
    const env = { ...copy.env, ...MAINTENANCE };

    // The first holds its finished shadow for a second; the second publishes in that window.
    let slowEnded = 0;
    const slow = spawnDriver(current, copy.db, "migrate-pause", "shadow-built:4000", env).then((run) => {
      slowEnded = Date.now();
      return run;
    });
    await new Promise((resolveWait) => setTimeout(resolveWait, 1500));
    const fast = await spawnDriver(current, copy.db, "open", undefined, env);
    const fastEnded = Date.now();
    const slowDone = await slow;
    // The slow opener was still holding its shadow when the fast one published.
    expect(fastEnded).toBeLessThan(slowEnded);

    expect(fast.status, fast.stderr).toBe(0);
    expect(slowDone.status, slowDone.stderr).toBe(0);
    expectV3(slowDone);
    expectComplete(copy.db, copy.env);
  });

  test("a migration refuses to publish while the vector partition prerequisite is incomplete", async () => {
    const copy = fixtureCopy(v1Fixture, "c-migrate-deferred");
    const { openDatabase } = await import("../src/db.js");
    const { migrateFtsToContentless } = await import("../src/store.js");
    const db = openDatabase(copy.db);
    try {
      expect(() => migrateFtsToContentless(db)).toThrow(/vector partition/);
    } finally {
      db.close();
    }
    const state = runDriver(baseline, copy.db, "digest", "[]", copy.env);
    expect(state.json?.userVersion).toBe(1);
    expect(state.json?.ftsSql).not.toMatch(/content\s*=/i);
  });
});

describe("build C: an engine without contentless_delete is found out before the maintenance migration writes", () => {
  test("initializeDatabase probes the engine ahead of every schema and vector step", () => {
    const text = readFileSync(join(REPO_ROOT, "src", "store.ts"), "utf8");
    const body = text.slice(text.indexOf("function initializeDatabase("));
    const probe = body.indexOf("assertContentlessDeleteSupported(db)");
    expect(probe).toBeGreaterThan(-1);
    for (const step of ["loadSqliteVec(db)", 'DROP TABLE IF EXISTS path_contexts', "ensureDocumentsFtsSchema(db)", "runStoreMigrations(db"]) {
      expect(body.indexOf(step), step).toBeGreaterThan(probe);
    }
  });
});

describe("build C: a v3 store that does not match the layout is refused, not repaired", () => {
  function v3Copy(name: string) {
    const dir = freshDir(name);
    const db = join(dir, "index.sqlite");
    const env = sandboxEnv(dir);
    expect(runDriver(current, db, "seed", JSON.stringify({ docs: SEED_DOCS }), env).status).toBe(0);
    return { dir, db, env };
  }

  test.each([
    ["a missing trigger", "DROP TRIGGER documents_au", /documents_au/],
    ["the CJK marker missing", "DELETE FROM store_config WHERE key = 'fts_cjk_normalized_version'", /marker|fts_cjk_normalized_version/],
  ])("refuses %s and writes nothing", async (_name, damage, message) => {
    const { dir, db, env } = v3Copy(`c-mismatch-${_name.replaceAll(" ", "-")}`);
    const { openDatabase } = await import("../src/db.js");
    const raw = openDatabase(db);
    raw.exec(damage);
    raw.exec(`PRAGMA wal_checkpoint(TRUNCATE)`);
    raw.close();
    const before = storeDigest(db);

    const run = runDriver(current, db, "open", undefined, env);

    expect(run.status).not.toBe(0);
    expect(run.stderr).toMatch(message);
    expect(run.stderr).toMatch(/not repaired automatically/);
    expect(storeDigest(db)).toEqual(before);
    void dir;
  });

  test("refuses a damaged store in rollback-journal mode without switching it to WAL", async () => {
    const { db, env } = v3Copy("c-mismatch-rollback-journal");
    const { openDatabase } = await import("../src/db.js");
    const raw = openDatabase(db);
    raw.exec(`PRAGMA journal_mode = DELETE`);
    raw.exec(`DROP TRIGGER documents_au`);
    raw.close();
    const before = storeDigest(db);
    expect(before.wal).toBe("absent");

    const run = runDriver(current, db, "open", undefined, env);

    expect(run.status).not.toBe(0);
    expect(run.stderr).toMatch(/documents_au/);
    expect(storeDigest(db)).toEqual(before);
    expect(existsSync(`${db}-wal`)).toBe(false);
  });

  test("refuses a damaged store whose damage is still in the WAL, leaving database and WAL bytes alone", () => {
    const { db, env } = v3Copy("c-mismatch-live-wal");
    const killed = runDriver(current, db, "damage-kill", "DROP TRIGGER documents_au", env);
    expect(wasKilled(killed)).toBe(true);
    const before = storeDigest(db);
    expect(before.wal).not.toBe("absent");

    const run = runDriver(current, db, "open", undefined, env);

    expect(run.status).not.toBe(0);
    expect(run.stderr).toMatch(/documents_au/);
    expect(run.stderr).toMatch(/not repaired automatically/);
    expect(storeDigest(db)).toEqual(before);
  });
});

describe("build C: concurrent writers while the shadow is built", () => {
  test("inserts, deletes, renames, hash and title changes, deactivations and reactivations publish exactly", async () => {
    const copy = fixtureCopy(v2Fixture, "c-barrier");
    const { openDatabase } = await import("../src/db.js");
    const { createStore, _setContentlessMigrationHookForTesting } = await import("../src/store.js");
    const saved = process.env.QMD_MAINTENANCE_MIGRATE_V3;
    process.env.QMD_MAINTENANCE_MIGRATE_V3 = "1";
    const writer = openDatabase(copy.db);
    const now = "2026-02-02T00:00:00.000Z";
    try {
      _setContentlessMigrationHookForTesting((phase) => {
        if (phase !== "shadow-built") return;
        const content = writer.prepare(`INSERT OR IGNORE INTO content (hash, doc, created_at) VALUES (?, ?, ?)`);
        content.run("h-new", "freshly inserted zyxwv body", now);
        content.run("h-edit", "edited content with qrstuv marker", now);
        writer.prepare(`INSERT INTO documents (collection, path, title, hash, created_at, modified_at, active) VALUES ('notes', 'late.md', 'Late arrival', 'h-new', ?, ?, 1)`).run(now, now);
        writer.prepare(`DELETE FROM documents WHERE collection = 'notes' AND path = 'alpha.md'`).run();
        writer.prepare(`UPDATE documents SET title = 'Retitled lantern' WHERE collection = 'notes' AND path = 'beta.md'`).run();
        writer.prepare(`UPDATE documents SET path = 'renamed-twin.md' WHERE collection = 'notes' AND path = 'dup-one.md'`).run();
        writer.prepare(`UPDATE documents SET hash = 'h-edit' WHERE collection = 'docs' AND path = 'guide/intro.md'`).run();
        writer.prepare(`UPDATE documents SET active = 0 WHERE collection = 'notes' AND path = 'cjk.md'`).run();
        writer.prepare(`UPDATE documents SET active = 1 WHERE collection = 'notes' AND path = 'gone.md'`).run();
      });
      const store = createStore(copy.db);
      store.close();
    } finally {
      _setContentlessMigrationHookForTesting(null);
      writer.close();
      if (saved === undefined) delete process.env.QMD_MAINTENANCE_MIGRATE_V3;
      else process.env.QMD_MAINTENANCE_MIGRATE_V3 = saved;
    }

    const check = expectComplete(copy.db, copy.env);
    expect(check.json?.userVersion).toBe(3);
    const probes = ["zyxwv", "late", "alpha", "lantern", "renamed", "qrstuv", "pipeline", "tombstone", "東京", "retrieval", "duplicate"];
    const hits = runDriver(current, copy.db, "digest", JSON.stringify(probes), copy.env).json!.hits as Record<string, string[]>;
    expect(hits["zyxwv"]).toEqual(["notes/late.md"]);
    expect(hits["late"]).toEqual(["notes/late.md"]);
    expect(hits["alpha"]).toEqual([]);
    expect(hits["lantern"]).toEqual(["notes/beta.md"]);
    expect(hits["renamed"]).toEqual(["notes/renamed-twin.md"]);
    expect(hits["qrstuv"]).toEqual(["docs/guide/intro.md"]);
    expect(hits["pipeline"]).toEqual([]);
    expect(hits["tombstone"]).toEqual(["notes/gone.md"]);
    expect(hits["東京"]).toEqual([]);
    expect([...hits["duplicate"]!].sort()).toEqual(["notes/dup-two.md", "notes/renamed-twin.md"]);
  });
});

describe("build C: a killed migration restarts to a complete store", () => {
  test.each([
    ["before publication", "shadow-built"],
    ["in the middle of the publishing transaction", "swapped"],
  ])("a kill %s leaves the v2 store intact for the bridge and the next maintenance run completes it", (_name, phase) => {
    const copy = fixtureCopy(v2Fixture, `c-kill-${phase}`);
    const env = { ...copy.env, ...MAINTENANCE };
    const expected = logicalState(baseline, copy.db, copy.env);

    const killed = runDriver(current, copy.db, "migrate-kill", phase, env);

    expect(wasKilled(killed)).toBe(true);
    const intact = runDriver(bridge, copy.db, "open", undefined, copy.env);
    expect(intact.status, intact.stderr).toBe(0);
    expect(intact.json?.userVersion).toBe(2);
    expect(intact.json?.ftsSql).not.toMatch(/content\s*=/i);
    expect(logicalState(bridge, copy.db, copy.env)).toEqual(expected);
    const leftovers = runDriver(current, copy.db, "check", undefined, copy.env);
    expect(leftovers.json?.shadowTables).not.toEqual([]);

    const restarted = runDriver(current, copy.db, "open", undefined, env);

    expect(restarted.status, restarted.stderr).toBe(0);
    expectV3(restarted);
    expectComplete(copy.db, copy.env);
    expect(logicalState(current, copy.db, copy.env)).toEqual(expected);
  });

  test("a kill after the commit leaves a v3 store; the next open sweeps the dead builder's shadow", () => {
    const copy = fixtureCopy(v2Fixture, "c-kill-committed");
    const env = { ...copy.env, ...MAINTENANCE };
    const expected = logicalState(baseline, copy.db, copy.env);

    const killed = runDriver(current, copy.db, "migrate-kill", "committed", env);

    expect(wasKilled(killed)).toBe(true);
    const beforeSweep = runDriver(current, copy.db, "check", undefined, copy.env);
    expect(beforeSweep.json?.userVersion).toBe(3);
    expect(beforeSweep.json?.shadowTables).not.toEqual([]);

    const ordinary = runDriver(current, copy.db, "open", undefined, copy.env);

    expect(ordinary.status, ordinary.stderr).toBe(0);
    expectV3(ordinary);
    expectComplete(copy.db, copy.env);
    expect(logicalState(current, copy.db, copy.env)).toEqual(expected);
  });

  test("a shadow whose builder is still alive is never removed; one whose builder died is", async () => {
    const dir = freshDir("c-shadow-owner");
    const db = join(dir, "index.sqlite");
    const env = sandboxEnv(dir);
    expect(runDriver(current, db, "open", undefined, env).status).toBe(0);
    const dead = spawnSync(process.execPath, ["-e", "process.stdout.write(String(process.pid))"], { encoding: "utf8" });
    const deadPid = Number(dead.stdout);
    const { openDatabase } = await import("../src/db.js");
    const raw = openDatabase(db);
    const live = `documents_fts_rebuild_${process.pid}_${Date.now()}_alive`;
    const gone = `documents_fts_rebuild_${deadPid}_${Date.now()}_gone`;
    for (const name of [live, gone]) raw.exec(`CREATE VIRTUAL TABLE "${name}" USING fts5(filepath, title, body)`);
    raw.exec(`CREATE TABLE "documents_fts_snapshot_${deadPid}_${Date.now()}_gone" (id INTEGER PRIMARY KEY)`);
    raw.close();

    const opened = runDriver(current, db, "open", undefined, env);

    expect(opened.status, opened.stderr).toBe(0);
    const checked = runDriver(current, db, "check", undefined, env);
    expect(checked.status, checked.stderr).toBe(0);
    const tables = checked.json?.shadowTables as string[];
    expect(tables.filter((name) => name.startsWith(live))).not.toEqual([]);
    expect(tables.filter((name) => name.includes(`_${deadPid}_`))).toEqual([]);
  });
});

describe("build C: verified backup round trip", () => {
  test("backup -> C (maintenance) -> B refuses -> restore the backup -> B works with the same logical state", () => {
    const live = fixtureCopy(v2Fixture, "c-roundtrip");
    const backup = join(freshDir("c-roundtrip-backup"), "index.sqlite");
    // The verified backup is the settled v2 store, taken before the migration.
    expect(runDriver(bridge, live.db, "open", undefined, live.env).status).toBe(0);
    copyStore(live.db, backup);
    const original = logicalState(bridge, backup, live.env);
    const backupDigest = storeDigest(backup);

    const migrated = runDriver(current, live.db, "open", undefined, { ...live.env, ...MAINTENANCE });
    expect(migrated.status, migrated.stderr).toBe(0);
    expectV3(migrated);
    const v3Digest = storeDigest(live.db);

    const refused = runDriver(bridge, live.db, "open", undefined, live.env);
    expect(refused.status).not.toBe(0);
    expect(refused.stderr).toMatch(/user_version 3.*newer than this build supports/);
    expect(storeDigest(live.db)).toEqual(v3Digest);

    // Restore the database and its WAL as a pair; the stale -shm goes with the old pair.
    rmSync(`${live.db}-wal`, { force: true });
    rmSync(`${live.db}-shm`, { force: true });
    copyStore(backup, live.db);
    expect(storeDigest(live.db)).toEqual(backupDigest);

    const restored = runDriver(bridge, live.db, "open", undefined, live.env);
    expect(restored.status, restored.stderr).toBe(0);
    expect(restored.json?.userVersion).toBe(2);
    expect(logicalState(bridge, live.db, live.env)).toEqual(original);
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
