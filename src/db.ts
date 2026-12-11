/**
 * db.ts - Cross-runtime SQLite compatibility layer
 *
 * Provides a unified Database export that works under both Bun (bun:sqlite)
 * and Node.js (better-sqlite3). The APIs are nearly identical — the main
 * difference is the import path.
 *
 * On macOS, Apple's system SQLite is compiled with SQLITE_OMIT_LOAD_EXTENSION,
 * which prevents loading native extensions like sqlite-vec. When running under
 * Bun we call Database.setCustomSQLite() to swap in Homebrew's full-featured
 * SQLite build before creating any database instances.
 */

import { closeSync, existsSync, openSync, readSync, statSync } from "node:fs";

export const isBun = "Bun" in globalThis;

export type SQLiteValue = string | number | bigint | Buffer | Uint8Array | Float32Array | null;
export type SQLiteParams = readonly SQLiteValue[];

type DatabaseConstructor = new (path: string, options?: { readonly?: boolean }) => Database;
type LoadableSqliteDatabase = Pick<Database, "loadExtension">;

let _Database: DatabaseConstructor;
let _sqliteVecLoad: ((db: LoadableSqliteDatabase) => void) | null;

if (isBun) {
  // Dynamic string prevents tsc from resolving bun:sqlite on Node.js builds
  const bunSqlite = "bun:" + "sqlite";
  const BunDatabase = (await import(/* @vite-ignore */ bunSqlite)).Database;

  // See: https://bun.com/docs/runtime/sqlite#setcustomsqlite
  if (process.platform === "darwin") {
    const homebrewPaths = [
      "/opt/homebrew/opt/sqlite/lib/libsqlite3.dylib",  // Apple Silicon
      "/usr/local/opt/sqlite/lib/libsqlite3.dylib",     // Intel
    ];
    for (const p of homebrewPaths) {
      try {
        BunDatabase.setCustomSQLite(p);
        break;
      } catch {}
    }
  }

  _Database = BunDatabase;

  // setCustomSQLite may have silently failed — test that extensions actually work.
  try {
    const { getLoadablePath } = await import("sqlite-vec");
    const vecPath = getLoadablePath();
    const testDb = new BunDatabase(":memory:");
    testDb.loadExtension(vecPath);
    testDb.close();
    _sqliteVecLoad = (db: LoadableSqliteDatabase) => db.loadExtension(vecPath);
  } catch {
    // Vector search won't work, but BM25 and other operations are unaffected.
    _sqliteVecLoad = null;
  }
} else {
  // Dual-runtime: better-sqlite3 matches Database at runtime; published types do not share an interface with bun:sqlite.
  _Database = (await import("better-sqlite3")).default as DatabaseConstructor;
  const sqliteVec = await import("sqlite-vec");
  _sqliteVecLoad = (db: LoadableSqliteDatabase) => sqliteVec.load(db as Parameters<typeof sqliteVec.load>[0]);
}

/** True for SQLite's lock-contention errors (`SQLITE_BUSY*`, "database is locked"). */
export function isBusyError(err: unknown): boolean {
  if (typeof err !== "object" || err === null) return false;
  const code = "code" in err ? err.code : undefined;
  if (code === "SQLITE_BUSY" || code === "SQLITE_BUSY_SNAPSHOT") return true;
  const message = "message" in err ? err.message : undefined;
  return typeof message === "string" && /database is locked|database is busy|SQLITE_BUSY/i.test(message);
}

/** Synchronous sleep, for callers that must retry without yielding the event loop. */
export function sleepSync(ms: number): void {
  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);
}

/**
 * Switch a connection to WAL, retrying on `SQLITE_BUSY` within the busy-timeout
 * budget. Unlike ordinary writes, migrating the journal needs a brief exclusive
 * lock and does NOT invoke the busy handler, so concurrent first-time opens of a
 * cold database throw "database is locked" even with `busy_timeout` set. Once the
 * database is already WAL the pragma is a cheap no-op that does not contend.
 */
function enableWal(db: Database, budgetMs: number): void {
  const deadline = Date.now() + Math.max(budgetMs, 0);
  for (let attempt = 0; ; attempt++) {
    try {
      db.exec("PRAGMA journal_mode = WAL");
      return;
    } catch (err) {
      if (!isBusyError(err) || Date.now() >= deadline) throw err;
      sleepSync(Math.min(5 + attempt, 25));
    }
  }
}

/**
 * Open a SQLite database. Works with both bun:sqlite and better-sqlite3.
 *
 * `bun:sqlite` and `better-sqlite3` both default `busy_timeout` to 0, so
 * concurrent writers throw `SQLITE_BUSY` instead of waiting. WAL improves
 * read-while-write concurrency but does not serialise writers. Setting the
 * timeout at connection open makes parallel processes (e.g. an `update` or
 * `query` racing a long `embed`, or a first-open schema migration racing any
 * routine command) queue at batch boundaries instead of failing on contact.
 *
 * WAL is enabled here too (with a bounded retry) so connection-level pragmas
 * live in one place and the cold-database journal migration survives concurrent
 * opens.
 *
 * Default 120_000 ms outlasts the worst-case batch commit on a multi-GB
 * index. Override with `QMD_SQLITE_BUSY_TIMEOUT` (value in milliseconds; `0`
 * restores the upstream fail-fast behaviour). See
 * https://bun.sh/docs/api/sqlite#busy-timeout.
 */
export function openDatabase(path: string): Database {
  const db = new _Database(path) as Database;
  const busyTimeoutMs = busyTimeoutFromEnv();
  db.exec(`PRAGMA busy_timeout = ${busyTimeoutMs}`);
  enableWal(db, busyTimeoutMs);
  return db;
}

function busyTimeoutFromEnv(): number {
  const raw = process.env.QMD_SQLITE_BUSY_TIMEOUT;
  const parsed = raw !== undefined && raw !== "" ? Number(raw) : Number.NaN;
  return Number.isFinite(parsed) && parsed >= 0 ? Math.floor(parsed) : 120_000;
}

/** What an existing database file says about itself, read before any write. */
export type StoreProbe = {
  /** `PRAGMA user_version`; 0 for a file that does not exist yet. */
  userVersion: number;
  /** True when the file holds an index: an FTS table, or any document or content row. */
  hasStore: boolean;
};

/** A store open the build refuses, raised before the file is written. */
export class StoreOpenRefusedError extends Error {
  readonly code = "QMD_STORE_OPEN_REFUSED";
  constructor(message: string) {
    super(message);
    this.name = "StoreOpenRefusedError";
  }
}

/** Read `user_version` and whether the schema holds an index from an open connection. */
export function readStoreProbe(db: Database): StoreProbe {
  // One read snapshot: a creator committing between the two reads would
  // otherwise show an index with its version not yet stamped.
  db.exec(`BEGIN`);
  try {
    return readStoreProbeSnapshot(db);
  } finally {
    db.exec(`ROLLBACK`);
  }
}

function readStoreProbeSnapshot(db: Database): StoreProbe {
  const versionRow = db.prepare(`PRAGMA user_version`).get() as Record<string, number> | undefined;
  const version = versionRow ? Object.values(versionRow)[0] : 0;
  const userVersion = typeof version === "number" ? version : Number(version) || 0;
  const tables = new Set(
    (db.prepare(`SELECT name FROM sqlite_master WHERE type = 'table' AND name IN ('documents_fts', 'documents', 'content')`).all() as { name: string }[])
      .map((row) => row.name),
  );
  let hasStore = tables.has("documents_fts");
  for (const table of ["documents", "content"]) {
    if (!hasStore && tables.has(table)) hasStore = Boolean(db.prepare(`SELECT 1 FROM ${table} LIMIT 1`).get());
  }
  return { userVersion, hasStore };
}

function probeFilePath(path: string): string | null {
  if (path === "" || path === ":memory:") return null;
  if (!path.startsWith("file:")) return path;
  try {
    const url = new URL(path);
    return url.pathname === "" || url.pathname === ":memory:" ? null : decodeURIComponent(url.pathname);
  } catch {
    return null;
  }
}

function fileBytes(path: string): number {
  try {
    return statSync(path).size;
  } catch {
    return 0;
  }
}

/**
 * The `user_version` in the 100-byte header (big-endian at offset 60) of a
 * WAL-mode database file, or null when the file is not a SQLite database or is
 * not in WAL mode (opening a rollback-journal file for writing would switch it,
 * so such a file takes the read-only probe). Only the main file is read, so it
 * is the answer only while no WAL carries newer frames.
 */
function headerUserVersion(file: string): number | null {
  const header = Buffer.alloc(100);
  const fd = openSync(file, "r");
  try {
    if (readSync(fd, header, 0, 100, 0) < 100) return null;
  } finally {
    closeSync(fd);
  }
  const isWal = header.readUInt8(18) === 2 && header.readUInt8(19) === 2;
  return isWal && header.toString("latin1", 0, 16) === "SQLite format 3\0" ? header.readInt32BE(60) : null;
}

/**
 * Read a store file's `user_version` without writing to it. A file that is
 * absent, or empty with no WAL, is a store that does not exist yet. A stamped
 * file with no WAL or shared-memory sidecar is read from its header, so the
 * probe creates no file at all. Otherwise a read-only connection reads through
 * the WAL; it neither switches the journal mode nor checkpoints or removes the
 * WAL when it closes, so the database and its WAL keep their bytes.
 */
export function probeStoreFile(path: string, inspect?: (readonly: Database, probe: StoreProbe) => void): StoreProbe {
  const file = probeFilePath(path);
  if (file === null || (fileBytes(file) === 0 && fileBytes(`${file}-wal`) === 0)) {
    return { userVersion: 0, hasStore: false };
  }
  if (!existsSync(`${file}-wal`) && !existsSync(`${file}-shm`)) {
    const stamped = headerUserVersion(file);
    // A stamp means an index was created; only an unstamped file needs its schema read.
    if (stamped !== null && stamped !== 0) return { userVersion: stamped, hasStore: true };
  }
  const db = new _Database(file, { readonly: true }) as Database;
  try {
    db.exec(`PRAGMA busy_timeout = ${busyTimeoutFromEnv()}`);
    const probe = readStoreProbe(db);
    inspect?.(db, probe);
    return probe;
  } finally {
    db.close();
  }
}

/**
 * Open a store database after `refuse` has judged the file as it is on disk.
 * The judgement reads through a read-only connection before the WAL switch, so
 * a refused open leaves the database and its WAL exactly as they were.
 */
export function openStoreDatabase(
  path: string,
  refuse: (probe: StoreProbe) => string | null,
  inspect?: (readonly: Database, probe: StoreProbe) => void,
): Database {
  const message = refuse(probeStoreFile(path, inspect));
  if (message !== null) throw new StoreOpenRefusedError(message);
  return openDatabase(path);
}

/**
 * Common subset of the Database interface used throughout QMD.
 */
export interface Database {
  /** Both drivers expose it; true while a transaction or savepoint is open. */
  readonly inTransaction: boolean;
  exec(sql: string): void;
  prepare(sql: string): Statement;
  loadExtension(path: string): void;
  // Both drivers return the wrapped function with variant methods attached
  // (better-sqlite3 and bun:sqlite each expose .immediate/.deferred/.exclusive).
  transaction<T extends (...args: SQLiteValue[]) => unknown>(fn: T): T & { immediate: T };
  close(): void;
}

export interface Statement {
  run(...params: SQLiteValue[]): { changes: number; lastInsertRowid: number | bigint };
  get<T = unknown>(...params: SQLiteValue[]): T | undefined;
  all<T = unknown>(...params: SQLiteValue[]): T[];
  iterate<T = unknown>(...params: SQLiteValue[]): IterableIterator<T>;
}

/**
 * Load the sqlite-vec extension into a database.
 *
 * Throws with platform-specific fix instructions when the extension is
 * unavailable.
 */
export function loadSqliteVec(db: Database): void {
  if (!_sqliteVecLoad) {
    const hint = isBun && process.platform === "darwin"
      ? "On macOS with Bun, install Homebrew SQLite: brew install sqlite\n" +
        "Or install qmd with npm instead: npm install -g @tobilu/qmd"
      : "Ensure the sqlite-vec native module is installed correctly.";
    throw new Error(`sqlite-vec extension is unavailable. ${hint}`);
  }
  _sqliteVecLoad(db);
}
