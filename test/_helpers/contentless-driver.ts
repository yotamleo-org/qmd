/**
 * Process entry point that drives one qmd build against one store file, for
 * test/contentless-migration.test.ts. The same file runs inside the baseline,
 * bridge (B) and current (C) source trees: test/_helpers/qmd-builds.ts copies
 * it into each tree with its `../../src/` imports rewritten to `./src/`, so
 * each build is exercised through its own store code, in a real process that a
 * test can kill.
 *
 * Usage: driver <command> <dbPath> [argument]
 * Prints one JSON line on stdout. Exits 1 with the message on stderr when the
 * command throws, which is how a refused open reaches the test.
 */
import { createHash } from "node:crypto";

type Doc = { collection: string; path: string; title: string; body: string; active?: boolean };
type SeedSpec = { docs: Doc[]; vectors?: boolean };
type MigrationHooks = { _setContentlessMigrationHookForTesting?: (hook: (phase: string) => void) => void };

const [command, dbPath, argument] = process.argv.slice(2);

function sha(text: string): string {
  return createHash("sha256").update(text).digest("hex");
}

async function main(): Promise<unknown> {
  const store = await import("../../src/store.js");
  const dbmod = await import("../../src/db.js");

  switch (command) {
    case "open": {
      const s = store.createStore(dbPath!);
      try {
        return describe(s.db);
      } finally {
        s.close();
      }
    }
    case "seed": {
      const spec = JSON.parse(argument!) as SeedSpec;
      const s = store.createStore(dbPath!);
      try {
        const now = "2026-01-01T00:00:00.000Z";
        for (const doc of spec.docs) {
          const hash = sha(doc.body);
          store.insertContent(s.db, hash, doc.body, now);
          store.insertDocument(s.db, doc.collection, doc.path, doc.title, hash, now, now);
          if (doc.active === false) s.db.prepare(`UPDATE documents SET active = 0 WHERE collection = ? AND path = ?`).run(doc.collection, doc.path);
        }
        if (spec.vectors) {
          s.ensureVecTable(3);
          const hashes = s.db.prepare(`SELECT DISTINCT hash FROM documents WHERE active = 1 ORDER BY hash`).all() as { hash: string }[];
          hashes.forEach((row, i) => {
            store.insertEmbedding(s.db, row.hash, 0, 0, new Float32Array([1, i % 5, (i * 3) % 7]), "test-model", now, 1, "test-fingerprint");
          });
        }
        return describe(s.db);
      } finally {
        s.close();
      }
    }
    case "digest": {
      const queries = (JSON.parse(argument ?? "[]") as string[]);
      const db = dbmod.openDatabase(dbPath!);
      try {
        const rows = (sql: string) => db.prepare(sql).all() as Record<string, unknown>[];
        const documents = sha(JSON.stringify(rows(`SELECT collection, path, title, hash, active FROM documents ORDER BY collection, path`)));
        const content = sha(JSON.stringify(rows(`SELECT hash, doc FROM content ORDER BY hash`)));
        const contentVectors = sha(JSON.stringify(rows(`SELECT hash, seq, pos, model, total_chunks FROM content_vectors ORDER BY hash, seq`)));
        const hits: Record<string, string[]> = {};
        for (const query of queries) hits[query] = store.searchFTS(db, query, 20).map((r) => `${r.displayPath}`);
        return { documents, content, contentVectors, hits, ...describe(db) };
      } finally {
        db.close();
      }
    }
    case "stamp-kill": {
      // Leave `user_version` and one cache row in the WAL, then die before any
      // checkpoint: the state a crashed process leaves behind.
      const db = dbmod.openDatabase(dbPath!);
      db.exec(`PRAGMA wal_autocheckpoint = 0`);
      db.prepare(`INSERT OR REPLACE INTO llm_cache (hash, result, created_at) VALUES ('stamp-kill', 'x', 'now')`).run();
      db.exec(`PRAGMA user_version = ${Number(argument)}`);
      process.kill(process.pid, "SIGKILL");
      return null;
    }
    case "damage-kill": {
      // Run the damage SQL and die with it still in the WAL.
      const db = dbmod.openDatabase(dbPath!);
      db.exec(`PRAGMA wal_autocheckpoint = 0`);
      db.exec(argument!);
      process.kill(process.pid, "SIGKILL");
      return null;
    }
    case "legacy-vectors": {
      // Rewind a store seeded without vectors to version 1: a legacy hash_seq
      // vec0 table holds one vector per document hash.
      const db = dbmod.openDatabase(dbPath!);
      try {
        dbmod.loadSqliteVec(db);
        db.exec(`CREATE VIRTUAL TABLE vectors_vec USING vec0(hash_seq TEXT PRIMARY KEY, embedding float[3] distance_metric=cosine, chunk_size=8)`);
        const hashes = db.prepare(`SELECT DISTINCT hash FROM documents WHERE active = 1 ORDER BY hash`).all() as { hash: string }[];
        hashes.forEach((row, i) => {
          db.prepare(`INSERT INTO content_vectors (hash, seq, pos, model, embed_fingerprint, total_chunks, embedded_at) VALUES (?, 0, 0, 'test-model', 'test-fingerprint', 1, 'now')`).run(row.hash);
          db.prepare(`INSERT INTO vectors_vec (hash_seq, embedding) VALUES (?, ?)`).run(`${row.hash}_0`, new Float32Array([1, i % 5, (i * 3) % 7]));
        });
        db.exec(`PRAGMA user_version = 1`);
        return describe(db);
      } finally {
        db.close();
      }
    }
    case "check": {
      // Read-only judgement of the store: integrity, posting set, leftover shadows.
      const db = dbmod.openDatabase(dbPath!);
      try {
        const integrity = (db.prepare(`PRAGMA integrity_check`).all() as Record<string, string>[]).map((r) => Object.values(r)[0]);
        let ftsIntegrity = "ok";
        try {
          db.exec(`INSERT INTO documents_fts(documents_fts) VALUES('integrity-check')`);
        } catch (err) {
          ftsIntegrity = err instanceof Error ? err.message : String(err);
        }
        const ids = (sql: string) => (db.prepare(sql).all() as { id: number }[]).map((r) => r.id);
        return {
          integrity,
          ftsIntegrity,
          postingIds: ids(`SELECT id FROM documents_fts_docsize ORDER BY id`),
          activeIds: ids(`SELECT id FROM documents WHERE active = 1 ORDER BY id`),
          shadowTables: (db.prepare(`SELECT name FROM sqlite_master WHERE type = 'table' AND (name LIKE 'documents\\_fts\\_rebuild\\_%' ESCAPE '\\' OR name LIKE 'documents\\_fts\\_snapshot\\_%' ESCAPE '\\') ORDER BY name`).all() as { name: string }[]).map((r) => r.name),
          ...describe(db),
        };
      } finally {
        db.close();
      }
    }
    case "migrate-pause": {
      // Hold the migration at a phase for a while, so another process can race it.
      const [phase, ms] = argument!.split(":");
      const hooks: MigrationHooks = store;
      hooks._setContentlessMigrationHookForTesting?.((reached) => {
          if (reached === phase) dbmod.sleepSync(Number(ms));
        });
      const s = store.createStore(dbPath!);
      try {
        return describe(s.db);
      } finally {
        s.close();
      }
    }
    case "migrate-kill": {
      const phase = argument!;
      const hooks: MigrationHooks = store;
      hooks._setContentlessMigrationHookForTesting?.((reached) => {
          if (reached === phase) process.kill(process.pid, "SIGKILL");
        });
      const s = store.createStore(dbPath!);
      s.close();
      return { survived: true };
    }
    default:
      throw new Error(`unknown driver command: ${command}`);
  }
}

function describe(db: import("../../src/db.js").Database): Record<string, unknown> {
  const one = <T>(sql: string): T | undefined => db.prepare(sql).get() as T | undefined;
  const userVersion = Object.values(one<Record<string, number>>(`PRAGMA user_version`) ?? {})[0] ?? 0;
  const ftsSql = one<{ sql: string }>(`SELECT sql FROM sqlite_master WHERE name = 'documents_fts'`)?.sql ?? null;
  const triggers = (db.prepare(`SELECT name FROM sqlite_master WHERE type = 'trigger' ORDER BY name`).all() as { name: string }[]).map((r) => r.name);
  const tables = (db.prepare(`SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name`).all() as { name: string }[]).map((r) => r.name);
  const marker = one<{ value: string }>(`SELECT value FROM store_config WHERE key = 'fts_cjk_normalized_version'`)?.value ?? null;
  const vectorRows = tables.includes("vector_rows") ? one<{ c: number }>(`SELECT COUNT(*) AS c FROM vector_rows`)?.c ?? 0 : 0;
  return { userVersion, ftsSql, triggers, tables, marker, vectorRows };
}

try {
  process.stdout.write(`${JSON.stringify(await main())}\n`);
} catch (err) {
  process.stderr.write(`${err instanceof Error ? err.message : String(err)}\n`);
  process.exit(1);
}
