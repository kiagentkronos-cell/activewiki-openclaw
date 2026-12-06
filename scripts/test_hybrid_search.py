#!/usr/bin/env python3
"""Tests für die Hybrid-Suche (FTS5-Sidecar + RRF-Fusion).

Abdeckung (alles auf Temp-DBs, der Produktivindex wird NICHT angefasst):
  1. _fts_reconcile: Insert-Pflege, Idempotenz (2. Lauf = 0/0), Delete-Pflege
  2. _fts_match_variants: Phrase → AND → OR-Kaskade, Stoppwort-Filter,
     Quote-Escaping
  3. _fts_search: bm25-Treffer + Scope-Filter (rowid = chunks.id),
     fehlender Sidecar → leere Liste
  4. _rrf_fuse: RRF k=60 Reihenfolge + Formel-Check
  5. cmd_fts_backfill: Bau/Reparatur aus der chunks-Tabelle (in_sync)
  6. Rollback-Schalter _hybrid_disabled (NO_HYBRID Env)
  7. --no-hybrid / fehlender Sidecar: bit-faithful das alte reine
     Vektor-Ranking (Mini-Fixtur, exakt die Legacy-Ergebnisstruktur)
  8. Hybridpfad Ende-zu-Ende: RRF-Umordnung + "rrf"-Feld nur im
     Hybridpfad

Lauf aus dem scripts-Ordner: python3 test_hybrid_search.py
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

# ── Config-Bootstrap: Temp-Config vor dem vectordb-Import ────────────────
# vectordb.py liest beim Import activewiki.json (wikis_root fuer logs/,
# Embed-Defaults). Wir zeigen per ACTIVEWIKI_CONFIG auf eine minimale
# Temp-Config, damit der Test ohne Installation lauffaehig ist.
_TMP_ROOT = Path(tempfile.mkdtemp(prefix="aw-hybrid-test-"))
_TMP_CONFIG = _TMP_ROOT / "activewiki.json"
_TMP_CONFIG.write_text(json.dumps({
    "wikis_root": str(_TMP_ROOT),
    "ollama": {"url": "http://127.0.0.1:1", "embed_model": "test-embed", "embed_dims": 8},
    "llm": {"model": "test-model", "url": "http://127.0.0.1:1"},
    "vectordb": {"index_path": "vectordb/index.sqlite"},
}), encoding="utf-8")
os.environ["ACTIVEWIKI_CONFIG"] = str(_TMP_CONFIG)

import vectordb as vdb  # noqa: E402


class HybridBase(unittest.TestCase):
    """Temp-Szenerie: chunks-Tabelle + FTS-Sidecar im Temp-Ordner."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.db_path = self.root / "index.sqlite"
        self.fts_path = self.root / "search.fts.sqlite"
        # Module-Pfade auf Temp umhängen (Produktion bleibt unberührt)
        self._old_db, self._old_fts = vdb.DB_PATH, vdb.FTS_PATH
        vdb.DB_PATH, vdb.FTS_PATH = self.db_path, self.fts_path
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """CREATE TABLE chunks (
                id INTEGER PRIMARY KEY, scope TEXT NOT NULL, kind TEXT NOT NULL,
                ref TEXT NOT NULL, section TEXT, chunk_idx INTEGER NOT NULL,
                content TEXT NOT NULL, content_hash TEXT NOT NULL DEFAULT '',
                embedding BLOB NOT NULL, UNIQUE(scope, kind, ref, chunk_idx))"""
        )
        conn.commit()
        self.conn = conn

    def tearDown(self) -> None:
        self.conn.close()
        vdb.DB_PATH, vdb.FTS_PATH = self._old_db, self._old_fts
        self._tmp.cleanup()

    def add_chunk(self, cid: int, scope: str, content: str) -> None:
        self.conn.execute(
            "INSERT INTO chunks(id, scope, kind, ref, section, chunk_idx, content, embedding)"
            " VALUES (?,?,'source','t', '',0,?,x'00')",
            (cid, scope, content),
        )
        self.conn.commit()


class TestReconcile(HybridBase):
    def test_insert_idempotent_delete(self) -> None:
        self.add_chunk(1, "private", "Musterbank Jahresbilanz Kennzahlen")
        self.add_chunk(2, "public", "Bussystem Wartung Inbetriebnahme")
        added, removed = vdb._fts_reconcile(self.conn)
        self.assertEqual((added, removed), (2, 0))
        # Idempotenz: zweiter Lauf ändert nichts
        self.assertEqual(vdb._fts_reconcile(self.conn), (0, 0))
        # Delete-Pflege
        self.conn.execute("DELETE FROM chunks WHERE id=2")
        self.conn.commit()
        self.assertEqual(vdb._fts_reconcile(self.conn), (0, 1))
        fts = sqlite3.connect(self.fts_path)
        self.assertEqual(
            [r[0] for r in fts.execute("SELECT rowid FROM chunks_fts ORDER BY rowid")], [1])
        fts.close()


class TestMatchVariants(unittest.TestCase):
    def test_cascade_order_and_stopwords(self) -> None:
        variants = vdb._fts_match_variants("Wie hoch ist die Bilanzsumme")
        self.assertEqual(variants[0], '"Wie hoch ist die Bilanzsumme"')  # Phrase zuerst
        self.assertIn("AND", variants[1])   # AND ohne Stoppwörter
        self.assertNotIn('"die"', variants[1])
        self.assertIn('"Bilanzsumme"', variants[1])
        self.assertIn("OR", variants[2])
        self.assertNotIn('"ist"', variants[2])

    def test_quote_escaping(self) -> None:
        variants = vdb._fts_match_variants('Mit "Anführungszeichen"')
        self.assertIn('""', variants[0])  # FTS5-Quote-Escape


class TestFtsSearch(HybridBase):
    def setUp(self) -> None:
        super().setUp()
        self.add_chunk(10, "private", "Musterort Grundsteuer Hebesatz")
        self.add_chunk(11, "public", "Rollladenantrieb Anlernmodus Endschalter")
        vdb._fts_reconcile(self.conn)

    def test_hit_and_scope_filter(self) -> None:
        self.assertEqual(vdb._fts_search("Musterort", 20, None), [10])
        # Scope-Filter: privater Treffer muss bei public verschwinden
        self.assertEqual(vdb._fts_search("Musterort", 20, ["public"]), [])
        self.assertEqual(vdb._fts_search("Rollladenantrieb", 20, ["public"]), [11])

    def test_missing_sidecar_returns_empty(self) -> None:
        self.fts_path.unlink()
        self.assertEqual(vdb._fts_search("Rollladenantrieb", 20, None), [])


class TestRRF(unittest.TestCase):
    def test_fusion_order(self) -> None:
        fused = vdb._rrf_fuse([[1, 2, 3], [2, 3, 4]])
        # 2 und 3 liegen in beiden Listen → vor 1 und 4
        self.assertEqual([i for i, _ in fused][:2], [2, 3])
        self.assertAlmostEqual(
            dict(fused)[1], 1.0 / (vdb.RRF_K + 1), places=12)


class TestFtsBackfill(HybridBase):
    def test_backfill_builds_and_reports(self) -> None:
        self.add_chunk(1, "public", "Heizung Kessel Vorlauf Temperatur")
        self.add_chunk(2, "private", "Gartenhecke Schnitt Werkzeug Pflege")
        report = vdb.cmd_fts_backfill()
        self.assertEqual(report["added"], 2)
        self.assertEqual(report["chunks"], 2)
        self.assertEqual(report["fts_rows"], 2)
        self.assertTrue(report["in_sync"])
        # Zweiter Lauf: nichts mehr zu tun
        report2 = vdb.cmd_fts_backfill()
        self.assertEqual((report2["added"], report2["removed"]), (0, 0))
        self.assertTrue(report2["in_sync"])


class TestRollbackSwitch(unittest.TestCase):
    def test_no_hybrid_env(self) -> None:
        old = os.environ.get("NO_HYBRID")
        try:
            os.environ["NO_HYBRID"] = "1"
            self.assertTrue(vdb._hybrid_disabled())
            os.environ["NO_HYBRID"] = "0"
            self.assertFalse(vdb._hybrid_disabled())
            del os.environ["NO_HYBRID"]
            self.assertFalse(vdb._hybrid_disabled())
        finally:
            if old is not None:
                os.environ["NO_HYBRID"] = old


class VectorFixtureBase(HybridBase):
    """5 Chunks mit streng fallendem Cosine-Abstand zur Query-Richtung e0
    (score(chunk_i) = ALPHA[i-1]) — Mini-Fixtur für Suchpfad-Tests.
    embed ist gemockt; es wird kein VLLM/Netzwerk gebraucht."""

    ALPHA = [0.90, 0.85, 0.80, 0.70, 0.60]
    CONTENTS = [
        "Heizung Kessel Vorlauf Temperatur Wartung",
        "Gartenhecke Schnitt Werkzeug Pflegeplan",
        "Kellerfeuchte Ursache Sanierung Putz",
        "Fenster Abdichtung Dichtung Gummi tauschen",
        "Dachdaemmung Mineralfaser Aufbau Gefaelle",
    ]

    def setUp(self) -> None:
        super().setUp()
        d = vdb.EMBED_DIMS
        for i, (a, text) in enumerate(zip(self.ALPHA, self.CONTENTS), start=1):
            v = np.zeros(d, dtype=np.float32)
            v[0] = a
            v[1] = math.sqrt(max(0.0, 1.0 - a * a))
            self.conn.execute(
                "INSERT INTO chunks(id, scope, kind, ref, section, chunk_idx,"
                " content, embedding) VALUES (?, 'public', 'wiki', ?, '', 0, ?, ?)",
                (i, f"slug-{i}", text, v.tobytes()),
            )
        self.conn.commit()
        self._old_cache = vdb.SEARCH_CACHE_DIR
        vdb.SEARCH_CACHE_DIR = self.root / "search_cache"
        self._old_embed = vdb.embed
        q = np.zeros(d, dtype=np.float32)
        q[0] = 1.0
        vdb.embed = lambda texts: np.stack([q] * len(texts))

    def tearDown(self) -> None:
        vdb.embed = self._old_embed
        vdb.SEARCH_CACHE_DIR = self._old_cache
        super().tearDown()


class TestNoHybridIsLegacy(VectorFixtureBase):
    """--no-hybrid (hybrid=False) und ein fehlender Sidecar müssen exakt
    das reine Vektor-Ranking des Vor-Port-Codes liefern: Reihenfolge nach
    Cosine, Ergebnisfelder ohne "rrf"."""

    def test_hybrid_false_equals_pure_vector(self) -> None:
        # Sidecar vorhanden (Hybrid würde umordnen) → hybrid=False ignoriert ihn
        vdb._fts_reconcile(self.conn)
        res = vdb.search("Fenster Dichtung", k=5, hybrid=False)
        self.assertEqual([r["id"] for r in res], [1, 2, 3, 4, 5])
        for r in res:
            self.assertNotIn("rrf", r)
            self.assertAlmostEqual(r["score"], self.ALPHA[r["id"] - 1], places=5)

    def test_missing_sidecar_falls_back(self) -> None:
        # Kein Sidecar → Default-Pfad verhält sich wie der Legacy-Pfad
        res = vdb.search("Fenster Dichtung", k=5)
        self.assertEqual([r["id"] for r in res], [1, 2, 3, 4, 5])
        for r in res:
            self.assertNotIn("rrf", r)

    def test_no_hybrid_env_switch(self) -> None:
        vdb._fts_reconcile(self.conn)
        old = os.environ.get("NO_HYBRID")
        os.environ["NO_HYBRID"] = "1"
        try:
            res = vdb.search("Fenster Dichtung", k=5)  # hybrid=None → Env gilt
        finally:
            if old is not None:
                os.environ["NO_HYBRID"] = old
            else:
                del os.environ["NO_HYBRID"]
        self.assertEqual([r["id"] for r in res], [1, 2, 3, 4, 5])
        for r in res:
            self.assertNotIn("rrf", r)


class TestHybridPathEndToEnd(VectorFixtureBase):
    def test_rrf_reorders_and_carries_rrf_field(self) -> None:
        vdb._fts_reconcile(self.conn)
        # Phrase "Fenster Dichtung" trifft nirgends direkt; die AND-Variante
        # trifft Chunk 4. Vektorpool: 1,2,3,4,5 → RRF schiebt Chunk 4 (Vektor-
        # Rang 4 + FTS-Rang 1) auf Platz 1: 1/64 + 1/61 > 1/61 (Chunk 1).
        res = vdb.search("Fenster Dichtung", k=5)
        self.assertEqual([r["id"] for r in res], [4, 1, 2, 3, 5])
        self.assertIn("rrf", res[0])
        # score bleibt der rohe Vektor-Score
        self.assertAlmostEqual(res[0]["score"], self.ALPHA[3], places=5)
        # Kein FTS-Treffer (Unique-Wort fehlt überall) → Legacy-Reihenfolge
        res2 = vdb.search("Niemandswort Unique", k=5)
        self.assertEqual([r["id"] for r in res2], [1, 2, 3, 4, 5])
        for r in res2:
            self.assertNotIn("rrf", r)

    def test_scope_filter_on_both_paths(self) -> None:
        # privater FTS-Treffer, Query liegt vektorseitig auf public-Chunks
        self.conn.execute(
            "INSERT INTO chunks(id, scope, kind, ref, section, chunk_idx, content, embedding)"
            " VALUES (6, 'private', 'wiki', 'slug-6', '', 0, 'Fenster Dichtung Spezialfall',"
            " ?)",
            (np.zeros(vdb.EMBED_DIMS, dtype=np.float32).tobytes(),),
        )
        self.conn.commit()
        vdb._fts_reconcile(self.conn)
        res_public = vdb.search("Fenster Dichtung", k=5, allowed_scopes=["public"])
        self.assertNotIn(6, [r["id"] for r in res_public])
        # public-Treffer aus dem FTS-Pfad bleibt erhalten (Chunk 4, AND-Variante)
        self.assertIn(4, [r["id"] for r in res_public])


if __name__ == "__main__":
    unittest.main(verbosity=2)
