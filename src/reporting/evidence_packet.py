"""Evidence packet: a run's aggregate diagnostics, stripped of identifiers, for review elsewhere.

Data sources / inputs: the artifacts tree of a finished run (reports, decision log,
run events, execution log), the run's panel (only to learn which values identify a
person or a record), and ``configs/pipeline.yaml`` for the identification columns.
Created: 2026-11-30
Last modified: 2026-11-30
Changelog: 2026-11-30 — first version (real-data runs happen in an isolated environment).

Why: the real panel lives in an isolated production environment. The defaults are
re-checked there (ledger 9.8, fusion rule review, detector comparison, drift), and an
independent reviewer reads the results there too. This module builds what that
reviewer reads: an allowlist of aggregate outputs, identifiers replaced by keyed hashes,
absolute paths and e-mail addresses removed, and a leak scan that fails closed.

Threat model, stated in the packet: only aggregate files on the allowlist are copied
(no spreadsheets, dashboards, figures, models or data). Every value of the entity,
identification and identity columns is a "sensitive token"; a token found in a copied
file is replaced by ``ID_<hash>``, with a per-packet secret salt that is never written.
After redaction the packet is scanned again and refused if any sensitive token, e-mail
or home-directory path is still present. It cannot catch an identifier that is not in
those columns (for example a name typed into a free-text field), so the reviewer is
also told not to export row-level content.
"""
from __future__ import annotations

import hashlib
import json
import re
import secrets
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

# Relative to the artifacts directory. Aggregates only: no xlsx, html, png, models, data.
ALLOWLIST = (
    "reports/real_data_default_check.json", "reports/real_data_default_check.md",
    "reports/fusion_rule_review.json", "reports/fusion_rule_review.md",
    "reports/detector_comparison.json", "reports/detector_comparison.md",
    "reports/pattern_dominance_*.json", "reports/pattern_dominance_*.md",
    "reports/pattern_memory.json", "reports/pattern_memory.md",
    "reports/drift_report.json", "reports/drift_report.md",
    "reports/missing_zero_collision.json", "reports/missing_zero_collision.md",
    "reports/anomaly_report.md", "reports/model_documentation.md", "reports/model_card.md",
    "reports/datasheet.md", "reports/datasheet.json",
    "reports/**/label_gate*.json", "reports/**/label_gate*.md",
    "modeling_decisions.jsonl", "modeling_decisions.md",
    "logs/run_events.jsonl",
)
LOG_FILE = "logs/execution.log"
TEXT_SUFFIXES = frozenset({".json", ".jsonl", ".md", ".txt", ".log"})
LOG_LEVELS = ("| WARNING ", "| ERROR ", "| CRITICAL ")
MAX_FILE_BYTES = 5_000_000
SENSITIVE_NAME = re.compile(
    r"(nombre|name|dni|ruc|document|email|correo|telefono|phone|celular|direccion|address|"
    r"cuenta|account|matricula|clave|party|cliente|customer)", re.IGNORECASE)
TOKEN = re.compile(r"[A-Za-z0-9\-]+")
SIMPLE = re.compile(r"[A-Za-z0-9\-]+")
EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
HOME_PATH = re.compile(r"(?:[A-Za-z]:\\Users\\[^\\\s\"']+|/(?:Users|home)/[^/\s\"']+)")


class PacketLeak(RuntimeError):
    """The packet still holds identifying content after redaction; nothing may leave."""


@dataclass
class Redactor:
    """Replace sensitive tokens with keyed hashes; count what it replaced."""

    sensitive: frozenset
    salt: bytes = field(default_factory=lambda: secrets.token_bytes(32))
    counts: dict = field(default_factory=lambda: {"identifiers": 0, "emails": 0, "paths": 0})
    compounds: list = field(init=False, repr=False)

    def __post_init__(self):
        self.compounds = compound_tokens(self.sensitive)

    def pseudonym(self, value: str) -> str:
        return "ID_" + hashlib.sha256(self.salt + value.encode("utf-8")).hexdigest()[:12]

    def _token(self, match: re.Match) -> str:
        tok = match.group(0)
        if tok in self.sensitive:
            self.counts["identifiers"] += 1
            return self.pseudonym(tok)
        return tok

    def text(self, value: str) -> str:
        value, n = EMAIL.subn("<email>", value)
        self.counts["emails"] += n
        value, n = HOME_PATH.subn("<home>", value)
        self.counts["paths"] += n
        for compound in self.compounds:
            if compound in value:
                self.counts["identifiers"] += value.count(compound)
                value = value.replace(compound, self.pseudonym(compound))
        return TOKEN.sub(self._token, value)

    def obj(self, value):
        """Redact a parsed JSON value; numbers equal to an identifier become pseudonyms."""
        if isinstance(value, dict):
            return {self.text(str(k)): self.obj(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.obj(v) for v in value]
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return self._number(value)
        return value

    def _number(self, value):
        if isinstance(value, float) and not value.is_integer():
            return value
        key = str(int(value))
        if key in self.sensitive:
            self.counts["identifiers"] += 1
            return self.pseudonym(key)
        return value


def compound_tokens(sensitive: frozenset) -> list:
    """Sensitive values the word tokenizer cannot see whole (spaces, dots, underscores), longest first."""
    return sorted((t for t in sensitive if not SIMPLE.fullmatch(t)), key=len, reverse=True)


def _id_text(value) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def sensitive_columns(df: pd.DataFrame, declared: Iterable[str]) -> list:
    """Declared identifier columns present in ``df`` plus non-float columns named like one.

    Float columns are left out of the name heuristic: ``account_balance`` is a measurement,
    not an identifier, and hashing its values would only blur the report.
    """
    named = [c for c in df.columns
             if SENSITIVE_NAME.search(str(c)) and not pd.api.types.is_float_dtype(df[c])]
    return list(dict.fromkeys([c for c in declared if c and c in df.columns] + named))


def sensitive_tokens(df: pd.DataFrame, columns: Iterable[str], min_numeric_len: int = 6,
                     min_text_len: int = 4) -> frozenset:
    """Every distinct value of ``columns`` long enough not to collide with ordinary numbers."""
    out = set()
    for col in columns:
        for raw in pd.unique(df[col].dropna()):
            text = _id_text(raw)
            limit = min_numeric_len if text.isdigit() else min_text_len
            if len(text) >= limit:
                out.add(text)
    return frozenset(out)


def collect(artifacts: Path) -> list:
    """Allowlisted files that exist, as paths relative to ``artifacts``, sorted and unique."""
    found = {p for pattern in ALLOWLIST for p in artifacts.glob(pattern) if p.is_file()}
    return sorted(p.relative_to(artifacts) for p in found)


def _redact_file(src: Path, redactor: Redactor) -> str:
    raw = src.read_text(encoding="utf-8", errors="replace")
    if src.suffix == ".json":
        return json.dumps(redactor.obj(json.loads(raw)), indent=2, ensure_ascii=False, default=str)
    if src.suffix == ".jsonl":
        rows = [redactor.obj(json.loads(line)) for line in raw.splitlines() if line.strip()]
        return "\n".join(json.dumps(r, ensure_ascii=False, default=str) for r in rows) + "\n"
    return redactor.text(raw)


def _log_excerpt(artifacts: Path, redactor: Redactor) -> str | None:
    log = artifacts / LOG_FILE
    if not log.is_file():
        return None
    lines = [ln for ln in log.read_text(encoding="utf-8", errors="replace").splitlines()
             if any(level in ln for level in LOG_LEVELS)]
    return redactor.text("\n".join(lines[-2000:]) + "\n")


def leak_findings(text: str, sensitive: frozenset) -> list:
    """What in ``text`` would identify someone: sensitive tokens, e-mails, home paths."""
    tokens = {m.group(0) for m in TOKEN.finditer(text)} & sensitive
    tokens |= {t for t in compound_tokens(sensitive) if t in text}
    found = ["identifier"] * len(tokens)
    found += ["e-mail address"] * len(EMAIL.findall(text))
    found += ["home-directory path"] * len(HOME_PATH.findall(text))
    return found


def scan(directory: Path, sensitive: frozenset = frozenset()) -> dict:
    """Leak scan of every file under ``directory``: ``{relative path: {finding: count}}``.

    Files that are not plain text cannot be scanned, so they are findings themselves.
    """
    out = {}
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        if path.suffix not in TEXT_SUFFIXES:
            out[str(path.relative_to(directory))] = {"file type that cannot be scanned": 1}
            continue
        hits = leak_findings(path.read_text(encoding="utf-8", errors="replace"), sensitive)
        if hits:
            out[str(path.relative_to(directory))] = {h: hits.count(h) for h in sorted(set(hits))}
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(out: Path, rel: str, content: str, files: dict) -> None:
    target = out / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    files[rel] = {"bytes": target.stat().st_size, "sha256": _sha256(target)}


def build_packet(artifacts: Path, out: Path, sensitive: frozenset, context: Mapping) -> dict:
    """Copy, redact and scan; write ``manifest.json``. Raises ``PacketLeak`` if anything remains."""
    redactor = Redactor(sensitive)
    files, skipped = {}, {}
    out.mkdir(parents=True, exist_ok=True)
    for rel in collect(artifacts):
        src = artifacts / rel
        if src.stat().st_size > MAX_FILE_BYTES:
            skipped[str(rel)] = f"larger than {MAX_FILE_BYTES} bytes"
            continue
        _write(out, f"evidence/{rel.as_posix()}", _redact_file(src, redactor), files)
    excerpt = _log_excerpt(artifacts, redactor)
    if excerpt is not None:
        _write(out, "evidence/logs/execution_warnings.log", excerpt, files)
    manifest = {**redactor.obj(dict(context)), "files": files, "skipped": skipped,
                "redactions": redactor.counts, "sensitive_token_count": len(sensitive),
                "missing_expected": missing_core(files)}
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    leaks = scan(out, sensitive)     # the whole packet, manifest included
    if leaks:
        raise PacketLeak(f"identifying content left after redaction in {sorted(leaks)}; "
                         f"packet at {out} must not leave this environment")
    manifest["leak_scan"] = "clean"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return manifest


CORE = ("reports/real_data_default_check.json", "reports/fusion_rule_review.json",
        "reports/detector_comparison.json")


def missing_core(files: Mapping) -> list:
    """Core diagnostics the reviewer needs that this run did not produce."""
    return [c for c in CORE if f"evidence/{c}" not in files]
