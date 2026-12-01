"""Evidence packet: only aggregates leave, identifiers never do, and a leak stops the packet.

Data sources / inputs: small generated panels and artifact trees written in tmp_path.
Created: 2026-11-30
Last modified: 2026-11-30
Changelog: 2026-11-30 — first version.
           2026-12-01 — next steps printed by build and scan, per outcome.
"""
import hashlib
import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from src.reporting import evidence_packet as ep
from tools import real_data_evidence_packet as tool

IDS = ["90012345", "90067890", "AB-77-XY"]
# Home-directory paths are assembled so the repo-wide "no machine path in tests" guard stays meaningful.
MAC_HOME, LINUX_HOME = "/" + "Users/someone", "/" + "home/ana"


def _panel(path: Path) -> Path:
    rows = [{"codclavepartycli": e, "codmes": m, "monto": 100.0 + i, "codmatricula": f"MAT{e}",
             "despuestocolaborador": "Jefe de Agencia"}
            for i, e in enumerate(IDS) for m in (202401, 202402, 202403)]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _config(path: Path) -> Path:
    path.write_text("data:\n  identification_columns: [codmatricula]\n  entity_column: codclavepartycli\n"
                    "  time_column: codmes\n"
                    "dashboard:\n  identity_columns: [despuestocolaborador]\n", encoding="utf-8")
    return path


def _artifacts(root: Path) -> Path:
    rep = root / "reports"
    rep.mkdir(parents=True)
    check = {"decisions": {"second_detector": {"verdict": "keep"}}, "n_plantings": 10,
             "top_entities": [IDS[0], int(IDS[1])], "count": 2000, "share": 0.05}
    (rep / "real_data_default_check.json").write_text(json.dumps(check), encoding="utf-8")
    (rep / "real_data_default_check.md").write_text(f"Top case {IDS[2]} owned by MAT{IDS[0]}.\n",
                                                    encoding="utf-8")
    (rep / "fusion_rule_review.json").write_text(json.dumps({"note": MAC_HOME + "/x.csv"}),
                                                 encoding="utf-8")
    (rep / "detector_comparison.json").write_text(json.dumps({"who": "a.b@bank.pe"}), encoding="utf-8")
    (rep / "pattern_dominance_fusion.json").write_text(json.dumps({"rows": [{"ent": IDS[0]}]}),
                                                       encoding="utf-8")
    (rep / "oot_p95_fusion.xlsx").write_bytes(b"not copied")
    (rep / "pattern_dominance_fusion_diversified_queue.csv").write_text(f"{IDS[0]}\n", encoding="utf-8")
    (rep / "analyst_dashboard.html").write_text(IDS[0], encoding="utf-8")
    (root / "logs").mkdir()
    (root / "logs" / "execution.log").write_text(
        f"2026 | INFO     | modelo | loaded {IDS[0]}\n2026 | WARNING  | modelo | drift high for {IDS[1]}\n",
        encoding="utf-8")
    return root


def _text(directory: Path) -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in directory.rglob("*") if p.is_file())


def test_redactor_replaces_identifiers_but_keeps_metrics():
    r = ep.Redactor(frozenset({"90012345", "Jefe de Agencia"}))
    out = r.obj({"id": 90012345, "ids": ["90012345"], "n": 2000, "recall": 0.25,
                 "label": "Jefe de Agencia", "path": "C:\\Users\\pablo\\data.csv"})
    assert out["id"].startswith("ID_") and out["ids"][0] == out["id"]
    assert out["n"] == 2000 and out["recall"] == 0.25
    assert out["label"].startswith("ID_") and "<home>" in out["path"]
    assert r.counts["identifiers"] == 3 and r.counts["paths"] == 1


def test_pseudonyms_are_consistent_within_a_packet_and_differ_across_packets():
    a, b = ep.Redactor(frozenset({"90012345"})), ep.Redactor(frozenset({"90012345"}))
    assert a.text("90012345") == a.text("x 90012345 y").split()[1]
    assert a.pseudonym("90012345") != b.pseudonym("90012345")


def test_short_numbers_are_not_identifiers():
    df = pd.DataFrame({"ent": [12345, 1234567, 1234567.0], "name": ["Ana", "Luisa", None]})
    tokens = ep.sensitive_tokens(df, ["ent", "name"])
    assert tokens == frozenset({"1234567", "Luisa"})


def test_sensitive_columns_adds_columns_named_like_identifiers():
    df = pd.DataFrame({"ent": [1], "nombre_cliente": ["Ana"], "monto": [2.0], "email": ["a@b.pe"],
                       "account_balance": [10.5], "dni": [12345678]})
    assert ep.sensitive_columns(df, ["ent", "absent"]) == ["ent", "nombre_cliente", "email", "dni"]


def test_build_copies_only_the_allowlist_and_leaves_no_identifier(tmp_path):
    art = _artifacts(tmp_path / "artifacts")
    sensitive = frozenset(IDS + [f"MAT{e}" for e in IDS])
    manifest = ep.build_packet(art, tmp_path / "pkt", sensitive, {"git_commit": "abc"})
    names = set(manifest["files"])
    assert "evidence/reports/real_data_default_check.json" in names
    assert "evidence/logs/execution_warnings.log" in names
    assert not any(n.endswith((".xlsx", ".csv", ".html")) for n in names)
    text = _text(tmp_path / "pkt")
    assert not any(i in text for i in IDS) and "a.b@bank.pe" not in text and MAC_HOME not in text
    assert "loaded" not in text                                   # INFO lines are not copied
    assert manifest["leak_scan"] == "clean" and manifest["missing_expected"] == []


def test_manifest_hashes_match_and_metrics_survive_redaction(tmp_path):
    art = _artifacts(tmp_path / "artifacts")
    manifest = ep.build_packet(art, tmp_path / "pkt", frozenset(IDS), {"git_commit": "abc"})
    for name, meta in manifest["files"].items():
        assert hashlib.sha256((tmp_path / "pkt" / name).read_bytes()).hexdigest() == meta["sha256"]
    check = json.loads((tmp_path / "pkt/evidence/reports/real_data_default_check.json").read_text())
    assert check["count"] == 2000 and check["share"] == 0.05


def test_a_leak_after_redaction_stops_the_packet(tmp_path, monkeypatch):
    art = _artifacts(tmp_path / "artifacts")
    monkeypatch.setattr(ep, "_redact_file", lambda src, redactor: src.read_text(encoding="utf-8"))
    with pytest.raises(ep.PacketLeak, match="must not leave"):
        ep.build_packet(art, tmp_path / "pkt", frozenset(IDS), {})
    assert "leak_scan" not in json.loads((tmp_path / "pkt" / "manifest.json").read_text())


def test_scan_flags_identifiers_emails_paths_and_binary_files(tmp_path):
    (tmp_path / "a.md").write_text(f"{IDS[0]} mail x@y.com at {LINUX_HOME}/f", encoding="utf-8")
    (tmp_path / "b.png").write_bytes(b"\x89PNG")
    (tmp_path / "c.json").write_text('{"ok": 1}', encoding="utf-8")
    found = ep.scan(tmp_path, frozenset(IDS))
    assert set(found) == {"a.md", "b.png"}
    assert found["a.md"] == {"e-mail address": 1, "home-directory path": 1, "identifier": 1}


def test_missing_core_diagnostics_are_named(tmp_path):
    art = tmp_path / "artifacts"
    (art / "reports").mkdir(parents=True)
    (art / "reports" / "fusion_rule_review.json").write_text("{}", encoding="utf-8")
    manifest = ep.build_packet(art, tmp_path / "pkt", frozenset(), {})
    assert manifest["missing_expected"] == ["reports/real_data_default_check.json",
                                            "reports/detector_comparison.json"]


def test_cli_build_writes_prompt_and_zip_without_identifiers(tmp_path, capsys):
    art = _artifacts(tmp_path / "artifacts")
    panel, config = _panel(tmp_path / "data" / "data.csv"), _config(tmp_path / "pipeline.yaml")
    rc = tool.main(["build", "--artifacts", str(art), "--panel", str(panel), "--config", str(config),
                    "--out", str(tmp_path / "pkt")])
    assert rc == 0
    prompt = (tmp_path / "pkt" / "PROMPT.md").read_text(encoding="utf-8")
    assert "{{" not in prompt and "evidence/reports/real_data_default_check.json" in prompt
    assert (tmp_path / "pkt" / "results").is_dir()
    with zipfile.ZipFile(tmp_path / "pkt.zip") as z:
        blob = b"".join(z.read(n) for n in z.namelist())
    assert not any(i.encode() in blob for i in IDS + ["Jefe de Agencia"])
    manifest = json.loads((tmp_path / "pkt" / "manifest.json").read_text())
    assert set(manifest["identifier_columns_redacted"]) == {
        "codclavepartycli", "codmatricula", "despuestocolaborador"}
    assert json.loads(capsys.readouterr().out)["missing_expected"] == []


def test_cli_scan_exits_2_on_an_identifier(tmp_path):
    panel, config = _panel(tmp_path / "data" / "data.csv"), _config(tmp_path / "pipeline.yaml")
    results = tmp_path / "results"
    results.mkdir()
    (results / "EVAL_RESULTS.md").write_text("All good.", encoding="utf-8")
    args = ["scan", str(results), "--panel", str(panel), "--config", str(config)]
    assert tool.main(args) == 0
    (results / "EVAL_RESULTS.md").write_text(f"Case MAT{IDS[1]} looks odd.", encoding="utf-8")
    assert tool.main(args) == 2


def test_cli_refuses_flags_that_skip_a_needed_diagnostic(tmp_path):
    with pytest.raises(SystemExit, match="would skip"):
        tool.main(["build", "--run", "--artifacts", str(tmp_path), "--", "--no-default-check"])


def test_missing_panel_stops_instead_of_generating_one(tmp_path):
    with pytest.raises(SystemExit, match="not found"):
        tool.main(["build", "--artifacts", str(tmp_path), "--panel", str(tmp_path / "none.csv")])
    assert not (tmp_path / "none.csv").exists()


def test_build_prints_the_handover_steps_on_success(tmp_path, capsys):
    art = _artifacts(tmp_path / "artifacts")
    panel, config = _panel(tmp_path / "data" / "data.csv"), _config(tmp_path / "pipeline.yaml")
    tool.main(["build", "--artifacts", str(art), "--panel", str(panel), "--config", str(config),
               "--out", str(tmp_path / "pkt")])
    steps = " ".join(json.loads(capsys.readouterr().out)["next_steps"])
    assert "PROMPT.md" in steps and "scan" in steps and "results" in steps
    assert "9.12" in steps and "10.4" in steps and "section 6" in steps


def test_next_steps_after_a_failed_run_say_no_default_may_be_decided(tmp_path):
    manifest = {"missing_expected": ["reports/real_data_default_check.json"]}
    steps = " ".join(tool.build_next_steps(tmp_path, manifest, 1))
    assert "no default may be decided" in steps and "real_data_default_check" in steps
    assert "PROMPT.md" not in steps


def test_next_steps_after_a_refusal_keep_the_packet_inside(tmp_path, monkeypatch, capsys):
    art = _artifacts(tmp_path / "artifacts")
    panel, config = _panel(tmp_path / "data" / "data.csv"), _config(tmp_path / "pipeline.yaml")
    monkeypatch.setattr(ep, "_redact_file", lambda src, redactor: src.read_text(encoding="utf-8"))
    rc = tool.main(["build", "--artifacts", str(art), "--panel", str(panel), "--config", str(config),
                    "--out", str(tmp_path / "pkt")])
    steps = " ".join(json.loads(capsys.readouterr().out)["next_steps"])
    assert rc == 2 and "Do not move" in steps and "REFUSED" in steps


def test_scan_next_steps_depend_on_the_findings(tmp_path):
    assert "may leave" in " ".join(tool.scan_next_steps(tmp_path, {}))
    blocked = " ".join(tool.scan_next_steps(tmp_path, {"a.md": {"identifier": 1}}))
    assert "Do not move" in blocked and "may leave" not in blocked
