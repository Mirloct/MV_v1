"""FUS-016: the docs must describe the forest's actual numeric view, not the pre-PR #12 one."""
import re
from pathlib import Path

import main

ROOT = Path(__file__).resolve().parents[1]
DOCS = ("docs/decisiones_de_modelado.md", "docs/models_isolation_forest.md", "README.md")


def test_docs_name_the_forests_shipped_view_and_never_call_yeo_johnson_its_default():
    view = main.PipelineConfig().iforest_numeric_view
    for rel in DOCS:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert f"iforest_numeric_view: {view}" in text, f"{rel} does not name the forest's view {view!r}"
        assert not re.search(r"`yeo-johnson` \(default\)", text), f"{rel} still calls yeo-johnson the default"
        assert "**es el default**" not in text, rel
