"""The documentation builder must finish and keep the text whatever Markdown it is given.

Data sources / inputs: Markdown lines written here; no files.
Created: 2026-12-23.
"""
from __future__ import annotations

import importlib.util
from multiprocessing import get_context
from pathlib import Path

import pytest

BUILDER = Path(__file__).resolve().parents[1] / "docs" / "build_docs.py"


def _render(lines, answer):
    spec = importlib.util.spec_from_file_location("build_docs", BUILDER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    answer.put(module.render_blocks(lines, "doc")[0])


@pytest.mark.parametrize("stray", ["| M34 | fila sin tabla |", "  - viñeta suelta con sangría"])
def test_a_line_that_starts_no_block_is_kept_and_does_not_hang(stray):
    """A blank line inside a table left a row that the builder read forever while its memory grew."""
    context = get_context("spawn")
    answer = context.Queue()
    worker = context.Process(target=_render, args=(["antes", "", stray, "", "después"], answer), daemon=True)
    worker.start()
    try:
        page = answer.get(timeout=20)
    finally:
        worker.kill()
    text = stray.strip().removeprefix("- ")
    assert text in page and page.index("antes") < page.index(text) < page.index("después")
