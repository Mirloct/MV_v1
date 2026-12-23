"""Bring the language model and its engine from this repository's Releases, in one command.

Inputs: config/descargas.json (addresses and SHA-256 of each file).
Created: 2026-12-22
Run: ``py -m agentic.instalar``. It only downloads; it sends no data. main.py never calls it.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
CATALOGUE = HERE / "config" / "descargas.json"
MODELS = HERE / "modelos"


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fetch(origin: str, item: dict, folder: Path) -> Path:
    """Download the parts of a file, join them and keep the result only if its SHA-256 matches."""
    target = folder / item["archivo"]
    if target.is_file() and sha256(target) == item["sha256"]:
        print(f"{target.name}: ya estaba completo")
        return target
    partial = target.with_name(target.name + ".descargando")
    try:
        with partial.open("wb") as out:
            for part in item.get("partes", [item["archivo"]]):
                print(f"Descargando {part}", flush=True)
                with urllib.request.urlopen(f"{origin}/{part}", timeout=60) as response:  # noqa: S310
                    shutil.copyfileobj(response, out, 1 << 20)
        if sha256(partial) != item["sha256"]:
            raise SystemExit(f"{target.name}: la descarga no coincide con el archivo evaluado y se borró. Vuelve a intentarlo.")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def install_engine(catalogue: dict) -> None:
    """Windows installs the prebuilt files of the release; other systems use requirements.txt."""
    command = [sys.executable, "-m", "pip", "install"]
    if sys.platform != "win32":
        subprocess.run([*command, "-r", str(HERE / "requirements.txt")], check=True)
        return
    with tempfile.TemporaryDirectory() as folder:
        wheels = [str(fetch(catalogue["origen"], item, Path(folder))) for item in catalogue["motor_windows"]]
        subprocess.run([*command, "--no-index", "--no-deps", *wheels], check=True)


def main() -> None:
    catalogue = json.loads(CATALOGUE.read_text(encoding="utf-8"))
    for item in catalogue["modelos"]:
        fetch(catalogue["origen"], item, MODELS)
    install_engine(catalogue)
    print("Listo. main.py ya usa el modelo de lenguaje.")


if __name__ == "__main__":
    main()
