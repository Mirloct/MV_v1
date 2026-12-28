"""Una corrida completa por grupo, según el bloque ``groups:`` de ``configs/pipeline.yaml``.

Data sources / inputs: el mismo panel que ``main.py`` y ``configs/pipeline.yaml``.
Created: 2026-12-28
Last modified: 2026-12-28
Changelog: 2026-12-28 — primera versión.

* ``python main.py``              -- todo junto, como siempre. No lee ``groups:``.
* ``python main_por_grupos.py``   -- (este archivo) una corrida por grupo, una después de la otra.

Acepta las mismas banderas que ``main.py`` y las pasa a cada corrida. Antes de entrenar
revisa la división de los dos grupos juntos; si algo no cuadra, no corre ninguno.
``--solo-revisar`` hace esa revisión y termina.

Cada grupo corre en su propio proceso porque la carpeta de salida se fija al importar
``src`` (igual que ``second_pass.py``). Si un grupo falla, el otro corre igual y el
resumen y el código de salida lo dicen.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

_MAIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "main.py")
_REFUSED = ("--second-pass-spec", "--model-group")


def _effective_config(argv: list):
    """The configuration each group will run with: flags over file over defaults, as in main.py."""
    from main import _explicit_dests, build_arg_parser, config_from_args
    from src.utils.config_file import apply_config_file, find_config_file

    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.second_pass_spec or args.model_group:
        raise ValueError(f"main_por_grupos.py no acepta {' ni '.join(_REFUSED)}.")
    args._explicit_dests = _explicit_dests(parser, argv)
    config = config_from_args(args)
    apply_config_file(config, find_config_file(config.config_file), frozenset(config.cli_explicit))
    return config


def review_split(config) -> dict:
    """Load the panel once and check the split of every group before any training."""
    from src.data import load_or_generate_panel
    from src.data.model_groups import check_groups

    df, schema = load_or_generate_panel(
        data_path=config.data_path, time_column=config.time_column, entity_column=config.entity_column,
        n_individuals=config.n_individuals, n_periods=config.n_periods, seed=config.seed, business_columns=True)
    return check_groups(config, df, schema)[1]


def _print_split(config, counts: dict) -> None:
    if counts["rehearsal"]:
        print(f"ENSAYO: el panel sintético no tiene {config.group_column!r}; se repartió a las personas entre los grupos.")
    for name, values in config.model_groups:
        size = counts["groups"][name]
        print(f"  {name} ({config.group_column} en {list(values)}): {size['people']:,} personas, {size['rows']:,} filas")
    print(f"  Cambiaron de grupo: {counts['changed_group']:,} personas (van completas al de su último mes)")
    print(f"  Sin grupo, fuera de las corridas: {counts['unassigned_people']:,} personas")


def run_group(name: str, argv: list) -> dict:
    """Run main.py for one group in its own process and output folder."""
    from src.utils import paths

    folder = os.path.join(paths.GROUPS_DIR, name)
    print(f"\n=== Grupo {name}: salidas en {folder} ===", flush=True)
    code = subprocess.run([sys.executable, _MAIN, *argv, "--model-group", name],
                          env={**os.environ, "MV_ARTIFACTS_DIR": folder}).returncode
    if code == 130:
        raise KeyboardInterrupt
    return {"code": code, "folder": folder}


def _summary_lines(config, counts: dict, results: dict) -> list:
    lines = ["# Corridas por grupo", "", f"Columna: `{config.group_column}`. Personas en el panel: {counts['people_total']:,}. "
             f"Cambiaron de grupo: {counts['changed_group']:,}. Sin grupo: {counts['unassigned_people']:,}.", ""]
    if counts["rehearsal"]:
        lines += ["**Ensayo con datos sintéticos:** la columna no existe en ese panel y los grupos se repartieron.", ""]
    lines += ["| Grupo | Valores | Personas | Filas | Estado | Carpeta |", "|---|---|---:|---:|---|---|"]
    for name, values in config.model_groups:
        size, result = counts["groups"][name], results[name]
        state = "terminó" if result["code"] == 0 else f"FALLÓ (código {result['code']}); ver logs/execution.log"
        lines.append(f"| {name} | {', '.join(values)} | {size['people']:,} | {size['rows']:,} | {state} | `{result['folder']}` |")
    return lines + ["", "Cada grupo tiene su propio modelo, umbral y cola: sus percentiles y puntajes no se comparan entre grupos.", ""]


def write_summary(config, counts: dict, results: dict) -> str:
    from src.utils import paths

    folder = Path(paths.GROUPS_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "resumen_grupos.json").write_text(
        json.dumps({"column": config.group_column, "split": counts, "runs": results}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    path = folder / "resumen_grupos.md"
    path.write_text("\n".join(_summary_lines(config, counts, results)), encoding="utf-8")
    return str(path)


def main(argv: Optional[list] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    only_review = "--solo-revisar" in argv
    argv = [a for a in argv if a != "--solo-revisar"]
    if os.environ.get("MV_ARTIFACTS_DIR"):
        print("No se ejecutó: MV_ARTIFACTS_DIR ya está definida; bórrala y vuelve a correr.")
        return 2
    try:
        config = _effective_config(argv)
        counts = review_split(config)
    except ValueError as exc:   # ConfigFileError, ModelGroupError and key inference are ValueErrors
        print(f"No se ejecutó ningún grupo: {exc}")
        return 2
    _print_split(config, counts)
    return 0 if only_review else _run_all(config, counts, argv)


def _run_all(config, counts: dict, argv: list) -> int:
    try:
        results = {name: run_group(name, argv) for name, _ in config.model_groups}
    except KeyboardInterrupt:
        print("\nCancelado: los grupos que faltaban no se corrieron.")
        return 130
    print(f"\nResumen: {write_summary(config, counts, results)}")
    return 0 if all(r["code"] == 0 for r in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
