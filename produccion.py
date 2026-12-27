"""Ejecución de producción: el modelo ya aprobado, sobre el panel del mes.

Data sources / inputs: ``artifacts/champion/`` (el modelo aprobado) y el panel.
Created: 2026-12-27
Last modified: 2026-12-27
Changelog: 2026-12-27 — primera versión.

El proyecto tiene dos ejecuciones:

* ``python main.py``        -- la suite completa: procesamiento, búsqueda de
  hiperparámetros, entrenamiento y todas las validaciones. Deja un candidato y su
  tablero de validación.
* ``python produccion.py``  -- (este archivo) solo puntúa. No busca hiperparámetros,
  no ajusta el preprocesamiento ni los modelos y no corre la suite. Entrega la cola,
  los Excel, el dashboard y ``champion_monitor.md``.

Entre las dos hay una decisión humana::

    python produccion.py --promover --aprobado-por "Nombre" --motivo "Por qué"

Si el tablero tiene controles en rojo o sin medir, hace falta ``--excepcion "motivo"``.
Volver a un modelo anterior es promover su carpeta: ``--candidato
artifacts/champion/history/<corrida>``.
"""
from __future__ import annotations

import argparse
import os
from typing import Optional

from src.utils import champion, paths


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Puntúa el mes con el modelo aprobado, sin entrenar.")
    p.add_argument("--data", default=None, help="Panel a puntuar (por defecto, el mismo de main.py).")
    p.add_argument("--desarrollo", action="store_true", help="Usa el campeón de datos sintéticos (ensayo).")
    p.add_argument("--sin-vista", action="store_true", help="Sin vista en vivo ni consola (tarea programada).")
    p.add_argument("--estado", action="store_true", help="Muestra qué modelo está aprobado y termina.")
    p.add_argument("--promover", action="store_true", help="Aprueba el candidato de la última suite completa.")
    p.add_argument("--aprobado-por", default="", help="Quién aprueba.")
    p.add_argument("--motivo", default="", help="Por qué se aprueba.")
    p.add_argument("--excepcion", default=None, help="Por qué se aceptan controles en rojo o sin medir.")
    p.add_argument("--candidato", default=None, help="Carpeta a promover (sirve para volver a un modelo anterior).")
    return p


def _promote(args) -> None:
    model_dir = os.path.dirname(paths.dev_variant(paths.IFOREST_MODEL) if args.desarrollo else paths.IFOREST_MODEL)
    candidate = args.candidato or model_dir
    scorecard_dir = args.candidato or paths.REPORTS_DIR
    m = champion.promote(candidate, os.path.join(scorecard_dir, champion.SCORECARD_FILE),
                         approved_by=args.aprobado_por, reason=args.motivo, exception=args.excepcion)
    print(f"Modelo {m['run_id']} aprobado por {m['approved_by']}. Entrenado hasta {m['trained_through']}.")


def _status(directory: str) -> None:
    m = champion.load(directory).manifest
    print(f"Modelo aprobado: {m['run_id']}\nEntrenado hasta: {m['trained_through']}\nPanel hasta: {m['panel_through']}\n"
          f"Aprobado por: {m['approved_by']} ({m['approved_at']})\nMotivo: {m['reason']}\n"
          f"Controles aceptados por excepción: {', '.join(m['red_controls_accepted']) or 'ninguno'}")


def production_config(directory: str, data: Optional[str] = None, quiet: bool = False):
    """The approved configuration with every training and search step switched off."""
    from main import PipelineConfig

    config = champion.apply_to_config(PipelineConfig(), champion.load(directory))
    if data:
        config.data_path = data
    if quiet:
        config.live_view = config.console_ui = False
    return config


def main(argv: Optional[list] = None) -> int:
    args = _parser().parse_args(argv)
    directory = champion.champion_dir(args.desarrollo)
    try:
        if args.promover:
            _promote(args)
            return 0
        if args.estado:
            _status(directory)
            return 0
        config = production_config(directory, args.data, args.sin_vista)
    except (champion.ChampionError, ValueError) as exc:
        print(f"No se ejecutó: {exc}")
        return 2
    from main import run_pipeline

    run_pipeline(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
