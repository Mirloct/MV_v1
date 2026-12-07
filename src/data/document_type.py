"""Identity-document type of the account holder: codebook, normalisation and checks.

Data sources / inputs: the panel column named in ``data.document_type_column``
of ``configs/pipeline.yaml`` (empty = the panel has no such column declared).
Created: 2026-12-07

Codebook (Pablo, 2026-12-05)
----------------------------
=====  =============================================  ======================
Code   Document                                       Group
=====  =============================================  ======================
1      DNI                                            ``identidad``
2      Carnet de identidad                            ``identidad``
3      Carnet de extranjería                          ``identidad``
4      Pasaporte                                      ``identidad``
5      Libreta tributaria                             ``tributario``
6      RUC                                            ``tributario``
7      Identificador ficticio                         ``ficticio``
L      Identificador ficticio                         ``ficticio``
a      CI del tutor o representante                   ``tutor_representante``
b      DNI del tutor o representante                  ``tutor_representante``
=====  =============================================  ======================

Why this needs code, not just a dictionary entry
------------------------------------------------
* **It is a nominal code, not a number.** In a month where only ``1``-``6``
  appear, a reader or a parquet schema can hand the column over as an integer.
  The preprocessing would then scale it as a quantity: RUC (6) would sit "six
  times" from DNI (1), and the Isolation Forest would isolate the rarest codes
  as extreme values. :func:`normalise_document_type` forces it to text before
  any feature is built, so it is one-hot/embedded as a category every month.
* **Two groups do not identify the holder.** ``7``/``L`` are fictitious
  identifiers: one ID may stand for an unidentified person or a placeholder, so
  its history need not be one person's. ``a``/``b`` identify a guardian or
  representative, not the account holder. The run counts both groups and the error taxonomy reports how many
  queue entities fall in each, so a queue that over-represents placeholders is
  visible. Nothing is excluded automatically: that is a policy decision.
* **Unknown codes stop being silent.** A value outside the codebook is
  reported (warning + health check) instead of becoming one more category.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["CODEBOOK", "GROUP_LABELS", "DocumentTypeSummary", "normalise_document_type",
           "document_group", "summarise_document_types"]

#: code -> (Spanish label, group). Codes are matched after stripping blanks and
#: integer-like floats ("1.0" -> "1"). Letters are matched **exactly** as the
#: codebook gives them ("L", "a", "b"): "l" or "A" is reported as an unknown
#: code rather than guessed.
CODEBOOK: dict[str, tuple[str, str]] = {
    "1": ("DNI", "identidad"),
    "2": ("Carnet de identidad", "identidad"),
    "3": ("Carnet de extranjería", "identidad"),
    "4": ("Pasaporte", "identidad"),
    "5": ("Libreta tributaria", "tributario"),
    "6": ("RUC", "tributario"),
    "7": ("Identificador ficticio", "ficticio"),
    "L": ("Identificador ficticio", "ficticio"),
    "a": ("CI del tutor o representante", "tutor_representante"),
    "b": ("DNI del tutor o representante", "tutor_representante"),
}

GROUP_LABELS = {
    "identidad": "Documento de identidad del titular",
    "tributario": "Identificador tributario",
    "ficticio": "Identificador ficticio",
    "tutor_representante": "Documento del tutor o representante",
    "desconocido": "Código fuera del diccionario",
    "vacío": "Sin dato",
}



def _canonical(value) -> object:
    if value is None or value is pd.NA or (isinstance(value, float) and value != value):
        return pd.NA
    text = str(value).strip()
    if not text:
        return pd.NA
    try:
        number = float(text)
    except ValueError:
        number = None
    if number is not None and number.is_integer():
        text = str(int(number))
    return text


def normalise_document_type(series: pd.Series) -> pd.Series:
    """The column as text codes, canonical case, never numeric; a missing value is ``NaN``.

    ``object`` dtype with ``NaN`` (not ``pd.NA``) is what every categorical
    encoder of the pipeline already handles, on pandas 2 and 3 alike.
    """
    values = [_canonical(v) for v in series]
    return pd.Series([np.nan if v is pd.NA else v for v in values], index=series.index, dtype=object)


def document_group(series: pd.Series) -> pd.Series:
    """Group of each code: one of :data:`GROUP_LABELS`'s keys."""
    codes = normalise_document_type(series)
    return pd.Series([("vacío" if pd.isna(c) else CODEBOOK.get(c, ("", "desconocido"))[1]) for c in codes],
                     index=series.index, dtype="string")


@dataclass(frozen=True)
class DocumentTypeSummary:
    column: str
    rows_by_group: dict
    unknown_codes: dict
    entities_by_group: dict

    def as_dict(self) -> dict:
        return {"column": self.column, "rows_by_group": self.rows_by_group,
                "unknown_codes": self.unknown_codes, "entities_by_group": self.entities_by_group}


def summarise_document_types(df: pd.DataFrame, column: str, entity_col: str | None = None) -> DocumentTypeSummary:
    """Row and entity counts per group, and every code outside the codebook with its count."""
    codes = normalise_document_type(df[column])
    groups = document_group(df[column])
    unknown = codes[groups == "desconocido"].value_counts()
    entities = {}
    if entity_col and entity_col in df.columns:
        entities = {str(g): int(n) for g, n in
                    pd.DataFrame({"e": df[entity_col], "g": groups}).groupby("g")["e"].nunique().items()}
    return DocumentTypeSummary(column=column,
                               rows_by_group={str(g): int(n) for g, n in groups.value_counts().items()},
                               unknown_codes={str(c): int(n) for c, n in unknown.items()},
                               entities_by_group=entities)
