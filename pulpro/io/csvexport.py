"""Exportación de pulsos a CSV.

Columnas como la tabla de descriptores de SITRADISER (Nº pulso, PA, PW, PF, TOA, DTOA, AOA y
TTC) seguidas de los descriptores adicionales que traiga la captura (MOP, PBW, SNR, canal,
código de modulación del receptor, PRI precalculado). Los valores desconocidos quedan vacíos.

Dos variantes:

* ``"es"`` (Excel en español): separador ``;`` y coma decimal.
* ``"std"`` (Python, MATLAB, LibreOffice en inglés…): separador ``,`` y punto decimal.

El TOA se escribe con microsegundos completos (hasta 1e-6 µs) para no perder resolución
en capturas largas. Al lado se puede escribir un ``.txt`` con la cabecera del fichero original.
"""
from __future__ import annotations

import csv
import json
import os

import numpy as np

from pulpro.core.pdw import LABELS, MOP_CODES, PDWSet

BASE = ("npulso", "pa", "pw", "pf", "toa", "dtoa", "aoa", "ttc")
EXTRA = ("mop", "pbw", "snr", "chan", "imod", "pri_min", "pri_max", "pri_tipo", "pri_n")
DIGITS = {"toa": 6, "dtoa": 6, "npulso": 0, "ttc": 0, "mop": 0, "chan": 0, "imod": 0, "pri_tipo": 0, "pri_n": 0}


def columns(pdw: PDWSet) -> list[str]:
    return [c for c in BASE if pdw.has(c) or c == "aoa"] + [c for c in EXTRA if pdw.has(c)]


def _fmt(v: float, digits: int, dec: str) -> str:
    if v is None or not np.isfinite(v):
        return ""
    s = f"{v:.{digits}f}" if digits else str(int(round(v)))
    if digits:
        s = s.rstrip("0").rstrip(".") or "0"
    return s.replace(".", dec) if dec != "." else s


def write_csv(path: str, pdw: PDWSet, idx: np.ndarray | None = None, variant: str = "es",
              header_txt: bool = True) -> str:
    """Graba los pulsos ``idx`` (todos si None) y devuelve la ruta escrita."""
    if not path.lower().endswith(".csv"):
        path += ".csv"
    sep, dec = (";", ",") if variant == "es" else (",", ".")
    idx = np.arange(len(pdw)) if idx is None else np.asarray(idx, dtype=int)
    cols = columns(pdw)
    data = {c: (pdw.get(c)[idx] if pdw.has(c) else np.full(idx.size, np.nan)) for c in cols}
    if "dtoa" in data:                                  # DTOA de los pulsos exportados, no de la captura
        from pulpro.core.pdw import dtoa_of
        data["dtoa"] = dtoa_of(data["toa"])
    if "npulso" in data:
        data["npulso"] = idx + 1.0
    names = [LABELS.get(c, c) for c in cols]
    if "mop" in cols:
        names.append("MOP (texto)")
    # utf-8-sig: Excel reconoce así las tildes y los símbolos µ y º
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=sep)
        w.writerow(names)
        for i in range(idx.size):
            row = [_fmt(data[c][i], DIGITS.get(c, 4), dec) for c in cols]
            if "mop" in cols:
                m = data["mop"][i]
                row.append(MOP_CODES.get(int(m), "") if np.isfinite(m) else "")
            w.writerow(row)
    if header_txt:
        info = {k: v for k, v in pdw.info.items() if not str(k).startswith("_")}
        if info:
            with open(os.path.splitext(path)[0] + "_cabecera.txt", "w", encoding="utf-8") as fh:
                fh.write(f"Fichero original: {pdw.source or info.get('name', '')}\n")
                fh.write(f"Pulsos exportados: {idx.size} de {len(pdw)}\n\n")
                for k, v in info.items():
                    if isinstance(v, (dict, list)):
                        v = json.dumps(v, ensure_ascii=False)
                    fh.write(f"{k}: {v}\n")
    return path
