"""Despachador de formatos de ficheros de pulsos: .mcm (SITRADISER), .gpf 1.0/2.0, NG-PDW y la familia
INDRA (SCAN/SCATER, Aldebarán, ALR-400). El formato se reconoce por el contenido, no por la extensión."""
from __future__ import annotations

import os

import numpy as np

from pulpro.core.pdw import PDWSet
from pulpro.io.gpf import gpf_version, read_gpf
from pulpro.io.mcm import read_mcm, write_mcm
from pulpro.io.ngpdw import NG_EXTS, is_ngpdw, read_ngpdw, write_ngpdw
from pulpro.io.aldebaran import MAGIC as ALDE_MAGIC, read_aldebaran
from pulpro.io.nscan import MAGIC as NSCAN_MAGIC, indra_class, read_nscan

# Filtros para los diálogos de abrir y grabar
OPEN_FILTER = ("Ficheros de pulsos (*.mcm *.mat *.sii *.gpf *.ngpdw *.ngf *.ng *.nscan *.pscan *.ald *.scater "
               "*.inter_scater *.inter_gesta elint-*);;"
               "SITRADISER (*.mcm *.mat);;Simulador inter/intrapulso de SITRADISER (*.sii);;GPF 1.0 / 2.0 (*.gpf);;NG-PDW (*.ngpdw *.ngf *.ng);;"
               "INDRA: SCAN, SCATER, Aldebarán (*.nscan *.pscan *.ald *.scater *.inter_scater *.inter_gesta elint-*);;"
               "Sin extensión, p. ej. alertadores ALR-400 (*);;Todos (*)")
SAVE_FILTERS = {
    "SITRADISER (*.mcm)": ".mcm",
    "NG-PDW perfil B (*.ngpdw)": ".ngpdw",
    "NG-PDW perfil A, solo PDW_CORE (*.ngpdw)": ".ngpdw-A",
    "NG-PDW perfil C (*.ngpdw)": ".ngpdw-C",
}
PULSE_EXTS = (".mcm", ".mat", ".gpf") + NG_EXTS


def detect(path: str) -> str:
    """Formato por la marca del fichero (no por la extensión)."""
    with open(path, "rb") as fh:
        head = fh.read(16)
    if head.startswith(NSCAN_MAGIC):
        return "indra_intra" if indra_class(path) == 2 else "nscan"
    if head.startswith(ALDE_MAGIC[:16]):
        return "aldebaran"
    if head[:4] == b"NGFL":
        return "ngpdw"
    if gpf_version(path):
        return "gpf"
    if head[:6] == b"MATLAB":
        return "sii" if path.lower().endswith(".sii") else "mcm"
    ext = os.path.splitext(path)[1].lower()
    if ext in (".gpf", ".mcm", ".mat") or ext in NG_EXTS:
        return {".gpf": "gpf"}.get(ext, "ngpdw" if ext in NG_EXTS else "mcm")
    return "desconocido"


def read_pulses(path: str) -> PDWSet:
    kind = detect(path)
    if kind == "ngpdw":
        return read_ngpdw(path)
    if kind == "sii":
        from pulpro.io.sii import read_sii
        return read_sii(path)
    if kind == "gpf":
        return read_gpf(path)
    if kind == "nscan":
        return read_nscan(path)
    if kind == "aldebaran":
        return read_aldebaran(path)
    if kind == "indra_intra":
        read_nscan(path)                                   # lanza el error explicativo
    if kind == "desconocido":
        raise ValueError(f"No se reconoce el formato de {os.path.basename(path)}: no es .mcm, GPF, NG-PDW, "
                         "INDRA (SCAN/SCATER/ALR-400) ni Aldebarán")
    return read_mcm(path)


def write_pulses(path: str, pdw: PDWSet, idx: np.ndarray | None = None, fmt: str | None = None,
                 pri: dict | None = None, signal=None, signal_mode: str = "interno") -> str:
    """Graba en el formato indicado (``.mcm``, ``.ngpdw``, ``.ngpdw-A``, ``.ngpdw-C``) o por la extensión."""
    fmt = fmt or os.path.splitext(path)[1].lower() or ".mcm"
    if fmt.startswith(".ngpdw") or fmt in NG_EXTS:
        profile = fmt.split("-")[1] if "-" in fmt else "B"
        if os.path.splitext(path)[1].lower() not in NG_EXTS:
            path = os.path.splitext(path)[0] + ".ngpdw"
        write_ngpdw(path, pdw, idx, profile=profile, pri=pri, signal=signal, signal_mode=signal_mode)
        return path
    if not path.lower().endswith(".mcm"):
        path = os.path.splitext(path)[0] + ".mcm"
    extra = None
    if pri is not None:                               # en .mcm como variables extra (SITRADISER las ignora)
        extra = dict(pri) if pri else ({"pri_tipo": np.full(len(pdw), -1.0)} if pdw.has("pri_tipo") else None)
    write_mcm(path, pdw, idx, extra=extra)
    return path
