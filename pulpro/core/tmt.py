"""Códigos TMT (Tipo de Modulación de Transmisión, NyP) de 1 byte para el NG-PDW, revisión 3.

``ipm_type`` del bloque PDW_EXTENDED lleva el TMT intrapulso (NyP C28_K / C28_L / C28_M, tabla del
documento 7 «Sistema de procesamiento y formatos NG y NyP», completada). Los códigos 0x1C y
siguientes son ampliaciones de la revisión 3 para casos que la tabla NyP no cubre y que PULPRO y
SITRADISER sí distinguen.

En los ficheros de la revisión 1/2 (``file_version`` 1) ``ipm_type`` era el código MOP de
SITRADISER (0 espurio, 1 CW, 2 fase, 3 frecuencia, 255 desconocido): ``from_file`` traduce según la
versión.
"""
from __future__ import annotations

import numpy as np

TMT_INTRA = {
    0x00: "SIN_TTC",                 # sin compresión intrapulso (CW en SITRADISER)
    0x01: "FMOP_LINEAL_ASC",         # chirp lineal continuo /
    0x02: "FMOP_LINEAL_DES",         # \
    0x03: "FMOP_LINEAL_AD",          # /\
    0x04: "FMOP_LINEAL_DA",          # \/
    0x05: "FMOP_NO_LINEAL",
    0x06: "FMOP_ESCALON_ASC",        # chirp lineal discreto (a saltos) /
    0x07: "FMOP_ESCALON_DES",
    0x08: "FMOP_ESCALON_AD",
    0x09: "FMOP_ESCALON_DA",
    0x0A: "PMOP_BARKER_2", 0x0B: "PMOP_BARKER_3", 0x0C: "PMOP_BARKER_4", 0x0D: "PMOP_BARKER_5",
    0x0E: "PMOP_BARKER_7", 0x0F: "PMOP_BARKER_11", 0x10: "PMOP_BARKER_13",
    0x11: "PMOP_PSEUDOALEATORIO",
    0x12: "PMOP_FRANK", 0x13: "PMOP_P1", 0x14: "PMOP_P2", 0x15: "PMOP_P3", 0x16: "PMOP_P4",
    0x17: "PMOP_POLIFASICA_NO",      # PMOP no caracterizada
    0x18: "TTC_DESCONOCIDA",         # modulada, pero no se sabe si FMOP o PMOP
    0x19: "AMOP_ENVOLVENTE", 0x1A: "AMOP_PGAMOP", 0x1B: "AMOP_HUFFMAN",
    # ampliaciones de la revisión 3
    0x1C: "FMOP_COSTAS",
    0x1D: "FMOP_NO_CARACTERIZADA",   # FMOP sin subtipo (MOP «FREC» de SITRADISER)
    0xFE: "ESPUREO",                 # pulso espurio (MOP 0 / TTC 0 de SITRADISER)
    0xFF: "NO_MEDIDO",               # sin análisis intrapulso
}
FMOP = frozenset(range(0x01, 0x0A)) | {0x1C, 0x1D}
PMOP = frozenset(range(0x0A, 0x18))
AMOP = frozenset((0x19, 0x1A, 0x1B))

# TTC de SITRADISER/PULPRO (analysis.intra.TTC_TEXT) → TMT
_TTC2TMT = {0: 0xFE, 10: 0x00, 20: 0x11, 21: 0x0A, 22: 0x0B, 23: 0x0C, 24: 0x0D, 25: 0x0E, 26: 0x0F, 27: 0x10,
            30: 0x01, 31: 0x02, 32: 0x03, 33: 0x04, 34: 0x05, 35: 0x05, 36: 0x05, 37: 0x05, 40: 0x05}
# TMT → TTC (lo más parecido que distingue el clasificador de SITRADISER)
_TMT2TTC = {0x00: 10, 0x01: 30, 0x02: 31, 0x03: 32, 0x04: 33, 0x05: 40, 0x06: 30, 0x07: 31, 0x08: 32,
            0x09: 33, 0x0A: 21, 0x0B: 22, 0x0C: 23, 0x0D: 24, 0x0E: 25, 0x0F: 26, 0x10: 27, 0x11: 20,
            0x12: 20, 0x13: 20, 0x14: 20, 0x15: 20, 0x16: 20, 0x17: 20, 0x1C: 40, 0x1D: 40, 0xFE: 0}
_MOP2TMT = {0: 0xFE, 1: 0x00, 2: 0x17, 3: 0x1D}

# PRI: pri_type_code del PDW_PRI_PATTERN → TMT interpulso NyP (C29), para informes
PRI_TO_TMT_INTER = {0: (0x00, "BDPRI"), 1: (0x03, "OJITTER"), 2: (0x04, "TSTAGGER"), 3: (0x08, "WDWELL"),
                    4: (0x02, "NRJITTER"), 15: (0x0D, "ZINDETERMINADO")}


def name(code: int) -> str:
    return TMT_INTRA.get(int(code), f"RESERVADO_{int(code):02X}")


def mop_of(code: int) -> int:
    """MOP de SITRADISER (0 ESP, 1 CW, 2 FASE, 3 FREC, −1 desconocido) de un TMT intrapulso."""
    c = int(code)
    if c == 0x00:
        return 1
    if c in FMOP:
        return 3
    if c in PMOP:
        return 2
    if c == 0xFE:
        return 0
    return -1


def from_pulpro(ttc: np.ndarray | None, mop: np.ndarray | None, n: int) -> np.ndarray:
    """TMT de cada pulso: del TTC si se midió; si no, del MOP; si no, NO_MEDIDO (0xFF)."""
    out = np.full(n, 0xFF, np.uint8)
    if mop is not None:
        m = np.asarray(mop, float)
        for k, v in _MOP2TMT.items():
            out[np.isfinite(m) & (m == k)] = v
    if ttc is not None:
        t = np.asarray(ttc, float)
        ok = np.isfinite(t)
        if mop is not None:                    # el TTC solo cuenta si concuerda con el MOP (MOP = ⌊TTC/10⌋)
            m = np.asarray(mop, float)
            ok &= ~np.isfinite(m) | (m < 0) | (np.floor(t / 10) == m) | ((t == 40) & (m == 3))
        for k, v in _TTC2TMT.items():
            out[ok & (t == k)] = v
    return out


def from_file(ipm: np.ndarray, file_version: int) -> tuple[np.ndarray, np.ndarray | None]:
    """(mop, ttc) de los ``ipm_type`` leídos. En ficheros v1 ``ipm_type`` era el MOP."""
    ipm = np.asarray(ipm, float)
    if file_version < 3:
        mop = np.where(ipm == 255, np.nan, ipm)
        return mop, None
    codes = np.nan_to_num(ipm, nan=255).astype(int)
    lut_mop = np.array([mop_of(c) for c in range(256)], float)
    lut_ttc = np.array([_TMT2TTC.get(c, -1) for c in range(256)], float)
    mop = lut_mop[codes]
    mop[codes == 0xFF] = np.nan
    ttc = lut_ttc[codes]
    ttc[codes == 0xFF] = np.nan
    return mop, ttc
