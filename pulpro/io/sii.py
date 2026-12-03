"""Ficheros .sii del simulador inter/intrapulso de SITRADISER (siminterintra: sii_pars, sii_lee,
sii_lee_te, sii_IQ, sii_check).

Un .sii es un fichero MAT de MATLAB (v5) sin muestras de señal:

=============  ===================================================================================
Variable       Contenido
=============  ===================================================================================
toa            TOA de cada pulso (µs; el primero en 1)
pa, pw, pf     amplitud (V), anchura (µs) y frecuencia (MHz) de cada pulso
aoa            vacío en todos los ficheros conocidos
ind_bd_ttc     nº de emisor de cada pulso (1…): índice en BD_TTC. En los .sii de 2004 se llama ``ttc``
BD_TTC         una entrada por emisor añadido: Tipo (modulación de genintra), bw (MHz), NumNiv, ValSim
               (simetría), Fm (MHz), FrecSint (MHz) y SNR (dB)
RF, BW         sintonía (MHz) y muestreo (MHz) de la simulación
=============  ===================================================================================

Cada pulso se regenera al leerlo con genintra: modulación del emisor, desintonía pf − FrecSint, la SNR
del emisor, 1 µs de borde a cada lado (el segmento empieza en te = toa − 1) y escala pa.

Correcciones respecto al original:

* Los .sii de 2004 (variable ``ttc`` en vez de ``ind_bd_ttc``) se grabaron con un genintra anterior,
  sin Costas: los tipos 4 y siguientes van un número por debajo (4 = Barker, 5 = fase aleatoria…).
  Lo confirman los nombres de los ficheros («emisor-6 … bak 13» lleva Tipo 4, 13 niveles y simetría
  «<», que solo tiene sentido en Barker). SITRADISER 6.1 ni siquiera los abría (sii_check exige
  ``ind_bd_ttc``); aquí se abren y se corrige la numeración.

Mejora de PULPRO: el ruido y los códigos aleatorios se generan con una semilla fija por fichero y
pulso, así que leer dos veces el mismo pulso da la misma señal (en el original cambiaba en cada lectura).
"""
from __future__ import annotations

import os
import zlib

import numpy as np
import scipy.io as sio

from pulpro.sim import intra as SI

BORDE_US = 1.0                         # sii_lee: genintra(..., SNR, 1) → BordLat = 1 µs


class SiiError(ValueError):
    pass


def _num(v, default=None):
    a = np.asarray(v).ravel()
    return float(a[0]) if a.size else default


def _str(v, default="") -> str:
    if isinstance(v, str):
        return v
    a = np.asarray(v).ravel()
    return str(a[0]) if a.size and isinstance(a[0], str) else default


def is_sii(path: str) -> bool:
    if not path.lower().endswith(".sii"):
        return False
    with open(path, "rb") as fh:
        return fh.read(6) == b"MATLAB"


class SiiFile:
    """Contenido de un .sii y regeneración de la señal de cada pulso (I + jQ)."""

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        try:
            m = sio.loadmat(self.path, squeeze_me=True, struct_as_record=False)
        except Exception as e:                                       # noqa: BLE001
            raise SiiError(f"{os.path.basename(path)}: no es un fichero .sii legible ({e})") from e
        need = ("toa", "pa", "pw", "pf", "BD_TTC")
        miss = [k for k in need if k not in m]
        if miss or ("ind_bd_ttc" not in m and "ttc" not in m):
            raise SiiError(f"{os.path.basename(path)}: no es un fichero del simulador inter/intrapulso "
                           f"(faltan {', '.join(miss) or 'ind_bd_ttc'})")
        self.legacy = "ind_bd_ttc" not in m
        self.toa = np.asarray(m["toa"], float).ravel()
        n = self.toa.size
        self.pa = np.broadcast_to(np.asarray(m["pa"], float).ravel(), (n,)).copy()
        self.pw = np.broadcast_to(np.asarray(m["pw"], float).ravel(), (n,)).copy()
        self.pf = np.broadcast_to(np.asarray(m["pf"], float).ravel(), (n,)).copy()
        idx = np.asarray(m["ind_bd_ttc"] if not self.legacy else m["ttc"]).ravel().astype(int)
        self.emisor = (np.broadcast_to(idx, (n,)) - 1).copy() if idx.size else np.zeros(n, int)
        self.rf = _num(m.get("RF"), 0.0)
        self.bw = _num(m.get("BW"), 0.0)
        self.bd = [self._entry(b) for b in np.atleast_1d(m["BD_TTC"]).ravel()]
        if not self.bd or self.emisor.min() < 0 or self.emisor.max() >= len(self.bd):
            raise SiiError(f"{os.path.basename(path)}: el índice de emisor no corresponde con BD_TTC")
        order = np.argsort(self.toa, kind="stable")
        self.reordenado = bool(np.any(order != np.arange(n)))
        if self.reordenado:
            for k in ("toa", "pa", "pw", "pf", "emisor"):
                setattr(self, k, getattr(self, k)[order])
        fms = {b["Fm"] for b in self.bd}
        if len(fms) > 1:
            raise SiiError(f"{os.path.basename(path)}: los emisores tienen muestreos distintos {sorted(fms)}")
        self.fm = self.bd[0]["Fm"]
        self._seed = zlib.crc32(os.path.basename(self.path).encode("utf-8"))
        self._cache: tuple[int, np.ndarray] | None = None

    def _entry(self, b) -> dict:
        tipo = int(_num(b.Tipo, 0))
        if self.legacy and tipo >= 4:
            tipo += 1                                                 # genintra anterior, sin Costas
        sim = _str(getattr(b, "ValSim", ""), "")
        n = _num(getattr(b, "NumNiv", None), None)
        bw = _num(getattr(b, "bw", None), 0.0) or 0.0
        if tipo in (5, 12) and sim not in (">", "<", "n", "i"):
            sim = ">"
        elif tipo not in (5, 12) and sim not in ("/", "\\", "/\\", "\\/", "a", "d", "ad", "da"):
            sim = "/"
        cfg = SI.IntraCfg(tipo, bw, int(n) if n is not None else (1 if tipo not in SI.NEED_N else 13), sim)
        return dict(cfg=cfg, Tipo=tipo, Fm=float(_num(b.Fm, 0.0)), FrecSint=float(_num(b.FrecSint, 0.0)),
                    SNR=float(_num(b.SNR, 0.0)))

    # ------------------------------------------------------------------ descripción
    def describe_emitter(self, k: int) -> str:
        b = self.bd[k]
        c = b["cfg"]
        txt = SI.TIPOS[c.tipo]
        if c.tipo in SI.NEED_BW:
            txt += f" {c.bw_mhz:g} MHz"
        if c.tipo in SI.NEED_N:
            txt += f" N={c.n}"
        if c.tipo not in (0, 4, 6):
            txt += f" {c.simetria}"
        return f"{txt} · SNR {b['SNR']:g} dB"

    def emitter_names(self) -> list[str]:
        return [f"Emisor {k + 1}: {self.describe_emitter(k)}" for k in range(len(self.bd))]

    # ------------------------------------------------------------------ señal
    def te(self) -> np.ndarray:
        """Instante de disparo de cada segmento (µs): toa − 1 (sii_lee_te.m)."""
        return self.toa - BORDE_US

    def seg_len(self, n: int) -> int:
        return int(np.ceil((self.pw[n - 1] + 2 * BORDE_US) * self.fm))

    def segment(self, n: int) -> np.ndarray:
        """Pulso ``n`` (1…) regenerado como sii_lee.m: genintra(...)·pa, I + jQ."""
        if self._cache is not None and self._cache[0] == n:
            return self._cache[1]
        k = n - 1
        b = self.bd[self.emisor[k]]
        rng = np.random.default_rng([self._seed, n])
        s = SI.genintra(b["cfg"], float(self.pw[k]), b["Fm"], float(self.pf[k] - b["FrecSint"]), b["SNR"],
                        BORDE_US, rng) * self.pa[k]
        self._cache = (n, s)
        return s


def read_sii(path: str):
    """Los PDW del .sii (la verdad de la simulación) con la señal asociada al propio fichero."""
    from pulpro.core.pdw import PDWSet
    f = SiiFile(path)
    data = {"toa": f.toa, "pa": f.pa, "pw": f.pw, "pf": f.pf,
            "mop": np.array([SI.MOP[f.bd[e]["Tipo"]] for e in f.emisor], float)}
    info = {"fichero_senal": f.path, "simulador": "siminterintra", "RF": f.rf, "Fm": f.fm,
            "emisores": f.emitter_names()}
    if f.reordenado:
        info["_reordenado_sii"] = True
    if f.legacy:
        info["sii_2004"] = "numeración de modulaciones anterior a Costas (corregida)"
    return PDWSet(data=data, info=info, source=f.path)


def truth_sii(path: str):
    """(escenario, emisor por pulso, None) para «Capas desde la verdad de simulación»."""
    f = SiiFile(path)
    return {"emisores": f.emitter_names()}, f.emisor.astype(np.int16), None
