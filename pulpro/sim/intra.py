"""Modulaciones intrapulso: port de SITRADISER/simintra/genintra.m.

La señal se da en I + jQ centrada en 0 Hz (``f0`` desplaza la portadora). Tipos:

==  ===================  =====================================  ===========================
 0  CW                   sin modular                            —
 1  Chirp (LFM)          ``bw``                                 / \\ /\\ \\/
 2  Chirp a saltos       ``bw``, ``n`` escalones                / \\ /\\ \\/
 3  FM no lineal         ``bw`` (cuadrática)                    / \\ /\\ \\/
 4  Costas               ``bw``, ``n`` primo (3…37)             —
 5  Barker               ``n`` = 2, 3, 4, 5, 7, 11, 13          normal / invertido
 6  Fase aleatoria       ``n`` chips 0/π                        —
 7  Frank                ``n`` (n² chips)                       / \\
 8  P1                   ``n``                                  / \\
 9  P2                   ``n``                                  / \\
10  P3                   ``n``                                  / \\
11  P4                   ``n``                                  / \\
12  Huffman              ``n`` = 2…13 (amplitud y fase)         normal / invertido
==  ===================  =====================================  ===========================

Diferencias con genintra.m: el ruido no se añade aquí sino en el segmento completo (con la
potencia de ruido del receptor), y Costas y fase aleatoria usan el generador aleatorio que se
les pasa, para que la simulación sea reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TIPOS = {0: "CW (sin modular)", 1: "Chirp lineal", 2: "Chirp a saltos", 3: "FM no lineal", 4: "Costas",
         5: "Barker", 6: "Fase aleatoria", 7: "Frank", 8: "P1", 9: "P2", 10: "P3", 11: "P4", 12: "Huffman"}
SIMETRIAS = {"/": "ascendente", "\\": "descendente", "/\\": "ascendente-descendente",
             "\\/": "descendente-ascendente", ">": "normal", "<": "invertido"}
NEED_BW = (1, 2, 3, 4)
NEED_N = (2, 4, 5, 6, 7, 8, 9, 10, 11, 12)
BARKER = {2: [1, 0], 3: [1, 1, 0], 4: [1, 1, 1, 0], 5: [1, 1, 1, 0, 1], 7: [1, 1, 1, 0, 0, 1, 0],
          11: [1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0], 13: [1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1]}
COSTAS_N = (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
# Código MOP de SITRADISER que corresponde a cada tipo: 1 CW, 2 fase, 3 frecuencia
MOP = {0: 1, 1: 3, 2: 3, 3: 3, 4: 3, 5: 2, 6: 2, 7: 2, 8: 2, 9: 2, 10: 2, 11: 2, 12: 2}


@dataclass
class IntraCfg:
    tipo: int = 0
    bw_mhz: float = 0.0
    n: int = 13
    simetria: str = "/"

    def validate(self) -> list[str]:
        e = []
        if self.tipo in NEED_BW and self.bw_mhz <= 0:
            e.append("El ancho de banda de la modulación debe ser mayor que cero")
        if self.tipo in (5, 12) and self.n not in BARKER:
            e.append("Nº de niveles fuera de rango (2, 3, 4, 5, 7, 11, 13)")
        if self.tipo == 4 and self.n not in COSTAS_N:
            e.append("Costas: nº de niveles fuera de rango (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)")
        if self.tipo in (2, 6, 7, 8, 9, 10, 11) and self.n < 2:
            e.append("El nº de niveles debe ser al menos 2")
        return e


def _rota(x: np.ndarray, n: int) -> np.ndarray:
    return np.roll(x, int(round(n)))


def costas_sequences(n: int) -> np.ndarray:
    """Secuencias de Costas de Welch de orden n (gen_freccostas de genintra.m): filas de n−1 valores 1…n−1."""
    if n not in COSTAS_N:
        return np.empty((0, n - 1), int)
    rows = []
    for p in [q for q in range(2, 100) if all(q % d for d in range(2, int(q ** 0.5) + 1))]:
        r = np.mod(np.cumprod(np.full(n - 1, p, dtype=object)), n).astype(int)
        if np.all(r > 0) and np.all(np.diff(np.sort(r)) == 1):
            if not any(np.array_equal(r, x) for x in rows):
                rows.append(r)
    return np.array(rows)


def phases(cfg: IntraCfg, L: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(amplitud, fase) por muestra de un pulso de L muestras, como genintra.m. La fase en radianes
    acumula la modulación de frecuencia con la Fm implícita en ``L``; el llamador escala bw/Fm."""
    t, N, sim = cfg.tipo, int(cfg.n), cfg.simetria
    k = np.arange(L, dtype=float)
    a = np.ones(L)
    if t == 0:
        return a, np.zeros(L)
    if t == 1:
        if sim in ("/", "a"):
            df = k / L - 0.5
        elif sim in ("\\", "d"):
            df = -(k / L - 0.5)
        elif sim in ("/\\", "ad"):
            df = -(np.abs(k * 2 / L - 1) - 0.5)
        else:
            df = np.abs(k * 2 / L - 1) - 0.5
        return a, df                                         # frecuencia normalizada (× bw)
    if t == 2:
        if sim in ("/\\", "ad", "\\/", "da"):
            d = k - np.mod(k, L / (2 * N))
            d = d / d[-1] if d[-1] else d
            df = 2 * np.abs(d - 0.5) - 0.5
            df = -df if sim in ("/\\", "ad") else df
        else:
            d = k - np.mod(k, L / N)
            d = d / d[-1] if d[-1] else d
            df = d - 0.5 if sim in ("/", "a") else -(d - 0.5)
        return a, df
    if t == 3:
        if sim in ("/", "a"):
            df = k ** 2 / L ** 2 - 0.5
        elif sim in ("\\", "d"):
            df = -k ** 2 / L ** 2 + 0.5
        elif sim in ("/\\", "ad"):
            df = -(4 / L ** 2) * (k - L / 2) ** 2 + 0.5
        else:
            df = (4 / L ** 2) * (k - L / 2) ** 2 - 0.5
        return a, df
    if t == 4:
        seqs = costas_sequences(N)
        nf = seqs[rng.integers(0, len(seqs))]
        df = k.copy()
        for i, v in enumerate(nf, start=1):
            lo = max(1, round(L / (N - 1) * (i - 1) + 1))
            hi = min(round(L / (N - 1) * i), L)
            df[lo - 1:hi] = v - 1
        return a, df / (N - 2) - 0.5
    raise ValueError("tipo de fase")


def waveform(cfg: IntraCfg, pw_us: float, fm_mhz: float, rng: np.random.Generator) -> np.ndarray:
    """Envolvente compleja de un pulso (amplitud 1, sin portadora), L = ceil(pw·Fm) muestras."""
    L = max(1, int(np.ceil(pw_us * fm_mhz)))
    t, N, sim = cfg.tipo, int(cfg.n), cfg.simetria
    if t in (0, 1, 2, 3, 4):
        a, df = phases(cfg, L, rng)
        p = 2 * np.pi * np.cumsum(df) * cfg.bw_mhz / fm_mhz if t else df
        return a * np.exp(1j * p)
    idx = lambda m: np.minimum(np.ceil(np.arange(1, L + 1) / (L / m)).astype(int), m) - 1
    if t == 5:
        ps = np.pi * np.array(BARKER[N], float)
        if sim in ("<", "i"):
            ps = ps[::-1]
        chip = int(np.ceil(L / N))
        p = ps[np.minimum(np.ceil(np.arange(1, L + 1) / chip).astype(int), N) - 1]
        return np.exp(1j * p)
    if t == 6:
        ps = np.pi * np.round(rng.random(N))
        return np.exp(1j * ps[idx(N)])
    if t in (7, 8, 9, 10, 11):
        n = np.arange(1, N + 1)
        if t == 7:
            ps = ((2 * np.pi / N) * np.outer(n - 1, n - 1)).ravel()          # (j-1)·N + i, fila j
            ps = _rota(ps, np.floor(N * N / 2))
        elif t == 8:
            j, i = np.meshgrid(n, n, indexing="ij")
            ps = (-(np.pi / N) * (N - (2 * j - 1)) * ((j - 1) * N + (i - 1))).ravel()
        elif t == 9:
            j, i = np.meshgrid(n, n, indexing="ij")
            ps = (((np.pi / 2) * (N - 1) / N - (np.pi / N) * (i - 1)) * (N + 1 - 2 * j)).ravel()
        elif t == 10:
            m = np.arange(N * N)
            ps = _rota(np.pi * m ** 2 / N ** 2, np.floor(N * N / 2))
        else:
            m = np.arange(N * N)
            ps = np.pi * m ** 2 / N ** 2 - np.pi * m
        p = ps[idx(N * N)]
        if sim in ("\\", "d"):
            p = -p[::-1]
        return np.exp(1j * p)
    if t == 12:
        ps = np.array(BARKER[N], float)
        if sim in ("<", "i"):
            ps = ps[::-1]
        c = ps[idx(N)]
        return (c / 2 + 0.5) * np.exp(1j * np.pi * c)
    raise ValueError(f"Tipo de modulación desconocido: {t}")


def gen_ruido(snr_db: float, s: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Ruido complejo con la SNR pedida sobre la potencia media de ``s`` (gen_ruido.m, BW = 1)."""
    pot_s = float(np.mean(np.abs(s) ** 2)) if s.size else 0.0
    pot_n = pot_s / 10 ** (snr_db / 10)
    return np.sqrt(pot_n / 2) * (rng.normal(size=s.size) + 1j * rng.normal(size=s.size))


def genintra(cfg: IntraCfg, pw_us: float, fm_mhz: float = 50.0, fs_mhz: float = 0.0, snr_db: float = 0.0,
             bord_us: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
    """Pulso completo como genintra.m: modulación + portadora ``fs`` (desintonía, MHz) + bordes de
    ``bord_us`` a cada lado + ruido con la SNR sobre la potencia media de todo el vector (bordes
    incluidos, como gen_ruido.m). Es lo que usaban el simulador intrapulso y el lector .sii."""
    rng = rng or np.random.default_rng()
    if pw_us <= 0:
        raise ValueError("El ancho de pulso debe ser mayor que cero")
    e = cfg.validate()
    if e:
        raise ValueError("; ".join(e))
    w = waveform(cfg, pw_us, fm_mhz, rng)
    L = w.size
    w = w * np.exp(2j * np.pi * fs_mhz / fm_mhz * np.arange(L))
    if bord_us > 0:
        ni = max(1, int(np.floor(bord_us * fm_mhz)))
        s = np.zeros(int(np.ceil((pw_us + 2 * bord_us) * fm_mhz)), complex)
        s[ni - 1:ni - 1 + L] = w[:max(0, min(L, s.size - ni + 1))]
    else:
        s = w
    return s + gen_ruido(snr_db, s, rng)
