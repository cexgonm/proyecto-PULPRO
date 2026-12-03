"""Grabaciones continuas de señal (onda continua): lectura y escritura.

Sustituye a SITRADISER/continuo/cnt_fich_params.m, cnt_fich_lee.m y cnt_fich_graba.m. Formatos:

=========  ==================================================================================
.cnt       SITRADISER: 4 float64 (nº de muestras, Fs Hz, RF Hz, FI Hz) y las muestras reales
           en float64 (little-endian).
.wav       Mono (señal real de FI) o estéreo (I y Q), int16, también RF64.
SigMF      .sigmf-meta + .sigmf-data: ci16_le, cf32_le, ri16_le o rf32_le.
.wv        Rohde & Schwarz, generadores (I/Q int16).
.iq.tar    Rohde & Schwarz, analizadores FSW/FSV/ESW… (XML + I/Q int8…float64, con su escala
           en voltios y la frecuencia central). Se lee dentro del tar, sin extraerlo.
.iqw       Rohde & Schwarz (antiguo): float32 sin cabecera, I,Q,I,Q… o bloque I + bloque Q. El
           muestreo va en un ``_parametros.txt`` o se pregunta al abrirlo (``ASK_IQW``).
.iq/.bin   I/Q int16 exportado por PULPRO, con su ``_parametros.txt``.
=========  ==================================================================================

Todos se leen con el fichero mapeado en memoria, así que se pueden abrir grabaciones de
gigabytes y leer cualquier tramo. Frecuencias: una componente a ``f`` Hz en la señal digital
está en ``RF − FI + f`` (como appcontinuo); en señal compleja en banda base FI = 0.
"""
from __future__ import annotations

import json
import os
import re
import struct

import numpy as np

CW_EXTS = (".cnt", ".wav", ".sigmf-data", ".sigmf-meta", ".wv", ".iq.tar", ".iqw", ".iq", ".bin")
CW_FILTER = ("Señal continua (*.cnt *.wav *.sigmf-meta *.sigmf-data *.wv *.iq.tar *.iqw *.iq *.bin);;"
             "SITRADISER (*.cnt);;WAV (*.wav);;SigMF (*.sigmf-meta *.sigmf-data);;"
             "Rohde & Schwarz (*.iq.tar *.iqw *.wv);;Todos (*)")

# Pregunta por el muestreo de un .iqw (no lleva cabecera). La interfaz la sustituye por un diálogo:
# recibe la ruta y devuelve (muestreo Hz, RF Hz, "IQIQ" | "bloques") o None para cancelar.
ASK_IQW = None


class ContinuousSignal:
    """Grabación continua. ``read(i0, i1)`` devuelve las muestras (float o complejas) en voltios
    relativos (int16 → /32768)."""

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        self.rf = 0.0
        self.if_ = 0.0
        self.meta: dict = {}
        self._polar = False
        low = path.lower()
        if low.endswith(".cnt"):
            self._cnt()
        elif low.endswith(".wav"):
            self._wav()
        elif low.endswith(".sigmf-meta") or low.endswith(".sigmf-data"):
            self._sigmf()
        elif low.endswith(".wv"):
            self._wv()
        elif low.endswith(".iq.tar") or low.endswith(".tar"):
            self._iqtar()
        elif low.endswith(".iqw"):
            self._iqw()
        else:
            self._raw()

    # ----------------------------------------------------------------- formatos
    def _cnt(self):
        h = np.fromfile(self.path, "<f8", count=4)
        self.fmt, self.n, self.fs, self.rf, self.if_ = "CNT", int(h[0]), float(h[1]), float(h[2]), float(h[3])
        self._data = np.memmap(self.path, "<f8", mode="r", offset=32, shape=(self.n,))
        self.is_complex, self._k = False, 1.0

    def _wav(self):
        from scipy.io import wavfile
        fs, d = wavfile.read(self.path, mmap=True)
        self.fmt, self.fs, self.n = "WAV", float(fs), d.shape[0]
        self._k = 1 / 32768 if d.dtype == np.int16 else 1.0
        if d.ndim == 2 and d.shape[1] >= 2:
            self.is_complex, self._data = True, d[:, :2]
        else:
            self.is_complex, self._data = False, d if d.ndim == 1 else d[:, 0]

    def _sigmf(self):
        base = re.sub(r"\.sigmf-(meta|data)$", "", self.path, flags=re.I)
        with open(base + ".sigmf-meta", encoding="utf-8") as fh:
            meta = json.load(fh)
        g = meta["global"]
        dtp = g["core:datatype"]
        m = re.match(r"([cr])([fiu])(\d+)(_le|_be)?", dtp)
        if not m:
            raise ValueError(f"Tipo de datos SigMF no admitido: {dtp}")
        cr, kind, bits, end = m.groups()
        np_t = {"f": "f", "i": "i", "u": "u"}[kind] + str(int(bits) // 8)
        np_t = (">" if end == "_be" else "<") + np_t
        raw = np.memmap(base + ".sigmf-data", np_t, mode="r")
        self.fmt, self.fs = "SigMF", float(g["core:sample_rate"])
        cap = (meta.get("captures") or [{}])[0]
        self.rf = float(cap.get("core:frequency", 0.0))
        self.meta = meta
        self.is_complex = cr == "c"
        self._k = 1 / 2 ** (int(bits) - 1) if kind == "i" else 1.0
        self._data = raw.reshape(-1, 2) if self.is_complex else raw
        self.n = self._data.shape[0]

    def _wv(self):
        from pulpro.io.rohde import wv_info
        w = wv_info(self.path)
        self.fs, self.meta = w["clock"], w
        self.fmt, self.n, self.is_complex, self._k = "R&S WV", w["samples"], True, 1 / 32768
        self._data = np.memmap(self.path, "<i2", mode="r", offset=w["offset"], shape=(self.n, 2))

    def _iqtar(self):
        from pulpro.io.rohde import iqtar_info
        m = iqtar_info(self.path)
        self.meta, self.fs, self.rf = m, m["clock"], m["rf"]
        if self.fs <= 0:
            raise ValueError(f"{os.path.basename(self.path)}: el iq-tar no indica el muestreo (Clock)")
        per = 1 if m["format"] == "real" else 2
        cols = per * m["nch"]
        itemsize = np.dtype(m["dtype"]).itemsize
        n = m["size"] // (itemsize * cols)
        if m["samples"]:
            n = min(n, m["samples"])
        raw = np.memmap(self.path, m["dtype"], mode="r", offset=m["offset"], shape=(n, cols))
        self._data = raw[:, :per] if per == 2 else raw[:, 0]          # canal 0
        self.is_complex, self._polar = per == 2, m["format"] == "polar"
        self._k = m["scale"]
        self.fmt, self.n = "R&S iq-tar" + (f" ({m['nch']} canales, se usa el 1.º)" if m["nch"] > 1 else ""), n

    def _iqw(self):
        par = os.path.splitext(self.path)[0] + "_parametros.txt"
        order, rf = "IQIQ", 0.0
        if os.path.isfile(par):
            txt = open(par, encoding="utf-8").read()
            fs = float(re.search(r"Muestreo:\s*([\d.eE+]+)", txt).group(1))
            m = re.search(r"RF de sintonía:\s*([\d.eE+]+)", txt)
            rf = float(m.group(1)) if m else 0.0
            order = "bloques" if re.search(r"bloques|IIIQQQ", txt, re.I) else "IQIQ"
        elif ASK_IQW is not None:
            ans = ASK_IQW(self.path)
            if not ans:
                raise ValueError("Apertura cancelada: el .iqw necesita el muestreo")
            fs, rf, order = ans
        else:
            raise ValueError(f"{os.path.basename(self.path)}: un .iqw no lleva el muestreo; indíquelo en "
                             "un «_parametros.txt» (Muestreo: … Hz)")
        raw = np.memmap(self.path, "<f4", mode="r")
        n = raw.size // 2
        self.fs, self.rf, self._k, self.is_complex = float(fs), float(rf), 1.0, True
        self._data = raw[:2 * n].reshape(2, n).T if order == "bloques" else raw[:2 * n].reshape(-1, 2)
        self.fmt, self.n = f"R&S iqw ({'bloque I + bloque Q' if order == 'bloques' else 'I,Q intercalados'})", n

    def _raw(self):
        par = os.path.splitext(self.path)[0] + "_parametros.txt"
        if not os.path.isfile(par):
            raise ValueError(f"{os.path.basename(self.path)}: falta el fichero de parámetros (_parametros.txt) "
                             "con el muestreo y el orden de bytes")
        txt = open(par, encoding="utf-8").read()
        self.fs = float(re.search(r"Muestreo:\s*([\d.]+)", txt).group(1))
        m = re.search(r"RF de sintonía:\s*([\d.]+)", txt)
        self.rf = float(m.group(1)) if m else 0.0
        big = "big-endian" in txt
        raw = np.memmap(self.path, ">i2" if big else "<i2", mode="r")
        self.fmt, self.is_complex, self._k = "I/Q binario", True, 1 / 32768
        self._data = raw.reshape(-1, 2)
        self.n = self._data.shape[0]

    # ----------------------------------------------------------------- lectura
    @property
    def duration(self) -> float:
        return self.n / self.fs

    def read(self, i0: int, i1: int) -> np.ndarray:
        i0, i1 = max(0, int(i0)), min(self.n, int(i1))
        d = np.asarray(self._data[i0:i1], dtype=float)
        if self.is_complex:
            if self._polar:                                    # iq-tar polar: módulo y fase (rad)
                return d[:, 0] * self._k * np.exp(1j * d[:, 1])
            d = d * self._k
            return d[:, 0] + 1j * d[:, 1]
        d = d * self._k
        return d

    def envelope_overview(self, points: int = 4000) -> tuple[np.ndarray, np.ndarray]:
        """Máximo de |x| por tramos (vista general del fichero, para elegir la selección)."""
        step = max(1, self.n // points)
        t, v = [], []
        for i in range(0, self.n, step * 64):
            blk = np.abs(self.read(i, min(self.n, i + step * 64)))
            m = blk.size // step
            if m == 0:
                continue
            v.append(blk[:m * step].reshape(m, step).max(1))
            t.append((i + step * np.arange(m)) / self.fs)
        return (np.concatenate(t), np.concatenate(v)) if v else (np.zeros(1), np.zeros(1))

    def describe(self) -> str:
        kind = "I/Q compleja" if self.is_complex else "real (FI)"
        return (f"{self.fmt} · {self.n} muestras {kind} a {self.fs / 1e3:.3f} kHz ({self.duration:.4f} s) · "
                f"RF {self.rf / 1e6:.6f} MHz · FI {self.if_ / 1e6:.6f} MHz")


# ===================================================================== escritura
class ContinuousWriter:
    """Escritura por bloques de una señal continua (sabiendo de antemano el nº de muestras)."""

    def __init__(self, path: str, n: int, fs: float, rf: float = 0.0, if_: float = 0.0, complex_: bool = True,
                 full_scale: float = 1.0, description: str = ""):
        self.path, self.n, self.fs, self.rf, self.if_ = path, int(n), float(fs), rf, if_
        self.cplx, self.k = complex_, 32767 / full_scale
        low = path.lower()
        self.kind = "cnt" if low.endswith(".cnt") else "wav" if low.endswith(".wav") else "sigmf"
        if self.kind == "sigmf" and not low.endswith(".sigmf-data"):
            self.path = path = re.sub(r"\.sigmf-meta$", "", path, flags=re.I)
            self.path = path = path if path.endswith(".sigmf-data") else path + ".sigmf-data"
        self.fh = open(self.path, "wb")
        self.desc = description
        if self.kind == "cnt":
            self.fh.write(np.array([self.n, fs, rf, if_], "<f8").tobytes())
        elif self.kind == "wav":
            ch = 2 if complex_ else 1
            data = self.n * 2 * ch
            fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, ch, int(fs), int(fs) * 2 * ch, 2 * ch, 16)
            if data + 72 > 0xFFFFFFFF:
                ds64 = struct.pack("<4sIQQQI", b"ds64", 28, data + 72, data, self.n, 0)
                self.fh.write(struct.pack("<4sI4s", b"RF64", 0xFFFFFFFF, b"WAVE") + ds64 + fmt
                              + struct.pack("<4sI", b"data", 0xFFFFFFFF))
            else:
                self.fh.write(struct.pack("<4sI4s", b"RIFF", 36 + data, b"WAVE") + fmt + struct.pack("<4sI", b"data", data))

    def write(self, x: np.ndarray):
        if self.kind == "cnt":
            self.fh.write(np.asarray(np.real(x), "<f8").tobytes())
            return
        if self.cplx:
            y = np.empty(x.size * 2)
            y[0::2], y[1::2] = np.real(x), np.imag(x)
        else:
            y = np.real(x)
        self.fh.write(np.clip(np.round(y * self.k), -32768, 32767).astype("<i2").tobytes())

    def close(self):
        self.fh.close()
        if self.kind == "sigmf":
            meta = {"global": {"core:datatype": "ci16_le" if self.cplx else "ri16_le", "core:sample_rate": self.fs,
                               "core:version": "1.0.0", "core:author": "PULPRO", "core:description": self.desc,
                               "core:num_channels": 1},
                    "captures": [{"core:sample_start": 0, "core:frequency": self.rf - self.if_}], "annotations": []}
            with open(self.path[:-len(".sigmf-data")] + ".sigmf-meta", "w", encoding="utf-8") as fh:
                json.dump(meta, fh, ensure_ascii=False, indent=1)
