"""Ficheros de Rohde & Schwarz (mejora de PULPRO: SITRADISER no los leía).

=====================  ========================================================================
Equipo                 Formato
=====================  ========================================================================
Osciloscopios          ``X.bin`` (cabecera XML) + ``X.Wfm.bin`` (muestras). Familias RTO, RTE,
RTO/RTE/RTP/MXO        RTP y MXO. Con *historial* (modo segmentado / Ultra Segmentation) cada
                       adquisición es un segmento, como los disparos de una captura LeCroy.
Analizadores           ``.iq.tar``: archivo tar con un XML (RS_IQ_TAR_FileFormat: Clock, Samples,
FSW/FSV/FPL/ESW…       Format, DataType, ScalingFactor, NumberOfChannels, DataFilename) y el
                       binario I/Q intercalado (little-endian). Se lee sin descomprimir.
                       ``.iqw``: float32 sin cabecera, I,Q,I,Q… o bloque I + bloque Q.
Generadores SMW/SMBV…  ``.wv``: etiquetas ``{CLOCK: …}{SAMPLES: …}{WAVEFORM-n: #…}`` con I/Q int16.
=====================  ========================================================================

Fuentes: especificación «R&S iq-tar File Format Specification» (1176.7832.02), nota de aplicación
1EF85 (formatos .wv/.iqw/.iq.tar) y lectores de código abierto del formato del osciloscopio.

Osciloscopio — cabecera XML: cada propiedad es un elemento con ``Name`` y ``Value`` (o ``I_0…I_3``
por canal cuando se exportan varios canales). El ``.Wfm.bin`` empieza con 8 bytes (dos uint32
little-endian: código de formato y longitud de registro) y sigue con las muestras, canal a canal
intercalado por muestra y adquisición tras adquisición. Formatos: 0 int8, 1 int16, 4 float32,
6 XY (float64 tiempo + float32 por canal). Voltios = cuenta · paso + (offset − posición·escala),
con paso = StepFactor · VerticalScale / NofQuantisationLevels.

Las marcas de tiempo del historial no están documentadas: se buscan como un float64 por
adquisición, delante de cada una o en un bloque al final; si no están, los segmentos se suponen
seguidos (``te`` = n · duración del registro) y la cabecera lo indica en ``_aviso``.
"""
from __future__ import annotations

import os
import re
import tarfile
import xml.etree.ElementTree as ET

import numpy as np

# Asignación de las entradas del osciloscopio a los canales de SITRADISER (igual que en la
# captura LeCroy: AM = salida de vídeo del detector, FM = discriminador, I = FI real).
RS_SCOPE_CHANNELS = {1: "AM", 2: "FM", 3: "I", 4: "Q"}

_FMT = {0: ("<i1", True), 1: ("<i2", True), 4: ("<f4", False), 6: (None, False)}
_FMT_NAME = {"INT8BIT": 0, "INT16BIT": 1, "FLOAT": 4, "XYDOUBLEFLOAT": 6}


class RsError(ValueError):
    pass


# ============================================================================ osciloscopio
def is_rs_scope(path: str) -> bool:
    """¿Es la cabecera XML (o el .Wfm.bin) de un osciloscopio R&S?"""
    hdr = scope_pair(path)[0]
    if not os.path.isfile(hdr):
        return False
    with open(hdr, "rb") as fh:
        head = fh.read(4096)
    return b"<" in head[:64] and (b"SignalFormat" in head or b"eRS_" in head)


def scope_pair(path: str) -> tuple[str, str]:
    """(cabecera .bin, datos .Wfm.bin) a partir de cualquiera de los dos."""
    if path.lower().endswith(".wfm.bin"):
        return path[:-8] + path[-4:], path
    return path, path[:-4] + ".Wfm" + path[-4:]


def _props(path: str) -> tuple[dict, dict]:
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as e:
        raise RsError(f"{os.path.basename(path)}: cabecera XML de R&S ilegible ({e})") from e
    tags: dict[str, dict] = {}
    for el in root.iter():
        n = el.attrib.get("Name")
        if n and n not in tags:
            tags[n] = el.attrib
    return tags, dict(root.attrib)


def _val(tags, name, default=None):
    a = tags.get(name)
    return default if a is None else a.get("Value", default)


def _f(tags, name, default=0.0) -> float:
    try:
        return float(_val(tags, name, default))
    except (TypeError, ValueError):
        return default


def _i(tags, name, default=0) -> int:
    return int(round(_f(tags, name, default)))


def _strip(v: str | None, prefix: str) -> str:
    return (v or "").replace(prefix, "")


class RsScope:
    """Exportación binaria de un osciloscopio R&S: ``segment(fuente, n)`` en voltios y ``te`` en µs."""

    def __init__(self, path: str):
        self.hdr, self.data = scope_pair(os.path.abspath(path))
        if not os.path.isfile(self.data):
            raise RsError(f"Falta el fichero de muestras {os.path.basename(self.data)} junto a la cabecera")
        t, root = _props(self.hdr)
        self.tags, self.fw = t, root.get("FWVersion", "")
        sf = _strip(_val(t, "SignalFormat"), "eRS_SIGNAL_FORMAT_")
        if sf not in _FMT_NAME:
            raise RsError(f"Formato de muestras de R&S no admitido: {sf or '¿?'}")
        self.code = _FMT_NAME[sf]
        self.nacq = max(1, _i(t, "NumberOfAcquisitions", 1))
        self.rl = _i(t, "RecordLength")
        self.hwrl = _i(t, "SignalHardwareRecordLength", self.rl) or self.rl
        self.lead = _i(t, "LeadingSettlingSamples", 0)
        if self.rl <= 0 or self.lead + self.rl > self.hwrl:
            raise RsError("Cabecera de R&S incoherente (RecordLength / SignalHardwareRecordLength)")
        self.x0, x1 = _f(t, "XStart"), _f(t, "XStop")
        self.dt = (x1 - self.x0) / self.rl                       # s por muestra
        multi = _strip(_val(t, "MultiChannelExport"), "eRS_ONOFF_") == "ON"
        self.sources: list[tuple[int, int | None]] = []          # (nº de entrada 1…4, índice I_n)
        if multi:
            st, src = t.get("MultiChannelExportState", {}), t.get("MultiChannelSource", {})
            for k in range(8):
                if st.get(f"I_{k}") == "eRS_ONOFF_ON":
                    self.sources.append((self._input_no(src.get(f"I_{k}"), k + 1), k))
        else:
            self.sources.append((self._input_no(_val(t, "Source"), 1), None))
        if not self.sources:
            raise RsError("La exportación de R&S no tiene ningún canal activo")
        self.nch = len(self.sources)
        self._map()

    @staticmethod
    def _input_no(src: str | None, default: int) -> int:
        m = re.search(r"(?:CH|C)(\d)", _strip(src, "eRS_SIGNAL_SOURCE_"))
        return int(m.group(1)) if m else default

    def _scale(self, xml_index: int | None) -> tuple[float, float]:
        t = self.tags
        if xml_index is None:
            sc, pos, off = _f(t, "VerticalScale", 1.0), _f(t, "VerticalPosition"), _f(t, "VerticalOffset")
            step = float(t.get("VerticalScale", {}).get("StepFactor", 1) or 1)
        else:
            def g(name, d):
                try:
                    return float(t.get(name, {}).get(f"I_{xml_index}", d))
                except (TypeError, ValueError):
                    return d
            sc, pos, off = g("MultiChannelVerticalScale", 1.0), g("MultiChannelVerticalPosition", 0.0), \
                g("MultiChannelVerticalOffset", 0.0)
            step = float(t.get("MultiChannelVerticalScale", {}).get("StepFactor", 1) or 1)
        q = _i(t, "NofQuantisationLevels", 0) or (256 if self.code == 0 else 65536)
        return step * sc / q, off - pos * sc

    def _map(self):
        """Disposición del .Wfm.bin: cabecera de 8 bytes, adquisiciones y (si las hay) marcas de tiempo."""
        size = os.path.getsize(self.data)
        with open(self.data, "rb") as fh:
            code, _rl = np.frombuffer(fh.read(8), "<u4")
        if int(code) in _FMT and int(code) != self.code:
            raise RsError(f"El .Wfm.bin (formato {int(code)}) no corresponde a su cabecera ({self.code})")
        if self.code == 6:
            self.row = np.dtype([("t", "<f8"), ("v", "<f4", (self.nch,))])
            per = self.hwrl * self.row.itemsize
        else:
            self.row = np.dtype((_FMT[self.code][0], (self.nch,)))
            per = self.hwrl * self.row.itemsize
        body = size - 8
        self.ts: np.ndarray | None = None
        self.aviso = ""
        if body == self.nacq * per:
            self._acq = np.memmap(self.data, np.dtype((self.row, (self.hwrl,))), "r", 8, (self.nacq,))
        elif body == self.nacq * (per + 8):                        # f8 delante de cada adquisición
            dt = np.dtype([("ts", "<f8"), ("d", self.row, (self.hwrl,))])
            rec = np.memmap(self.data, dt, "r", 8, (self.nacq,))
            self._acq, self.ts = rec["d"], np.array(rec["ts"], float)
            if not self._plausible(self.ts):                          # o bloque al final
                self._acq = np.memmap(self.data, np.dtype((self.row, (self.hwrl,))), "r", 8, (self.nacq,))
                self.ts = np.fromfile(self.data, "<f8", self.nacq, offset=8 + self.nacq * per)
        elif body > self.nacq * per:
            raise RsError(f"{os.path.basename(self.data)}: tamaño ({size} B) no cuadra con la cabecera "
                          f"({self.nacq} adquisiciones × {self.hwrl} muestras × {self.nch} canales)")
        else:                                                         # exportación cortada
            n = body // per
            if n < 1:
                raise RsError(f"{os.path.basename(self.data)}: tiene menos muestras de las que indica la cabecera")
            self.nacq = int(n)
            self._acq = np.memmap(self.data, np.dtype((self.row, (self.hwrl,))), "r", 8, (self.nacq,))
            self.aviso = "fichero incompleto: solo se leen las adquisiciones enteras"
        if self.ts is not None and not self._plausible(self.ts):
            self.ts = None
        if self.ts is None and self.nacq > 1:
            self.aviso = (self.aviso + "; " if self.aviso else "") + \
                "sin marcas de tiempo: los segmentos se suponen seguidos"

    @staticmethod
    def _plausible(ts: np.ndarray) -> bool:
        return ts.size > 0 and bool(np.all(np.isfinite(ts))) and float(np.ptp(ts)) < 1e6 and \
            (ts.size == 1 or bool(np.all(np.diff(ts) > 0)) or bool(np.all(np.diff(ts) < 0)))

    # ------------------------------------------------------------------ lectura
    @property
    def fm_mhz(self) -> float:
        return float(f"{1e-6 / self.dt:.9g}") if self.dt > 0 else 0.0     # 500.00000000000006 → 500

    def channel_of(self, src_no: int) -> int:
        return [s for s, _ in self.sources].index(src_no)

    def segment(self, src_no: int, n: int) -> np.ndarray:
        """Adquisición ``n`` (1…nacq) de la entrada ``src_no`` en voltios."""
        k = self.channel_of(src_no)
        a = self._acq[n - 1][self.lead:self.lead + self.rl]
        if self.code == 6:
            return np.asarray(a["v"][:, k], float)
        v = np.asarray(a[:, k], float)
        if _FMT[self.code][1]:
            f, o = self._scale(self.sources[k][1])
            v = v * f + o
        return v

    def te_us(self) -> np.ndarray:
        """Instante de disparo de cada adquisición (µs, la primera en XStart)."""
        if self.ts is not None:
            ts = np.sort(self.ts - self.ts.min())
            return (ts + self.x0) * 1e6
        return (self.x0 + np.arange(self.nacq) * self.rl * self.dt) * 1e6

    def header(self) -> dict:
        t = self.tags
        h = {k: (a.get("Value") if "Value" in a else ", ".join(f"{x}={y}" for x, y in a.items() if x != "Name"))
             for k, a in t.items()}
        h = {"_tipo": "[R&S osciloscopio]", "Firmware": self.fw, **h}
        if self.aviso:
            h["_aviso"] = self.aviso
        return h

    def describe(self) -> str:
        srcs = ", ".join(f"CH{s}" for s, _ in self.sources)
        return (f"R&S osciloscopio · {self.nacq} adquisiciones de {self.rl} muestras a {self.fm_mhz:g} MHz · "
                f"{srcs}" + (f" · {self.aviso}" if self.aviso else ""))


# ============================================================================ iq-tar
def iqtar_info(path: str) -> dict:
    """Metadatos y posición del binario dentro de un .iq.tar (sin extraer nada)."""
    with tarfile.open(path, "r:") as tf:
        mem = tf.getmembers()
        xmls = [m for m in mem if m.isfile() and m.name.lower().endswith(".xml")]
        if not xmls:
            raise RsError(f"{os.path.basename(path)}: el .iq.tar no tiene fichero XML de parámetros")
        root = ET.fromstring(tf.extractfile(xmls[0]).read())
        def txt(tag, d=None):
            el = root.find(tag)
            return el.text.strip() if el is not None and el.text else d
        fname = txt("DataFilename")
        data = next((m for m in mem if m.isfile() and os.path.basename(m.name) == fname), None)
        if data is None:
            data = next((m for m in mem if m.isfile() and m not in xmls and not m.name.lower().endswith(".xslt")), None)
        if data is None:
            raise RsError(f"{os.path.basename(path)}: falta el binario I/Q {fname or ''}")
        if data.sparse is not None:
            raise RsError("iq-tar con fichero disperso: no se puede leer directamente")
        fc = None
        for el in root.iter():
            if el.tag.endswith("CenterFrequency") and el.text:
                try:
                    fc = float(el.text)
                except ValueError:
                    pass
                break
        dtp = (txt("DataType", "float32") or "float32").lower()
        if dtp not in ("int8", "int16", "int32", "float32", "float64"):
            raise RsError(f"Tipo de datos iq-tar no admitido: {dtp}")
        return dict(offset=data.offset_data, size=data.size, clock=float(txt("Clock", "0")),
                    samples=int(float(txt("Samples", "0"))), format=(txt("Format", "complex") or "complex").lower(),
                    dtype="<" + {"int8": "i1", "int16": "i2", "int32": "i4", "float32": "f4", "float64": "f8"}[dtp],
                    scale=float(txt("ScalingFactor", "1") or 1), nch=int(float(txt("NumberOfChannels", "1") or 1)),
                    rf=fc or 0.0, name=txt("Name", ""), comment=txt("Comment", ""), date=txt("DateTime", ""))


# ============================================================================ .wv
def wv_info(path: str) -> dict:
    """Etiquetas de un .wv de generador R&S y posición de las muestras."""
    with open(path, "rb") as fh:
        head = fh.read(1 << 20)
    if b"{WWAVEFORM" in head or b"{EMULATED" in head:
        raise RsError(f"{os.path.basename(path)}: forma de onda .wv cifrada (no se puede leer)")
    txt = head.decode("latin-1")
    m = re.search(r"\{WAVEFORM-(\d+)\s*:\s*#", txt)
    if not m:
        raise RsError(f"{os.path.basename(path)}: no tiene bloque {{WAVEFORM-…}}")
    start, nbytes = m.end(), int(m.group(1)) - 1
    mc = re.search(r"\{CLOCK\s*:\s*([\d.eE+-]+)", txt)
    if not mc:
        raise RsError(f"{os.path.basename(path)}: falta la etiqueta {{CLOCK}}")
    ms = re.search(r"\{SAMPLES\s*:\s*(\d+)", txt)
    n = min(int(ms.group(1)) if ms else nbytes // 4, nbytes // 4, (os.path.getsize(path) - start) // 4)
    lo = re.search(r"\{LEVEL OFFS\s*:\s*([\d.eE+-]+)\s*,\s*([\d.eE+-]+)", txt)
    mt = re.search(r"\{TYPE\s*:\s*([^,}]+)", txt)
    mcm = re.search(r"\{COMMENT\s*:\s*([^}]*)", txt)
    return dict(offset=start, samples=n, clock=float(mc.group(1)), type=mt.group(1).strip() if mt else "",
                level_offs=(float(lo.group(1)), float(lo.group(2))) if lo else None,
                comment=mcm.group(1).strip() if mcm else "")
