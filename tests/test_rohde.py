"""Formatos Rohde & Schwarz con ficheros sintéticos que siguen la estructura documentada
(osciloscopio .bin + .Wfm.bin con historial, iq-tar, iqw y wv)."""
import io
import os
import tarfile

import numpy as np
import pytest

from pulpro.analysis import preproc as P
from pulpro.io.continuous import ContinuousSignal
from pulpro.io.rohde import RsError, RsScope
from pulpro.io.signal import SignalFile

FS = 500e6                     # muestreo del osciloscopio
RL = 2000                      # 4 µs por adquisición
NACQ = 20
PRI_S = 1e-3


def _scope(tmp, fmt="INT8BIT", stamps="delante", channels=(1, 2, 3), nacq=NACQ, lead=0):
    """Exportación de historial de un RTO: CH1 vídeo (pulso de 1 µs), CH2 discriminador, CH3 FI."""
    hw = RL + 2 * lead
    t = np.arange(hw) / FS - lead / FS
    am = np.where((t >= 1e-6) & (t < 2e-6), 0.4, 0.0)
    fmv = np.where(am > 0, -0.02, 0.0)                         # −0,02 V → +5 MHz
    fi = np.where(am > 0, 0.3, 0.0) * np.cos(2 * np.pi * 60e6 * t)
    wave = {1: am, 2: fmv, 3: fi}
    cols = np.stack([wave[c] for c in channels], 1)
    multi = len(channels) > 1
    scale, step, q = 0.1, 10.0, 256
    code = {"INT8BIT": 0, "INT16BIT": 1, "FLOAT": 4}[fmt]
    if code == 4:
        rows = cols.astype("<f4")
    else:
        lsb = step * scale / q * (1 if code == 0 else 1 / 256)
        rows = np.round(cols / lsb).astype("<i1" if code == 0 else "<i2")
    ql = q if code == 0 else q * 256
    props = [("SignalFormat", f"eRS_SIGNAL_FORMAT_{fmt}"), ("NumberOfAcquisitions", nacq), ("RecordLength", RL),
             ("SignalHardwareRecordLength", hw), ("LeadingSettlingSamples", lead), ("XStart", 0.0),
             ("XStop", RL / FS), ("NofQuantisationLevels", ql), ("TraceType", "eRS_TRACE_TYPE_NORMAL"),
             ("MultiChannelExport", "eRS_ONOFF_ON" if multi else "eRS_ONOFF_OFF")]
    xml = ['<?xml version="1.0" encoding="UTF-8"?>', '<Database FWVersion="4.70.1.0"><Object>']
    xml += [f'<Prop Name="{k}" Value="{v}"/>' for k, v in props]
    if multi:
        st = " ".join(f'I_{c - 1}="eRS_ONOFF_ON"' for c in channels)
        src = " ".join(f'I_{c - 1}="eRS_SIGNAL_SOURCE_CH{c}"' for c in channels)
        sc = " ".join(f'I_{c - 1}="{scale}"' for c in channels)
        z = " ".join(f'I_{c - 1}="0"' for c in channels)
        xml += [f'<Prop Name="MultiChannelExportState" {st}/>', f'<Prop Name="MultiChannelSource" {src}/>',
                f'<Prop Name="MultiChannelVerticalScale" {sc} StepFactor="{step}"/>',
                f'<Prop Name="MultiChannelVerticalPosition" {z}/>', f'<Prop Name="MultiChannelVerticalOffset" {z}/>']
    else:
        xml += [f'<Prop Name="Source" Value="eRS_SIGNAL_SOURCE_CH{channels[0]}"/>',
                f'<Prop Name="VerticalScale" Value="{scale}" StepFactor="{step}"/>',
                '<Prop Name="VerticalPosition" Value="0"/>', '<Prop Name="VerticalOffset" Value="0"/>']
    xml.append("</Object></Database>")
    hdr = os.path.join(tmp, "RefCurve_radar.bin")
    open(hdr, "w", encoding="utf-8").write("\n".join(xml))
    ts = -(nacq - 1 - np.arange(nacq)) * PRI_S                 # relativas a la última, como el historial
    with open(hdr[:-4] + ".Wfm.bin", "wb") as fh:
        fh.write(np.array([code, RL], "<u4").tobytes())
        for k in range(nacq):
            if stamps == "delante":
                fh.write(np.float64(ts[k]).tobytes())
            fh.write(rows.tobytes())
        if stamps == "final":
            fh.write(ts.astype("<f8").tobytes())
    return hdr


@pytest.mark.parametrize("fmt", ["INT8BIT", "INT16BIT", "FLOAT"])
@pytest.mark.parametrize("stamps", ["delante", "final"])
def test_rs_scope_history_as_segments(tmp_path, fmt, stamps):
    hdr = _scope(str(tmp_path), fmt, stamps)
    s = SignalFile(hdr)
    assert s.fmt == "R&S" and set(s.channels) == {"AM", "FM", "I"}
    assert (s.NSeg, s.LSeg, s.Fm) == (NACQ, RL, 500.0)
    assert np.allclose(s.te(), np.arange(NACQ) * PRI_S * 1e6)
    am = s.read("AM", 3)
    assert abs(am.max() - 0.4) < 0.01 and abs((am > 0.2).sum() / 500 - 1.0) < 0.01
    assert abs(np.median(s.read("FM", 3)[am > 0.2]) - 5.0) < 0.3      # −x·250 MHz, como LeCroy
    r = P.preprocess(s, P.PrepParams(fm=0, unir=0.1))
    toa = np.array(r.toa)
    assert toa.size == NACQ
    assert np.allclose(toa, np.arange(NACQ) * PRI_S * 1e6 + 1.0, atol=0.01)
    assert np.allclose(r.pw, 1.0, atol=0.02)
    assert s.can_iq()
    z, fm, n = s.iq(toa[2], 1.0)
    assert n == 3 and z.size > 400


def test_rs_scope_open_from_wfm_bin_and_without_stamps(tmp_path):
    hdr = _scope(str(tmp_path), "INT8BIT", stamps="no", channels=(1,), lead=8)
    s = SignalFile(hdr[:-4] + ".Wfm.bin")                      # se puede elegir cualquiera de los dos
    assert s.path == hdr and list(s.channels) == ["AM"]
    assert np.allclose(s.te(), np.arange(NACQ) * RL / FS * 1e6)    # seguidos: se avisa
    assert "sin marcas de tiempo" in s.describe()
    assert abs(s.read("AM", 1).max() - 0.4) < 0.01


def test_rs_scope_truncated_and_inconsistent(tmp_path):
    hdr = _scope(str(tmp_path), "FLOAT", stamps="no", channels=(1,))
    data = hdr[:-4] + ".Wfm.bin"
    raw = open(data, "rb").read()
    open(data, "wb").write(raw[:8 + 5 * RL * 4 + 100])          # cortado a 5 adquisiciones y pico
    sc = RsScope(hdr)
    assert sc.nacq == 5 and "incompleto" in sc.aviso
    del sc                                                      # Windows: soltar el mapeo antes de reescribir
    open(data, "wb").write(raw + b"\0" * 1000)
    with pytest.raises(RsError):
        RsScope(hdr)


def _tar(path, xml, name, blob):
    with tarfile.open(path, "w") as tf:
        for n, b in (("datos.xml", xml.encode()), (name, blob)):
            ti = tarfile.TarInfo(n)
            ti.size = len(b)
            tf.addfile(ti, io.BytesIO(b))


def _iq(n=50000, fs=20e6):
    t = np.arange(n) / fs
    env = ((t % 1e-3) < 5e-6).astype(float)                    # pulsos de 5 µs cada 1 ms
    return 0.5 * env * np.exp(2j * np.pi * 2e6 * t) + 1e-4 * (np.random.default_rng(1).normal(size=n)
                                                                 + 1j * np.random.default_rng(2).normal(size=n))


@pytest.mark.parametrize("dtype,fmt", [("int16", "complex"), ("float32", "complex"), ("float32", "polar")])
def test_iqtar(tmp_path, dtype, fmt):
    z = _iq()
    sf = 1 / 32768 if dtype == "int16" else 1.0
    if fmt == "polar":
        a = np.stack([np.abs(z), np.angle(z)], 1)
    else:
        a = np.stack([z.real, z.imag], 1)
    blob = (np.round(a / sf).astype("<i2") if dtype == "int16" else a.astype("<f4")).tobytes()
    name = f"x.{fmt}.1ch.{dtype}"
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<RS_IQ_TAR_FileFormat fileFormatVersion="2"><Name>FSW-26</Name><Comment>prueba</Comment>
<DateTime>2026-12-02T10:00:00</DateTime><Samples>{z.size}</Samples><Clock unit="Hz">20000000</Clock>
<Format>{fmt}</Format><DataType>{dtype}</DataType><ScalingFactor unit="V">{sf!r}</ScalingFactor>
<NumberOfChannels>1</NumberOfChannels><DataFilename>{name}</DataFilename>
<UserData><RohdeSchwarz><SpectrumAnalyzer><CenterFrequency unit="Hz">9400000000</CenterFrequency>
</SpectrumAnalyzer></RohdeSchwarz></UserData></RS_IQ_TAR_FileFormat>"""
    p = str(tmp_path / "radar.iq.tar")
    _tar(p, xml, name, blob)
    c = ContinuousSignal(p)
    assert c.fmt == "R&S iq-tar" and c.n == z.size and c.fs == 20e6 and c.rf == 9.4e9
    assert np.allclose(c.read(1000, 1200), z[1000:1200], atol=1e-4)
    s = SignalFile(p)
    assert s.fmt == "Continua" and s.RF == 9400.0
    r = P.preprocess_continuous(s, P.PrepParams(fm=0, umbral=0.1))
    assert len(r.toa) == 3 and np.allclose(np.array(r.pf) - 9400.0, 2.0, atol=0.1)


@pytest.mark.parametrize("order", ["IQIQ", "bloques"])
def test_iqw(tmp_path, order):
    import pulpro.io.continuous as C
    z = _iq(20000)
    a = np.concatenate([z.real, z.imag]) if order == "bloques" else np.stack([z.real, z.imag], 1).ravel()
    p = str(tmp_path / "rec.iqw")
    a.astype("<f4").tofile(p)
    with pytest.raises(ValueError):
        ContinuousSignal(p)                                     # sin muestreo no se puede abrir
    C.ASK_IQW = lambda path: (20e6, 9.4e9, order)
    try:
        c = ContinuousSignal(p)
    finally:
        C.ASK_IQW = None
    assert c.n == z.size and c.fs == 20e6 and c.rf == 9.4e9
    assert np.allclose(c.read(500, 700), z[500:700], atol=1e-6)
    open(str(tmp_path / "rec_parametros.txt"), "w", encoding="utf-8").write(
        "Muestreo: 20000000\nRF de sintonía: 9400000000\n" + ("Orden: bloques\n" if order == "bloques" else ""))
    assert np.allclose(ContinuousSignal(p).read(500, 700), z[500:700], atol=1e-6)


def test_wv(tmp_path):
    z = _iq(10000)
    d = np.round(np.stack([z.real, z.imag], 1) * 32767).astype("<i2").tobytes()
    head = (b"{TYPE: SMU-WV, 0}{COMMENT: radar}{DATE: 2026-12-02;10:00:00}{LEVEL OFFS: 3.5, 0}"
            b"{CLOCK: 2e+07}{SAMPLES: 10000}")
    p = str(tmp_path / "pulso.wv")
    open(p, "wb").write(head + b"{WAVEFORM-%d:#" % (len(d) + 1) + d + b"}")
    c = ContinuousSignal(p)
    assert c.n == 10000 and c.fs == 20e6 and c.meta["comment"] == "radar"
    assert np.allclose(c.read(0, 300), z[:300], atol=1e-4)
    p = str(tmp_path / "cifrado.wv")
    open(p, "wb").write(head + b"{WWAVEFORM-%d:#" % (len(d) + 1) + d + b"}")
    with pytest.raises(ValueError):
        ContinuousSignal(p)
