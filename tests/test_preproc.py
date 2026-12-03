"""Preprocesado (señal → PDW), formatos INDRA, exportación CSV y NG-PDW con señal I/Q."""
import csv
import os
import struct

import numpy as np
import pytest

from pulpro.analysis import preproc as P
from pulpro.core.pdw import PDWSet
from pulpro.io.aldebaran import read_aldebaran
from pulpro.io.csvexport import write_csv
from pulpro.io.formats import detect, read_pulses
from pulpro.io.nscan import read_indra_intra

LECROY = r"C:\Users\cesareo\Desktop\pulpro\ejemplos\capturas lecroy\almeria2017"
ALDE = r"C:\Users\cesareo\Desktop\pulpro\SITRADISER_v6.1\senales_test\pulsos_aldebaran.ald"
need_lecroy = pytest.mark.skipif(not os.path.isdir(LECROY), reason="sin las capturas LeCroy de ejemplo")


# ------------------------------------------------------------------ algoritmos
def test_filtsuav_matches_matlab_loops():
    x = np.random.default_rng(0).normal(size=57)
    n = 7
    m, M, L = n // 2, -(-n // 2), x.size
    ref = np.zeros(L)
    for i in range(1, m + 1):
        ref[i - 1] = x[:2 * i - 1].mean()
    for i in range(M, L - M + 1):
        ref[i - 1] = x[i - m - 1:i + m].mean()
    for i in range(L - m, L + 1):
        ref[i - 1] = x[i - (L - i) - 1:L].mean()
    assert np.allclose(P.filtsuav(x, n), ref)


def test_am_estpw_finds_pulses_and_joins_gaps():
    fm = 100.0
    am = np.zeros(5000)
    am[1000:1500] = 1.0                   # pulso de 5 µs
    am[3000:3200] = 0.8                   # pulso de 2 µs con un hueco de 0,05 µs en medio
    am[3100:3105] = 0.0
    mi, mf, pw, _, _ = P.am_estpw(am, fm, unir=0.0)
    assert mi.size == 3
    mi, mf, pw, _, _ = P.am_estpw(am, fm, unir=0.1)
    assert mi.size == 2
    assert pw[0] == pytest.approx(5.0, abs=0.02) and mi[0] == 1000
    mi, *_ = P.am_estpw(am, fm, unir=0.1, espureo=3.0)       # el de 2 µs es «espúreo» con 3 µs
    assert mi.size == 1


# --------------------------------------------------------------- formatos INDRA
def _indra_header(clase=1, npul=3):
    h = bytearray(4096)
    h[:31] = b"SCAN CABECERA FICHERO DE PULSOS"
    struct.pack_into(">iii", h, 32, npul, 0, 0)
    struct.pack_into(">i", h, 44, 50)                       # resolución TOA 50 ns
    struct.pack_into(">f", h, 68, 200.0)                    # Fm (solo intrapulso)
    struct.pack_into(">I", h, 84, 1)
    struct.pack_into(">6I", h, 88, 2016, 9, 8, 9, 19, 15)
    struct.pack_into(">6I", h, 112, 2016, 9, 8, 9, 20, 15)
    struct.pack_into(">III", h, 144, 7, 1, clase)
    return h


@pytest.mark.parametrize("name", ["captura.nscan", "captura.pscan", "captura.ald", "ALR400_0001"])
def test_indra_pulses_detected_by_content(tmp_path, name):
    b = _indra_header(1, 3)
    for k, toa in enumerate((10.0, 1010.0, 2010.0)):
        b += struct.pack(">dfffffII", toa, -40.0 - k, 0, 9400.0, 1.2, 250.0, 2 if k == 1 else 0, 0)
    p = tmp_path / name
    p.write_bytes(bytes(b))
    assert detect(str(p)) == "nscan"
    pdw = read_pulses(str(p))
    assert len(pdw) == 3 and np.allclose(np.diff(pdw.get("toa")), 1000.0)
    assert pdw.get("mop")[1] == 3 and pdw.info["inicio_utc"].startswith("2016-09-08")


def test_indra_intrapulse_class(tmp_path):
    fm, n = 200.0, 2000
    t = np.arange(n) / fm
    x = 128 + 100 * np.cos(2 * np.pi * (fm / 4 + 5) * t)      # FI a Fm/4 + 5 MHz
    p = tmp_path / "FR9094INTRAPULSO.scater"
    b = _indra_header(2, n)
    p.write_bytes(bytes(b) + np.clip(np.round(x), 0, 255).astype(np.uint8).tobytes())
    assert detect(str(p)) == "indra_intra"
    with pytest.raises(ValueError, match="intrapulso"):
        read_pulses(str(p))
    s, fmd, info = read_indra_intra(str(p))
    assert fmd == 100.0 and info["muestras"] == n
    f = np.angle(s[1:] * np.conj(s[:-1])) / (2 * np.pi) * fmd
    assert np.median(f) == pytest.approx(5.0, abs=0.3)


def test_unknown_format_is_reported(tmp_path):
    p = tmp_path / "datos_sin_formato"
    p.write_bytes(b"\x01\x02" * 100)
    with pytest.raises(ValueError, match="No se reconoce"):
        read_pulses(str(p))


@pytest.mark.skipif(not os.path.isfile(ALDE), reason="sin el fichero Aldebarán de ejemplo")
def test_aldebaran_legacy_example():
    assert detect(ALDE) == "aldebaran"
    a = read_aldebaran(ALDE)
    assert len(a) == 15125 and a.info["inicio"] == "2001-11-27T13:36:22"
    assert 9000 <= np.median(a.get("pf")) <= 10000                # «F=(09000,10000)» en la cabecera
    assert a.get("toa")[-1] / 1e6 == pytest.approx(149, abs=1.5)    # 13:36:22 → 13:38:51
    assert np.median(np.diff(a.get("toa"))) == pytest.approx(5063, abs=1)


# ------------------------------------------------------------------------- CSV
@pytest.mark.parametrize("variant, sep", [("es", ";"), ("std", ",")])
def test_csv_export(tmp_path, variant, sep):
    pdw = PDWSet(data={"toa": np.array([0.0, 1000.5, 2001.25]), "pa": np.array([0.1, 0.2, 0.3]),
                       "pw": np.array([1.0, 1.5, 2.0]), "pf": np.array([9400.0, 9400.5, 9401.0]),
                       "ttc": np.array([10, 30, 10.0])}, info={"name": "x.mcm"})
    path = write_csv(str(tmp_path / "x"), pdw, np.array([1, 2]), variant)
    with open(path, encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh, delimiter=sep))
    assert rows[0][:6] == ["Nº pulso", "PA (V)", "PW (µs)", "PF (MHz)", "TOA (µs)", "DTOA (µs)"]
    assert rows[0][-1] == "MOP (texto)" and rows[2][-1] == "CW" and rows[1][-1] == "FREC"
    num = lambda s: float(s.replace(",", "."))
    assert num(rows[1][0]) == 2 and num(rows[2][4]) == pytest.approx(2001.25)
    assert num(rows[2][5]) == pytest.approx(1000.75)               # DTOA de los pulsos exportados
    assert rows[1][6] == ""                                        # sin AOA
    assert os.path.isfile(str(tmp_path / "x_cabecera.txt"))


# -------------------------------------------------------- LeCroy y NG-PDW + IQ
def _match(toa, ref_toa, tol=0.03):
    j = np.searchsorted(toa, ref_toa).clip(1, toa.size - 1)
    j = np.where(np.abs(toa[j - 1] - ref_toa) < np.abs(toa[j] - ref_toa), j - 1, j)
    return j, np.abs(toa[j] - ref_toa) < tol


@need_lecroy
@pytest.mark.parametrize("base, params, nseg", [
    (r"14NOV\GHAZAOUETAD", dict(fm=50, unir=5.0), 120),
    (r"15NOV\finador2935", dict(unir=0.1), 300),
])
def test_preprocess_reproduces_sitradiser_mcm(base, params, nseg):
    from pulpro.io.signal import SignalFile
    p = os.path.join(LECROY, base)
    sig = SignalFile(p + ".lam")
    ref = read_pulses(p + ".mcm")
    r = P.preprocess(sig, P.PrepParams(seg_num=nseg, **params))
    pdw = P.to_pdwset(r, sig)
    rt = ref.get("toa")
    keep = rt < sig.te()[nseg]
    j, ok = _match(pdw.get("toa"), rt[keep])
    assert ok.all() and abs(len(pdw) - keep.sum()) <= 1
    for k in ("pw", "pa", "pf"):
        assert np.allclose(pdw.get(k)[j], ref.get(k)[keep], atol=1e-6), k
    assert pdw.info["fichero_am"].lower().endswith(".lam")


@need_lecroy
def test_ngpdw_with_iq_round_trip(tmp_path):
    from pulpro.analysis import intra as IN
    from pulpro.io.ngpdw import read_ngpdw, write_ngpdw
    from pulpro.io.signal import SignalFile, signal_for_mcm
    p = os.path.join(LECROY, r"14NOV\GHAZAOUETAD")
    sig, pdw = SignalFile(p + ".lam"), read_pulses(p + ".mcm")
    out = str(tmp_path / "ghaz.ngpdw")
    write_ngpdw(out, pdw, np.arange(40), signal=sig)
    ng = read_ngpdw(out)
    assert ng.info["senal"].startswith("I + AM")
    assert signal_for_mcm(ng) == os.path.abspath(out)
    s2 = SignalFile(out)
    assert s2.fmt == "NG-PDW" and s2.has("I") and s2.has("AM") and s2.RF == pytest.approx(3057.0)
    for k in (0, 25, 39):
        n1, n2 = sig.segment_of(pdw.get("toa")[k]), s2.segment_of(ng.get("toa")[k])
        assert np.allclose(sig.read("I", n1), s2.read("I", n2), atol=1e-3)
        assert sig.te()[n1 - 1] - pdw.get("toa")[k] == pytest.approx(s2.te()[n2 - 1] - ng.get("toa")[k], abs=1e-3)
        a = IN.ana_intra(*sig.iq(pdw.get("toa")[k], pdw.get("pw")[k], pdw.get("pf")[k])[:2])
        b = IN.ana_intra(*s2.iq(ng.get("toa")[k], ng.get("pw")[k], ng.get("pf")[k])[:2])
        assert a.ttc == b.ttc and a.f_med == pytest.approx(b.f_med, abs=0.05)
    r = P.preprocess(s2, P.PrepParams(fm=50, unir=5.0))          # el NG-PDW sirve de captura para re-preprocesar
    assert np.allclose(np.sort(r.pa)[-5:], np.sort(pdw.get("pa")[:40])[-5:], atol=1e-3)


@need_lecroy
def test_ngpdw_with_external_ngiq(tmp_path):
    from pulpro.io.formats import write_pulses
    from pulpro.io.ngpdw import read_ngpdw
    from pulpro.io.signal import SignalError, SignalFile, signal_for_mcm
    p = os.path.join(LECROY, r"14NOV\GHAZAOUETAD")
    sig, pdw = SignalFile(p + ".lam"), read_pulses(p + ".mcm")
    out = str(tmp_path / "ext.ngpdw")
    write_pulses(out, pdw, np.arange(30), ".ngpdw", signal=sig, signal_mode="externo")
    assert os.path.getsize(out) < 20_000 and (tmp_path / "ext.ngiq").is_file()
    ng = read_ngpdw(out)
    assert "fichero aparte ext.ngiq" in ng.info["senal"]
    s_idx, s_iq = SignalFile(signal_for_mcm(ng)), SignalFile(str(tmp_path / "ext.ngiq"))
    for s2 in (s_idx, s_iq):                                     # por el índice o el .ngiq suelto
        assert s2.data_path.endswith("ext.ngiq")
        k = 12
        n1, n2 = sig.segment_of(pdw.get("toa")[k]), s2.segment_of(ng.get("toa")[k])
        assert np.allclose(sig.read("I", n1), s2.read("I", n2), atol=1e-3)
        assert s2.te()[n2 - 1] - ng.get("toa")[k] == pytest.approx(sig.te()[n1 - 1] - pdw.get("toa")[k], abs=1e-3)
    r = np.array(P.preprocess(s_iq, P.PrepParams(fm=50, unir=5.0)).toa)
    assert np.max(np.min(np.abs(r[:, None] - ng.get("toa")[None, :]), axis=1)) < 1e-3
    os.rename(tmp_path / "ext.ngiq", tmp_path / "otro.bin")
    assert "NO ENCONTRADO" in read_ngpdw(out).info["senal"]
    with pytest.raises(SignalError, match="fichero aparte"):
        SignalFile(out)


# ------------------------------------------- señal sin AM y FI genérica (FPGA)
class _FakeSig:
    """Captura sintética mínima con la interfaz de SignalFile (para generar NG-PDW de prueba)."""

    def __init__(self, chans, fm=200.0, n=4000, nseg=3, rf=9400.0, if_mhz=None):
        from pulpro.io.signal import Channel
        self.fmt, self.Fm, self.LSeg, self.NSeg, self.RF = "FPGA", fm, n, nseg, rf
        self._te = np.array([0.0, 1000.0, 2000.0])[:nseg]
        h = {"if_mhz": if_mhz} if if_mhz else {}
        self.channels = {c: Channel("x", "ng" if if_mhz else "fake", fm, nseg, n, h) for c in chans}
        self.data = chans

    def has(self, c):
        return c in self.channels

    def te(self):
        return self._te

    def segment_of(self, toa):
        return int(np.clip(np.searchsorted(self._te, toa, side="right"), 1, self.NSeg))

    def read(self, c, k):
        return self.data[c][k - 1]

    am_derived = False


def _pulse_segments(fm, n, f_mhz, kind):
    t = np.arange(n) / fm
    env = ((t >= 2.0) & (t < 7.0)).astype(float)               # pulso de 5 µs a los 2 µs
    rng = np.random.default_rng(5)
    out = []
    for _ in range(3):
        if kind == "iq":
            out.append((0.5 * env * np.cos(2 * np.pi * f_mhz * t) + rng.normal(0, 0.005, n),
                        0.5 * env * np.sin(2 * np.pi * f_mhz * t) + rng.normal(0, 0.005, n)))
        else:
            out.append(0.5 * env * np.cos(2 * np.pi * f_mhz * t) + rng.normal(0, 0.005, n))
    return out


def test_ngpdw_iq_without_am_derives_envelope(tmp_path):
    from pulpro.io.ngpdw import read_ngpdw, write_ngpdw
    from pulpro.io.signal import SignalFile
    segs = _pulse_segments(200.0, 4000, 12.0, "iq")
    sig = _FakeSig({"I": [s[0] for s in segs], "Q": [s[1] for s in segs]})
    sig.fmt = "NG-PDW"                                           # muestras ya en convenio I + jQ
    pdw = PDWSet(data={"toa": np.array([2.0, 1002.0, 2002.0]), "pw": np.full(3, 5.0), "pf": np.full(3, 9412.0),
                       "pa": np.full(3, 0.5)}, info={"t0_utc_ns": 1_700_000_000_000_000_000})
    out = str(tmp_path / "fpga.ngpdw")
    write_ngpdw(out, pdw, signal=sig, signal_mode="externo")
    assert "AM" not in read_ngpdw(out).info["senal"]           # no se graba AM
    s2 = SignalFile(out)
    assert s2.am_derived and "|I+jQ|" in s2.describe()
    r = P.preprocess(s2, P.PrepParams())
    assert len(r.toa) == 3 and np.allclose(r.pw, 5.0, atol=0.02) and np.allclose(r.pa, 0.5, atol=0.03)
    from pulpro.analysis import intra as IN
    x, fmx, _ = s2.iq(1002.0, 5.0, 9412.0)
    assert IN.ana_intra(x, fmx).f_med == pytest.approx(12.0, abs=0.3)   # I + jQ: +12 MHz


def test_generic_if_real_samples(tmp_path):
    from pulpro.io.ngpdw import write_ngpdw
    from pulpro.io.signal import SignalFile
    segs = _pulse_segments(400.0, 8000, 70.0 + 8.0, "fi")       # FI de 70 MHz, tono 8 MHz por encima
    sig = _FakeSig({"i16": segs}, fm=400.0, n=8000, if_mhz=70.0)
    pdw = PDWSet(data={"toa": np.array([2.0, 1002.0, 2002.0]), "pw": np.full(3, 5.0), "pf": np.full(3, 9408.0)},
                 info={"t0_utc_ns": 1_700_000_000_000_000_000})
    out = str(tmp_path / "fi.ngpdw")
    write_ngpdw(out, pdw, signal=sig, signal_mode="interno")
    s2 = SignalFile(out)
    assert s2.has("i16") and s2.channels["i16"].header["if_mhz"] == pytest.approx(70.0)
    from pulpro.analysis import intra as IN
    x, fmx, _ = s2.iq(1002.0, 5.0, 9408.0)
    assert fmx == 400.0 and IN.ana_intra(x, fmx).f_med == pytest.approx(8.0, abs=0.3)


@pytest.mark.skipif(not os.path.isfile(r"C:\Users\cesareo\Desktop\pulpro\SITRADISER_v6.1\senales_test\senal_pulsada.mcm"),
                    reason="sin la captura Tektronix de prueba")
def test_tektronix_iq_convention_kept_in_ngpdw(tmp_path):
    from pulpro.analysis import intra as IN
    from pulpro.io.ngpdw import read_ngpdw, write_ngpdw
    from pulpro.io.signal import SignalFile, signal_for_mcm
    m = read_pulses(r"C:\Users\cesareo\Desktop\pulpro\SITRADISER_v6.1\senales_test\senal_pulsada.mcm")
    sig = SignalFile(signal_for_mcm(m))
    out = str(tmp_path / "tek.ngpdw")
    idx = np.arange(0, 20)
    write_ngpdw(out, m, idx, signal=sig, signal_mode="externo")
    ng = read_ngpdw(out)
    s2 = SignalFile(out)
    assert not s2.am_derived and s2.has("Q")
    for k in idx[::4]:
        a = IN.ana_intra(*sig.iq(m.get("toa")[k], m.get("pw")[k], m.get("pf")[k])[:2])
        b = IN.ana_intra(*s2.iq(ng.get("toa")[k], ng.get("pw")[k], ng.get("pf")[k])[:2])
        assert a.ttc == b.ttc and a.f_med == pytest.approx(b.f_med, abs=0.5)
        assert a.f_max == pytest.approx(b.f_max, abs=3) and a.f_min == pytest.approx(b.f_min, abs=3)


@pytest.mark.parametrize("v1", [False, True])
def test_iq_burst_center_freq_64_bits(tmp_path, monkeypatch, v1):
    from pulpro.io import ngpdw as N
    from pulpro.io.signal import SignalFile
    if v1:                                                       # fichero con el bloque de 22 B de la guía
        monkeypatch.setattr(N, "IQ_BURST", N.IQ_BURST_V1)
    segs = _pulse_segments(200.0, 4000, 12.0, "iq")
    sig = _FakeSig({"I": [s[0] for s in segs], "Q": [s[1] for s in segs]}, rf=9400.0)
    pdw = PDWSet(data={"toa": np.array([2.0, 1002.0, 2002.0]), "pw": np.full(3, 5.0), "pf": np.full(3, 9412.0)},
                 info={"t0_utc_ns": 1_700_000_000_000_000_000})
    out = str(tmp_path / "x.ngpdw")
    if v1:
        with pytest.raises(Exception):                           # u32 no admite 9,4 GHz
            N.write_ngpdw(out, pdw, signal=sig)
        sig.RF = 3000.0
    N.write_ngpdw(out, pdw, signal=sig)
    monkeypatch.undo()
    _, segs_read, _ = N.read_ng_segments(out)
    assert segs_read[0]["center_freq_hz"] == (3_000_000_000 if v1 else 9_400_000_000)
    assert SignalFile(out).NSeg == 3


# ------------------------------------------- grabación continua de un receptor ESM
def _esm_recording(tmp_path, fmt="sigmf"):
    from pulpro.io.iqexport import export_iq, plan
    from pulpro.io.ngpdw import read_ngpdw
    from pulpro.io.signal import SignalFile
    from pulpro.sim.engine import EmitterCfg, PriCfg, ReceiverCfg, Scenario, ScanCfg, ValCfg
    from pulpro.sim.output import run, truth_for
    ems = [EmitterCfg("Chirp", PriCfg(0, [300.0]), ValCfg(0, [5.0]), ValCfg(0, [9410.0]), ScanCfg(0), -50,
                      intra={"tipo": 1, "bw_mhz": 10.0, "n": 13, "simetria": "/"}),
           EmitterCfg("Barker", PriCfg(8, [410.0, 470.0], 0), ValCfg(0, [13.0]), ValCfg(0, [9395.0]), ScanCfg(0), -56,
                      t0_us=97.0, intra={"tipo": 5, "bw_mhz": 0.0, "n": 13, "simetria": ">"})]
    sc = Scenario("esm", 0.01, 5, "2026-12-01T09:00:00Z", ems, ReceiverCfg(-90, solapes="ninguno"),
                  senal=dict(activo=True, fs_mhz=100.0, rf_mhz=9400.0, seg_us=30.0, pre_us=5.0, ruido_dbm=-80.0))
    base = str(tmp_path / "esm")
    run(sc, base, ("ngpdw",))
    sig = SignalFile(base + ".ngiq")
    p = plan(sig)
    r = export_iq(sig, str(tmp_path / "rx"), fmt, p, gap="ruido")   # grabación continua con ruido entre pulsos
    return read_ngpdw(base + ".ngpdw"), truth_for(base + ".ngpdw"), p, SignalFile(r["fichero"])


@pytest.mark.parametrize("fmt", ["sigmf", "wav"])
def test_continuous_recording_to_pdw(tmp_path, fmt):
    from pulpro.analysis import intra as IN
    ng, (_meta, em, _), p, cs = _esm_recording(tmp_path, fmt)
    assert cs.fmt == "Continua" and cs.can_iq()
    r = P.preprocess_continuous(cs, P.PrepParams(suav=0.05, unir=0.2, espureo=0.05), umbral_db=12)
    pdw = P.to_pdwset(r, cs)
    toa = pdw.get("toa") + p.t_start_us
    j = np.abs(toa[:, None] - ng.get("toa")[None, :]).argmin(1)
    assert len(pdw) >= 0.95 * len(ng) and np.mean(np.abs(toa - ng.get("toa")[j]) < 0.05) > 0.95
    assert np.median(np.abs(pdw.get("pw") - ng.get("pw")[j])) < 0.06
    if fmt == "sigmf":                                       # el WAV no lleva la RF
        assert np.median(np.abs(pdw.get("pf") - ng.get("pf")[j])) < 0.05
    k = int(np.flatnonzero(em[j] == 1)[1])
    assert IN.ana_intra(*cs.iq(pdw.get("toa")[k], pdw.get("pw")[k], pdw.get("pf")[k])[:2]).ttc == 27   # Barker 13
    assert pdw.info["fichero_senal"] == cs.path


@pytest.mark.parametrize("mode", ["externo", "interno"])
def test_continuous_to_ngpdw_with_signal(tmp_path, mode):
    from pulpro.analysis import intra as IN
    from pulpro.io.formats import read_pulses, write_pulses
    from pulpro.io.signal import SignalFile, signal_for_mcm
    _ng, _t, _p, cs = _esm_recording(tmp_path)
    pdw = P.to_pdwset(P.preprocess_continuous(cs, P.PrepParams(suav=0.05, unir=0.2, espureo=0.05)), cs)
    out = write_pulses(str(tmp_path / "rx.ngpdw"), pdw, fmt=".ngpdw", signal=cs, signal_mode=mode)
    ng2 = read_pulses(out)
    s2 = SignalFile(signal_for_mcm(ng2))
    for k in range(0, len(ng2), 7):
        a = IN.ana_intra(*cs.iq(pdw.get("toa")[k], pdw.get("pw")[k], pdw.get("pf")[k])[:2])
        b = IN.ana_intra(*s2.iq(ng2.get("toa")[k], ng2.get("pw")[k], ng2.get("pf")[k])[:2])
        assert a.ttc == b.ttc
    m = read_pulses(write_pulses(str(tmp_path / "idx.mcm"), pdw, fmt=".mcm"))
    assert signal_for_mcm(m) == cs.path                      # el .mcm índice encuentra la grabación
