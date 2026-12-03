"""Onda continua: simulador (simcw), ficheros continuos (.cnt, WAV, SigMF) y análisis (appcontinuo)."""
import os

import numpy as np
import pytest

from pulpro.analysis import cw as C
from pulpro.io.continuous import ContinuousSignal
from pulpro.sim.cw import CwCfg, simulate

CNT = r"C:\Users\cesareo\Desktop\pulpro\SITRADISER_v6.1\senales_test\senal_continua.cnt"


_N = [0]


def _sim(tmp_path, ext, **kw):
    c = CwCfg(duracion_s=0.05, **kw)
    _N[0] += 1
    r = simulate(c, str(tmp_path / (f"s{_N[0]}" + ext)))
    s = ContinuousSignal(r["fichero"])
    return c, s, s.read(0, s.n)


@pytest.mark.parametrize("ext", [".sigmf-data", ".wav", ".cnt"])
def test_files_round_trip(tmp_path, ext):
    kw = dict(mod="FM", indice=30e3, f_bb_hz=2000.0)
    if ext == ".cnt":
        kw.update(salida="fi", portadora_hz=250e3)
    c, s, x = _sim(tmp_path, ext, **kw)
    assert s.n == 50_000 and s.fs == 1e6 and s.is_complex == (ext != ".cnt")
    sm = C.summary(x, s.fs, s.rf, s.if_)
    if ext != ".wav":                                    # el WAV no guarda la RF
        assert sm.portadora_hz == pytest.approx(c.rf_hz, abs=500)
    assert sm.fm_desviacion_hz == pytest.approx(30e3, rel=0.05) and sm.cadencia_hz == pytest.approx(2000, rel=0.01)
    assert sm.tipo.startswith("FM")


def test_am_fmcw_tone_and_bpsk(tmp_path):
    _, s, x = _sim(tmp_path, ".sigmf-data", mod="AM", indice=0.5, f_bb_hz=1000.0)
    sm = C.summary(x, s.fs, s.rf)
    assert sm.tipo == "AM" and sm.am_profundidad == pytest.approx(0.5, abs=0.03) and sm.cadencia_hz == pytest.approx(1000, rel=0.01)
    _, s, x = _sim(tmp_path, ".sigmf-data", mod="FM", indice=200e3, bb=2, f_bb_hz=500.0)
    sm = C.summary(x, s.fs, s.rf)
    assert sm.fm_desviacion_hz == pytest.approx(200e3, rel=0.06) and sm.cadencia_hz == pytest.approx(500, rel=0.01)
    fi = C.inst_frequency(x, s.fs, 15)
    assert np.percentile(fi, 99) - np.percentile(fi, 1) == pytest.approx(400e3, rel=0.06)   # barrido triangular
    _, s, x = _sim(tmp_path, ".sigmf-data", mod="AM", indice=0.0, portadora_hz=20e3)
    sm = C.summary(x, s.fs, s.rf)
    assert sm.tipo.startswith("Sin modulación") and C.carrier(x, s.fs) == pytest.approx(20e3, abs=5)
    _, s, x = _sim(tmp_path, ".sigmf-data", mod="PM", indice=2 * np.pi, bb=3, niveles=2, f_bb_hz=10e3)
    assert C.summary(x, s.fs, s.rf).tipo == "BPSK" and C.psk_order(x, s.fs) == 2
    ph = np.radians(C.inst_phase(x, s.fs, order=2))
    assert abs(np.mean(np.exp(2j * ph))) > 0.8 and abs(np.mean(np.exp(1j * ph))) < 0.3   # dos fases a 180º


def test_band_decimate_and_trunking(tmp_path):
    _, s, x = _sim(tmp_path, ".sigmf-data", mod="AM", indice=0.0, portadora_hz=100e3, snr_db=10)
    z, fs2, f0 = C.band(x, s.fs, 100e3, 20e3, decimate=True)
    assert fs2 >= 20e3 and f0 == 100e3 and abs(C.carrier(z, fs2)) < 100     # el tono queda en 0 Hz
    y, _, _ = C.band(x, s.fs, 100e3, 20e3)
    f, S = C.spectrum(y, s.fs, 1024)
    assert abs(f[np.argmax(S)] - 100e3) < 2e3 and S[np.argmin(np.abs(f + 300e3))] < S.max() - 30
    t = C.trunking(x, s.fs, 100e3, 0.05)
    assert t.size == x.size and np.std(t[1000:]) > 0


@pytest.mark.skipif(not os.path.isfile(CNT), reason="sin la señal continua de prueba de SITRADISER")
def test_legacy_cnt():
    s = ContinuousSignal(CNT)
    assert s.fmt == "CNT" and s.n == 200_001 and s.fs == 200_000 and not s.is_complex
    sm = C.summary(s.read(0, s.n), s.fs, s.rf, s.if_)
    assert sm.portadora_hz == pytest.approx(50e3, abs=200) and sm.tipo.startswith("FM")
    assert sm.am_profundidad < 0.01                    # envolvente constante
