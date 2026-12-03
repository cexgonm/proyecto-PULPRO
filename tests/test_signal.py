"""Pruebas de la fase 2b: lectura de señal bruta, intrapulso y forma de pulso."""
import os

import numpy as np
import pytest

from pulpro.analysis import intra as I
from pulpro.analysis import slopes as SL

TEST_MCM = r"C:\Users\cesareo\Desktop\pulpro\SITRADISER_v6.1\senales_test\senal_pulsada.mcm"
rng = np.random.default_rng(3)
FM = 250.0
T = np.arange(int(2 * FM)) / FM          # pulso de 2 µs


def _noise(n, snr=25):
    return (rng.normal(0, 1, n) + 1j * rng.normal(0, 1, n)) * 10 ** (-snr / 20) / np.sqrt(2)


def test_pscfd_measures_tone():
    s = np.exp(2j * np.pi * 20 * T)
    f = I.pscfd(s, -61, 0) * FM
    assert np.median(f) == pytest.approx(20, abs=0.05)


@pytest.mark.parametrize("name, sig, code", [
    ("cw", np.exp(2j * np.pi * 20 * T), 10),
    ("chirp_up", np.exp(2j * np.pi * (5 * T + 0.5 * 20 * T ** 2)), 30),
    ("chirp_down", np.exp(2j * np.pi * (40 * T - 0.5 * 20 * T ** 2)), 31),
    ("barker13", np.exp(2j * np.pi * 20 * T) * np.exp(
        1j * np.pi * np.array(I.BARKER_1[13])[np.minimum((T / 2 * 13).astype(int), 12)]), 27),
])
def test_ana_intra_classifies(name, sig, code):
    r = I.ana_intra(sig + _noise(sig.size), FM)
    assert r.ttc == code, (name, r.texto)


def test_chirp_frequency_span():
    s = np.exp(2j * np.pi * (5 * T + 0.5 * 20 * T ** 2))
    r = I.ana_intra(s, FM)
    assert r.f_min < 10 and r.f_max > 40


class FakeSignal:
    """Segmentos AM sintéticos: pulso trapezoidal con flancos de 0,1 µs (subida) y 0,2 µs (bajada)."""
    Fm = 100.0

    def __init__(self, toa, pw):
        self._te = np.asarray(toa) - 2.0
        self.pw = pw

    def te(self):
        return self._te

    def segment_of(self, toa):
        return int(np.searchsorted(self._te, toa, side="right"))

    def read(self, ch, n):
        t = np.arange(1000) / self.Fm - 2.0
        up = np.clip(t / 0.1 + 0.5, 0, 1)                 # TOA y TOA+PW al 50 % (como en un PDW)
        down = np.clip((self.pw - t) / 0.2 + 0.5, 0, 1)
        return np.minimum(up, down) * 0.8


def test_tsb_rise_and_fall_times():
    toa = np.array([100.0, 300.0, 500.0])
    sig = FakeSignal(toa, 1.0)
    sh = SL.tsb_pulsos(sig, toa, np.full(3, 1.0))
    assert sh.ok.all()
    assert np.median(sh.ts) == pytest.approx(0.06, abs=0.03)      # 20 → 80 % de 0,1 µs
    assert np.median(sh.tb) == pytest.approx(0.12, abs=0.04)      # 20 → 80 % de 0,2 µs
    assert np.isfinite(sh.pulses).any()


@pytest.mark.skipif(not os.path.isfile(TEST_MCM), reason="sin la señal de prueba de SITRADISER")
def test_tektronix_reader_and_intra_on_real_capture():
    from pulpro.io.mcm import read_mcm
    from pulpro.io.signal import SignalFile, signal_for_mcm
    m = read_mcm(TEST_MCM)
    sf = SignalFile(signal_for_mcm(m))
    assert sf.fmt == "TekTronix" and sf.Fm == pytest.approx(250) and sf.NSeg == 512 and sf.LSeg == 2048
    assert set(sf.channels) == {"AM", "FM", "I", "Q"}
    te = sf.te()
    assert te.size == 512 and np.all(np.diff(te) > 0)
    toa, pw, pf = m.get("toa"), m.get("pw"), m.get("pf")
    n = sf.segment_of(toa[0])
    fm = sf.read("FM", n)
    p0 = int(np.ceil((toa[0] - te[n - 1]) * sf.Fm))
    assert fm[p0:p0 + int(pw[0] * sf.Fm)].mean() == pytest.approx(pf[0], abs=2)   # PF del PDW = media del FM
    s, Fm, _ = sf.iq(toa[0], pw[0], pf[0])
    assert s.size == pytest.approx(pw[0] * Fm, abs=2)
    assert I.ana_intra(s, Fm).ttc == 10
