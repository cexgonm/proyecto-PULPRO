"""Periodo y tipo de scan por varias técnicas, PVPRI y lector del formato SCAN."""
import glob
import os

import numpy as np
import pytest

from pulpro.analysis import results as R
from pulpro.analysis import scan_ae as A

rng = np.random.default_rng(1)
T = np.arange(0, 60e6, 1000.0)            # pulsos cada 1 ms durante 60 s (µs)


def _sector(t, period, bw):
    ph = (t % period) / period
    ang = np.where(ph < 0.5, ph * 2, 2 - ph * 2) * 90
    return np.exp(-((ang - 30) / bw) ** 2 * 2.77)


def _keep(a):
    a = a + rng.normal(0, 0.01, a.size)
    k = a > 0.05                            # sensibilidad del receptor
    return T[k], a[k]


@pytest.mark.parametrize("name, amp, pmin, period, tipo", [
    ("circular", np.exp(-(((T % 5e6) / 5e6 * 360 - 180) / 3) ** 2 * 2.77), 0.2, 5.0, "CIRCULAR"),
    ("sectorial", _sector(T, 4e6, 3), 0.2, 4.0, "SECTORIAL"),
    ("cónico", 0.6 + 0.3 * np.sin(2 * np.pi * T / 0.05e6), 0.01, 0.05, "CÓNICO"),
])
def test_period_and_type(name, amp, pmin, period, tipo):
    t, a = _keep(amp)
    ests, per, why, typ, _ = A.analyze(t, a, pmin=pmin)
    assert per == pytest.approx(period, rel=0.01), name
    assert typ.tipo == tipo
    if tipo == "CÓNICO":
        assert typ.kurtosis == pytest.approx(1.5, abs=0.2)      # sinusoide: kurtosis ≈ 1,5 (Barshan-Eravci)


def test_beamwidth_circular():
    t, a = _keep(np.exp(-(((T % 5e6) / 5e6 * 360 - 180) / 3) ** 2 * 2.77))
    _, per, _, typ, _ = A.analyze(t, a)
    teor = 3 * np.sqrt(np.log(10 ** (3 / 20)) / np.log(2))       # −3 dB de una gaussiana con FWHM(amp) 3°
    assert typ.beamwidth_deg == pytest.approx(teor, abs=0.3)


def test_consensus_handles_harmonics():
    e = [A.PeriodEstimate("Autocorrelación", 9.54), A.PeriodEstimate("Periodograma HPS", 3.18)]
    per, why = A.consensus(e)
    assert per == pytest.approx(9.54) and "coinciden" in why


def test_pvpri_detects_wobulated_pri():
    n, t = 4000, np.zeros(4000)
    for i in range(1, n):
        t[i] = t[i - 1] + 1000 * (1 + 0.05 * np.sin(2 * np.pi * 2 * t[i - 1] / 1e6))
    assert R.res_pri(t, dict(robust=True)).extra["PVPRI_hz"] == pytest.approx(2.0, abs=0.06)
    toa = np.cumsum(1000 * (1 + rng.uniform(-0.05, 0.05, n)))
    assert R.res_pri(toa, dict(robust=True)).extra.get("PVPRI_hz") is None


SCAN_DIR = r"C:\Users\cesareo\Desktop\pulpro\documentacion\nSCAN\_Scan_Orea\06"


@pytest.mark.skipif(not os.path.isdir(SCAN_DIR), reason="sin las grabaciones SCAN de ejemplo")
def test_nscan_reader_and_known_arp():
    from pulpro.io.formats import detect, read_pulses
    f = sorted(glob.glob(os.path.join(SCAN_DIR, "elint-08-*")))[0]
    assert detect(f) == "nscan"
    p = read_pulses(f)
    assert len(p) == 4517 and p.info["inicio_utc"].startswith("2004-04-19") and np.all(np.diff(p.get("toa")) >= 0)
    assert 2980 < np.median(p.get("pf")) < 3000
    _, per, _, typ, _ = A.analyze(p.get("toa"), p.get("pa"))
    assert per == pytest.approx(9.36, rel=0.01)                  # AN/TPS-70: ARP 9,36 s según la descripción
    assert typ.tipo == "CIRCULAR"
