"""Simulador intrapulso (genintra) y simulador de scan de antena (sim_scan + prueba del clasificador)."""
import numpy as np
import pytest

from pulpro.analysis import intra as IN
from pulpro.sim import intra as SI
from pulpro.sim import scan_sim as SS


def _rng():
    return np.random.default_rng(3)


def test_genintra_borders_noise_and_detuning():
    cfg = SI.IntraCfg(0)
    s = SI.genintra(cfg, 5.0, 50.0, fs_mhz=2.0, snr_db=200, bord_us=1.0, rng=_rng())
    assert s.size == int(np.ceil(7.0 * 50))
    ni = 50                                                   # floor(1 µs · 50 MHz), base 1
    assert np.allclose(s[:ni - 1], 0, atol=1e-6) and np.allclose(s[ni - 1 + 250:], 0, atol=1e-6)
    seg = s[ni - 1:ni - 1 + 250]
    f = np.angle(np.sum(seg[1:] * np.conj(seg[:-1]))) / (2 * np.pi) * 50
    assert abs(f - 2.0) < 1e-6 and np.allclose(np.abs(seg), 1)
    z = SI.genintra(cfg, 5.0, 50.0, snr_db=10, rng=_rng())
    snr = 10 * np.log10(1 / np.mean(np.abs(z - 1) ** 2))
    assert abs(snr - 10) < 0.6                                # SNR sobre la potencia media (gen_ruido.m)
    with pytest.raises(ValueError):
        SI.genintra(SI.IntraCfg(5, n=6), 5.0)                 # Barker 6 no existe


@pytest.mark.parametrize("cfg,ttc", [(SI.IntraCfg(0), 10), (SI.IntraCfg(1, 10.0, 1, "/"), 30),
                                     (SI.IntraCfg(1, 10.0, 1, "\\"), 31), (SI.IntraCfg(5, 0, 13, ">"), 27)])
def test_simulated_pulse_is_recognised(cfg, ttc):
    s = SI.genintra(cfg, 10.0, 100.0, 0.0, 30, 0.0, _rng())
    assert IN.ana_intra(s, 100.0, 0.5, False, 0.05, 2.0, 0.0).ttc == ttc


def test_scan_kinematics_match_sim_scan():
    c = SS.ScanCfg(tipo=1, periodo_s=2.0, dir_tx_deg=90)
    t = np.array([0.0, 0.5, 1.0])
    D, A, _ = SS.kinematics(c, t)
    assert np.allclose(np.rad2deg(D), [90, 180, 270]) and np.all(A == 1)
    c = SS.ScanCfg(tipo=3, periodo_s=2.0, sector_deg=90)        # ida en 1 s, vuelta en 1 s
    D, _, _ = SS.kinematics(c, np.array([0.0, 0.5, 1.0, 1.5]))
    assert np.allclose(np.rad2deg(D), [-45, 0, 45, 0])
    c = SS.ScanCfg(tipo=5, periodo_s=4.0, niveles=4)
    _, A, _ = SS.kinematics(c, np.array([0.1, 1.1, 2.1, 3.1]))
    assert np.allclose(A, [0.25, 0.5, 0.75, 1.0])


def test_level_pattern_and_correction():
    c = SS.ScanCfg(haz_deg=10, dir_rx_deg=0)
    lv = SS.level_db(c, np.deg2rad(np.array([0.0, 2.5, 5.0, 180.0, 359.0])), np.ones(5))
    assert lv[0] == 0 and abs(lv[1] - 20 * np.log10(0.75)) < 1e-9 and lv[2] == -15 and lv[3] == -15
    assert abs(lv[4] - 20 * np.log10(1 - 0.04)) < 1e-9          # cruza 0º/360º
    lo = SS.level_db(c, np.zeros(1), np.array([0.25]))
    assert lo[0] < 0                                          # nivel bajo del raster → más débil (corregido)


def test_pulse_train_and_losses():
    c = SS.ScanCfg(tipo=1, periodo_s=1.0, haz_deg=10, dur_s=2.0, pri_us=1000, dir_rx_deg=90)
    r = SS.simulate(c)
    assert r.toa_us.size + r.perdidos == 2001
    assert 40 < r.toa_us.size < 60                           # 2 pasos por el haz a > −15 dB
    assert np.isclose(r.pa_v.max(), 1.0, atol=1e-3)
    c.perder_bajo_suelo = False
    assert SS.simulate(c).toa_us.size == 2001
    pdw = SS.to_pdw(c, SS.simulate(c))
    assert len(pdw) == 2001


def test_classifier_bench():
    rows = SS.test_classifier(SS.ScanCfg(dur_s=30, haz_deg=10))
    for r in rows:
        assert r.acierto_tipo and r.acierto_periodo, (SS.SCAN_TIPOS[r.tipo], r)
    # raster bidireccional con nº impar de niveles: la amplitud repite cada dos tramas
    r5 = SS.test_classifier(SS.ScanCfg(dur_s=30, haz_deg=10, niveles=3), tipos=[5])[0]
    assert r5.periodo_ok == 2.0 and r5.acierto_periodo
    # límite de muestreo: haz de 2º a PRI 1 ms → 4 pulsos por lóbulo, la forma no se puede comparar
    r2 = SS.test_classifier(SS.ScanCfg(dur_s=30, haz_deg=2), tipos=[2])[0]
    assert r2.acierto_periodo and not r2.acierto_tipo
