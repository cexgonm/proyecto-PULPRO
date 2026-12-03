"""Pruebas de los análisis de la fase 2 (portados de SITRADISER)."""
import numpy as np
import pytest

from pulpro.analysis import ecm as E
from pulpro.analysis import groups as G
from pulpro.analysis import results as R
from pulpro.analysis import scan as S
from pulpro.analysis import views as V
from pulpro.analysis.dsp import filtmax, hist2, margdat
from pulpro.sim.synthetic import Emitter, generate

rng = np.random.default_rng(0)


def test_margdat_and_filtmax():
    d = np.arange(1, 101, dtype=float)
    mx, mn, n = margdat(d, 0, (95, 5))
    assert mn <= 5 and mx >= 95 and n.size >= 90
    y = filtmax(np.array([0, 1, 3, 1, 0, 0, 2, 5, 2, 0], float), 3, 1)
    assert list(np.nonzero(y)[0]) == [2, 7]


def test_hist2_centres_match_data():
    h, x, y = hist2(np.array([0.0, 0, 10]), np.array([0.0, 0, 10]), 11)
    assert h[0, 0] == 2 and h[10, 10] == 1 and x[0] == 0 and x[10] == 10


@pytest.mark.parametrize("pri, kind", [
    (np.full(600, 1000.0) + rng.normal(0, 0.3, 600), "CONSTANTE"),
    (np.tile([410.0, 530.0, 470.0], 200), "STAGGER"),
])
def test_res_pri_types(pri, kind):
    assert R.res_pri(np.cumsum(pri)).tipo == kind


def test_jitter_is_not_stagger():
    toa = np.cumsum(1000.0 * (1 + rng.uniform(-0.05, 0.05, 800)))
    assert R.res_pri(toa).tipo != "STAGGER"
    assert R.res_pri(toa, dict(robust=True)).tipo == "JITTER"


def test_pw_switch_and_pf_agile():
    pw = np.where(rng.random(800) < 0.5, 1.0, 3.0) + rng.normal(0, 0.01, 800)
    r = R.res_pw(pw)
    assert r.tipo == "SWITCH" and sorted(round(v) for v, _ in r.levels()) == [1, 3]
    pf = 9400 + rng.uniform(-150, 150, 3000)
    assert R.res_pf(pf, dict(esp=0, robust=True)).tipo == "RANDOM"


def test_groups_ppg_pgri():
    base = 1000.0 * np.arange(300)
    toa = np.sort(np.concatenate([base, base + 5, base + 12]))          # grupos de 3 pulsos
    g = G.grp_det(toa, 20)
    assert len(g) == 300 and set(g.count) == {3}
    gp = R.grp_pri(toa)
    assert gp.ppg is not None and round(gp.ppg.levels[0, 0]) == 3
    assert gp.toa_clean.size == 300
    assert G.grp_sup(g, toa.size, 1).size == 600 and G.grp_sup(g, toa.size, 0).size == 900


def test_rgpo_fit_recovers_parabola():
    toa = 500.0 * np.arange(1, 1001)
    t2 = E.gen_ecm(toa, 10, 10, 20, 20, 30, 40)
    d = E.rgpo_detect(t2, 30)
    assert len(d.groups) > 300 and d.dtoa_ecm.max() <= 30 + 1e-9
    f = E.est_par_rgpo(d.toa_ecm, d.dtoa_ecm, 4000, 9, 16000, 31)
    # retardo = 10 + 1e-7·t² µs  →  aceleración = c·1e-7·1e6 = 3e7 m/s²
    assert f is not None and f.aceleracion == pytest.approx(3e7, rel=0.05)


def test_cover_sequences():
    s = E.cvp_evolucion(np.r_[np.full(5, 5.0), np.ones(3), np.full(4, 5.0)], 2.0)
    assert list(s.num_cover) == [5, 4] and list(s.num_threat) == [3] and list(s.start_threat) == [5]


def test_scan_circular():
    pdw, _ = generate([Emitter("V", 1000.0, scan_period=4e6, pa=0.7, jitter_pct=0.3)], duration=30e6, seed=5)
    k = pdw.get("pa") > 0.1
    r = S.res_scn(pdw.get("toa")[k], pdw.get("pa")[k])
    assert r.tipo == "CIRCULAR" and r.periodo == pytest.approx(4.0, abs=0.05)
    assert 5 < r.ancho_haz_grados < 60


def test_density_counts_are_aligned():
    t, n, _ = V.dens_toa(np.array([0.0, 1, 2, 10, 11, 25]), 10.0)
    assert list(t) == [0, 10, 20] and list(n) == [3, 2, 1]


def test_cluster2_finds_dominant_mode():
    x = np.r_[rng.normal(1.0, 0.02, 500), rng.normal(2.0, 0.02, 200)]
    y = np.r_[rng.normal(9400, 1, 500), rng.normal(9600, 1, 200)]
    for mode in ("sitradiser", "ponderado"):
        c = V.cluster2(x, y, mode=mode)
        assert abs(c.mx - 1.0) < 0.1 and abs(c.my - 9400) < 20
    c = V.cluster2(x, y, mode="ponderado")
    assert 450 <= c.idx.size <= 500
