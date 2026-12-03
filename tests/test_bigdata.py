"""Fase 3d: capturas de decenas de millones de pulsos (lector vectorizado, memoria, dibujo por celdas)."""
import numpy as np
import pytest

from PySide6 import QtCore  # noqa: F401  (carga Qt antes que numpy/MKL en Windows)

from pulpro.core.layers import _uniq
from pulpro.core.pdw import PDWSet
from pulpro.gui.widgets import thin
from pulpro.io.ngpdw import read_ngpdw, write_ngpdw


def _cells(x, y, xr, yr, w, h, cell):
    cw, ch = int(w / cell), int(h / cell)
    m = (x >= xr[0]) & (x <= xr[1]) & (y >= yr[0]) & (y <= yr[1])
    px = ((x[m] - xr[0]) * ((cw - 1) / (xr[1] - xr[0]))).astype(int)
    py = ((y[m] - yr[0]) * ((ch - 1) / (yr[1] - yr[0]))).astype(int)
    return set(zip(px.tolist(), py.tolist()))


@pytest.mark.parametrize("sorted_x", [True, False])
@pytest.mark.parametrize("view", [((0, 1e6), (0, 100)), ((2e5, 2.2e5), (20, 60))])
def test_thin_keeps_every_occupied_cell(sorted_x, view):
    rng = np.random.default_rng(0)
    x = np.sort(rng.random(400_000)) * 1e6
    y = np.where(rng.random(x.size) < 0.5, 50 + rng.normal(0, 3, x.size), rng.random(x.size) * 100)
    xr, yr = view
    k = thin(x, y, xr, yr, 800, 300, 2.0, sorted_x=sorted_x)
    assert np.all(np.diff(k) > 0)
    assert np.all((x[k] >= xr[0]) & (x[k] <= xr[1]) & (y[k] >= yr[0]) & (y[k] <= yr[1]))
    want = _cells(x, y, xr, yr, 800, 300, 2.0)
    got = _cells(x[k], y[k], xr, yr, 800, 300, 2.0)
    assert got == want                                   # ninguna celda ocupada queda vacía
    assert k.size == len(want) or k.size <= 400_000      # uno por celda cuando hay que reducir


def test_thin_small_views_return_everything():
    x = np.arange(1000.0)
    y = np.zeros(1000)
    assert np.array_equal(thin(x, y, (100, 199), (-1, 1), 800, 300), np.arange(100, 200))


def test_uniq_fast_paths():
    a = np.array([5, 1, 5, 3, 1])
    assert _uniq(a).tolist() == [1, 3, 5]
    s = np.arange(10)
    assert _uniq(s).tolist() == list(range(10))
    assert _uniq(np.array([1, 1, 2])).tolist() == [1, 2]


def test_pdwset_keeps_float32_but_toa_float64():
    p = PDWSet(data={"toa": np.arange(5, dtype=np.float32), "pa": np.ones(5, np.float32),
                     "pw": np.ones(5)})
    assert p.get("toa").dtype == np.float64 and p.get("pa").dtype == np.float32 and p.get("pw").dtype == np.float64
    assert p.get("npulso")[-1] == 5


def test_fast_reader_matches_general_reader(tmp_path):
    """Mensajes de disposición fija (lectura vectorizada) y variable (bloque a bloque) en un fichero."""
    n = 3000
    rng = np.random.default_rng(1)
    pdw = PDWSet(data={"toa": np.cumsum(rng.uniform(5, 50, n)), "pa": rng.uniform(0.001, 0.1, n),
                       "pw": rng.uniform(0.1, 20, n), "pf": rng.uniform(2000, 18000, n),
                       "aoa": rng.uniform(0, 360, n), "mop": rng.integers(0, 4, n).astype(float)},
                 info={"t0_utc_ns": 1_700_000_000_000_000_000})
    pri = {"pri_tipo": np.where(np.arange(n) % 7 == 0, 2.0, -1.0), "pri_min": np.full(n, 100.0),
           "pri_max": np.full(n, 140.0), "pri_n": np.full(n, 3.0)}
    f = str(tmp_path / "mix.ngpdw")
    write_ngpdw(f, pdw, pri=pri)                         # PRI solo en 1 de cada 7: disposición variable
    a = read_ngpdw(f)
    write_ngpdw(f, pdw)                                  # sin PRI: disposición fija
    b = read_ngpdw(f)
    for r in (a, b):
        assert len(r) == n and r.info["mensajes_crc_erroneo"] == 0
        for k in ("toa", "pw", "pf", "aoa", "mop"):
            assert np.allclose(r.get(k), pdw.get(k), atol=1e-3, rtol=1e-6), k
        assert np.allclose(r.get("pa"), pdw.get("pa"), rtol=1e-5)
    assert int((a.get("pri_tipo") >= 0).sum()) == int((pri["pri_tipo"] >= 0).sum())
    assert not b.has("pri_tipo") and b.get("pf").dtype == np.float32
