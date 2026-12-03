import numpy as np
import pytest

from pulpro import pri
from pulpro.pri.base import pri_saca, pri_star, pri_sup
from pulpro.sim.synthetic import Emitter, demo_scenario, generate


@pytest.fixture(scope="module")
def demo():
    pdw, lab, ems = demo_scenario()
    return pdw.get("toa"), lab


@pytest.fixture(scope="module")
def clean():
    pdw, lab = generate([Emitter("a", 250.0, loss=0.1)], 100000.0, seed=3)
    return pdw.get("toa")


def purity(lab, idx):
    counts = np.bincount(lab[idx])
    return counts.max() / counts.sum(), int(np.argmax(counts))


def test_pri_star_and_saca_on_interleaved():
    rng = np.random.default_rng(1)
    a = np.arange(0, 100000, 100.0)
    a = a[rng.random(a.size) > 0.1]
    b = rng.uniform(0, 100000, 400)
    toa = np.sort(np.concatenate([a, b]))
    n0 = pri_star(toa, 100.0, 0.5, 5)
    assert n0 is not None
    idx = pri_saca(toa, 100.0, 0.5, 5, 3)
    found = np.isin(toa[idx], a).mean()
    assert found > 0.97 and idx.size > 0.9 * a.size
    assert np.array_equal(pri_sup(toa, toa[idx]), idx)


def test_clasico(clean):
    r = pri.get("clasico").run(clean, {"pri": 250.0, "tol_abs": 2.0})
    assert len(r.candidates) == 1
    assert abs(r.candidates[0].pri - 250.0) < 0.5


@pytest.mark.parametrize("key", ["sdif_sitra", "dft"])
def test_single_emitter_methods(clean, key):
    params = {"pri_max": 1000.0} if key == "sdif_sitra" else {"pri_max": 1000.0}
    r = pri.get(key).run(clean, params)
    assert r.candidates, r.log
    assert abs(r.candidates[0].pri - 250.0) < 2.5


@pytest.mark.parametrize("key", ["cdif", "sdif", "pri_transform", "hibrido"])
def test_discovery_methods_separate_demo(demo, key):
    toa, lab = demo
    r = pri.get(key).run(toa)
    true_pri = {0: 1000.0, 1: 357.0, 3: 1270.0}
    hits = {}
    for c in r.candidates:
        if c.n_pulses < 100:
            continue
        pur, who = purity(lab, c.indices)
        if who in true_pri and pur > 0.9 and abs(c.pri - true_pri[who]) < 0.02 * true_pri[who]:
            hits[who] = c.n_pulses
    assert set(hits) == set(true_pri), (key, r.log)


def test_streaming_gives_per_pulse(demo):
    toa, lab = demo
    r = pri.get("streaming").run(toa)
    assert r.per_pulse["PRI_precalc"].shape == toa.shape
    assert any(abs(c.pri - 357.0) < 2 for c in r.candidates)


def test_all_algorithms_have_complete_info():
    for alg in pri.all_algorithms():
        i = alg.info
        assert i.gains and i.losses and i.summary and i.best_for
        assert set(i.ratings) == {k for k, _ in pri.RATING_KEYS}
