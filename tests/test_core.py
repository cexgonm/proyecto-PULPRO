import os

import numpy as np
import pytest

from pulpro.core import filters
from pulpro.core.layers import LayerError, LayerWorkspace
from pulpro.core.explorer import SignalExplorer
from pulpro.core.pdw import PDWSet, dtoa_of
from pulpro.core.project import Project
from pulpro.io.mcm import read_mcm, write_mcm

SITRA_MCM = r"C:\Users\cesareo\Desktop\pulpro\SITRADISER_v6.1\senales_test\senal_pulsada.mcm"


def make_pdw(n=100):
    rng = np.random.default_rng(0)
    toa = np.cumsum(rng.uniform(5, 15, n))
    return PDWSet({"toa": toa, "pa": rng.uniform(0, 1, n), "pw": rng.uniform(0.5, 3, n),
                   "pf": rng.uniform(9000, 9800, n)})


def test_dtoa_convention():
    d = dtoa_of(np.array([0.0, 10.0, 25.0]))
    assert d.tolist() == [10.0, 10.0, 15.0]


def test_pdw_is_read_only():
    p = make_pdw()
    with pytest.raises(ValueError):
        p.get("toa")[0] = 1.0


def test_filters():
    p = make_pdw()
    idx = filters.evaluate("pf > 9400 and pw < 2", p)
    assert np.all(p.get("pf")[idx] > 9400) and np.all(p.get("pw")[idx] < 2)
    idx2 = filters.evaluate("between(pf, 9400, 9800) Y pw < 2", p)
    assert set(idx2) == set(idx)
    with pytest.raises(filters.FilterError):
        filters.evaluate("__import__('os')", p)
    with pytest.raises(filters.FilterError):
        filters.evaluate("rf > 3", p)


def test_layers_basic_ops():
    p = make_pdw()
    ws = LayerWorkspace(p)
    a = ws.new_static("A", range(0, 40))
    b = ws.new_static("B", range(30, 70))
    assert ws.indices(ws.RESIDUAL_ID).size == 30
    u = ws.combine("union", [a.id, b.id])
    i = ws.combine("intersection", [a.id, b.id])
    d = ws.combine("difference", [a.id, b.id])
    assert ws.indices(u.id).size == 70
    assert ws.indices(i.id).tolist() == list(range(30, 40))
    assert ws.indices(d.id).tolist() == list(range(0, 30))
    ws.move([0, 1, 2], b.id)
    assert 0 in ws.indices(b.id) and 0 not in ws.indices(a.id)
    ws.remove_from(b.id, [0])
    assert 0 not in ws.indices(b.id)
    ws.undo()
    assert 0 in ws.indices(b.id)
    ws.redo()
    assert 0 not in ws.indices(b.id)


def test_locked_and_frozen():
    ws = LayerWorkspace(make_pdw())
    a = ws.new_static("A", [1, 2, 3])
    ws.set_props(a.id, locked=True)
    with pytest.raises(LayerError):
        ws.add_to(a.id, [4])
    with pytest.raises(LayerError):
        ws.add_to(ws.RAW_ID, [4])
    ws.set_current(None)
    ws.set_props(a.id, locked=False, frozen=True)
    assert a.id not in [l.id for l in ws.selectable_layers()]
    with pytest.raises(LayerError):
        ws.set_current(a.id)


def test_derived_layers_update():
    p = make_pdw()
    ws = LayerWorkspace(p)
    hi = ws.new_from_filter("PF alta", "pf > 9400")
    st = ws.new_static("Mitad", range(50))
    inter = ws.combine("intersection", [hi.id, st.id], derived=True)
    n0 = ws.indices(inter.id).size
    ws.add_to(st.id, range(50, 100))
    assert ws.indices(inter.id).size == ws.indices(hi.id).size >= n0
    with pytest.raises(LayerError):
        ws.delete(st.id)                       # hay una derivada que depende de ella
    ws.set_rule(hi.id, {"op": "filter", "expr": "pf > 9700", "base": None})
    assert ws.indices(inter.id).size <= ws.indices(hi.id).size


def test_split_and_merge():
    ws = LayerWorkspace(make_pdw())
    parts = ws.split(ws.RAW_ID, "pf", nclusters=3)
    assert len(parts) == 3
    assert sum(ws.indices(l.id).size for l in parts) == 100
    m = ws.merge([l.id for l in parts], "Todo")
    assert ws.indices(m.id).size == 100


def test_explorer_traceability():
    ws = LayerWorkspace(make_pdw())
    ex = SignalExplorer(ws)
    a = ws.new_static("A", range(10))
    b = ws.new_static("B", range(10, 20))
    beam = ex.promote([a.id, b.id], "Beam_01")
    mode = ex.create("mode", "Búsqueda", [beam.id], category="Búsqueda")
    em = ex.create("emitter", "Radar_X", [mode.id])
    assert ex.indices(em.id).size == 20
    text = "\n".join(ex.genealogy(em.id))
    assert "Beam_01" in text and "Capa «A»" in text
    ws.add_to(a.id, [50])
    assert ex.indices(beam.id).size == 21          # el haz sigue a la capa viva


@pytest.mark.skipif(not os.path.exists(SITRA_MCM), reason="sin fichero de prueba de SITRADISER")
def test_mcm_roundtrip_and_project(tmp_path):
    p = read_mcm(SITRA_MCM)
    assert len(p) == 516 and p.has("pa") and p.has("pf") and not p.has("aoa")
    out = tmp_path / "sub.mcm"
    write_mcm(str(out), p, np.arange(100))
    q = read_mcm(str(out))
    assert len(q) == 100 and np.allclose(q.get("toa"), p.get("toa")[:100])
    assert q.info.get("Tipo") == p.info.get("Tipo")

    prj = Project(p)
    lay = prj.ws.new_static("Tren", range(0, 516, 2))
    prj.explorer.promote([lay.id])
    path = tmp_path / "prueba.pulpro"
    prj.save(str(path))
    prj2 = Project.load(str(path))
    assert prj2.ws.indices(lay.id).size == 258
    assert len(prj2.explorer.of_kind("beam")) == 1
    prj.export_layer(lay.id, str(tmp_path / "tren.layer"))
    imp = prj2.import_layer(str(tmp_path / "tren.layer"))
    assert prj2.ws.indices(imp.id).size == 258
