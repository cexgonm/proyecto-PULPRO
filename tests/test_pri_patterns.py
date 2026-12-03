"""PRI precalculado (PDW_PRI_PATTERN de NG-PDW): clasificación, asignación y persistencia."""
import numpy as np
import pytest

from pulpro import pri
from pulpro.core.pri_patterns import PRI_TYPES, PriPatterns, pattern_from_toa
from pulpro.core.project import Project
from pulpro.io.formats import read_pulses, write_pulses
from pulpro.sim.synthetic import Emitter, demo_scenario, generate


@pytest.mark.parametrize("em, tipo, lo, hi, n", [
    (Emitter("f", 700.0, loss=0.2), "FIJA", 700, 700, 1),
    (Emitter("j", 1000.0, jitter_pct=5), "JITTER", 940, 1060, 1),
    (Emitter("s", [300.0, 350.0, 420.0, 380.0, 330.0]), "STAGGER", 300, 420, 5),
    (Emitter("w", [800.0] * 30 + [1200.0] * 30), "DWELL-SWITCH", 800, 1200, 2),
    (Emitter("r", 1000.0, jitter_pct=30), "ALEATORIA", 650, 1350, 1),
])
def test_pattern_types(em, tipo, lo, hi, n):
    pdw, _ = generate([em], duration=2e6, seed=2)
    p = pattern_from_toa(pdw.get("toa"))
    assert PRI_TYPES[p["code"]] == tipo
    assert lo - 1 <= p["pri_min"] and p["pri_max"] <= hi + 1 and p["count"] == n


def test_demo_layers_and_candidates():
    pdw, lab, ems = demo_scenario()
    toa = pdw.get("toa")
    got = [PRI_TYPES[pattern_from_toa(toa[lab == e])["code"]] for e in range(4)]
    assert got == ["JITTER", "FIJA", "STAGGER", "JITTER"]
    pp = PriPatterns(len(pdw))
    res = pri.get("cdif").run(toa)
    pp.assign_candidates(np.arange(len(pdw)), toa, res.candidates, "cdif",
                         features={"pf": pdw.get("pf"), "aoa": pdw.get("aoa")})
    seg = [g for g in pp.groups() if abs(g["pri_min"] - 357) < 2]
    assert seg and seg[0]["tipo"] == "FIJA" and np.mean(lab[seg[0]["idx"]] == 1) > 0.95


def test_ngpdw_and_mcm_carry_patterns(tmp_path):
    pdw, lab, _ = demo_scenario()
    prj = Project(pdw)
    ids = [prj.ws.new_static(f"E{e}", np.nonzero(lab == e)[0]).id for e in range(4)]
    prj.pri_patterns.assign_layers(prj, ids)
    arr = prj.pri_patterns.arrays()
    ng = write_pulses(str(tmp_path / "d.ngpdw"), pdw, pri=arr)
    r = read_pulses(ng)
    assert r.info["pulsos_con_pri_precalculado"] == len(pdw)
    assert np.array_equal(r.get("pri_tipo"), arr["pri_tipo"])
    assert np.allclose(r.get("pri_min"), arr["pri_min"], rtol=1e-6)
    p2 = Project(r)                                          # el proyecto recupera los patrones del fichero
    assert p2.pri_patterns.n_assigned() == len(pdw) and p2.pri_patterns.groups()[0]["origen"] == "fichero"
    empty = read_pulses(write_pulses(str(tmp_path / "e.ngpdw"), r, pri={}))   # «Sin PRI» explícito
    assert not empty.has("pri_tipo")
    m = read_pulses(write_pulses(str(tmp_path / "d.mcm"), pdw, pri=arr))
    assert m.has("pri_tipo") and np.array_equal(m.get("pri_tipo"), arr["pri_tipo"])


def test_project_persists_patterns(tmp_path):
    gpf = r"C:\Users\cesareo\Desktop\pulpro\formato ficheros\grabacion_radar.gpf"
    import os
    if not os.path.isfile(gpf):
        pytest.skip("sin el GPF de ejemplo")
    prj = Project.from_file(gpf)
    lay = prj.ws.new_static("Largos", np.nonzero(prj.pdw.get("pw") > 100)[0])
    prj.pri_patterns.assign_layers(prj, [lay.id])
    path = str(tmp_path / "p.pulpro")
    prj.save(path)
    again = Project.load(path)
    g1, g2 = prj.pri_patterns.groups(), again.pri_patterns.groups()
    assert len(g1) == len(g2) == 1 and g1[0]["tipo"] == g2[0]["tipo"] and np.array_equal(g1[0]["idx"], g2[0]["idx"])
