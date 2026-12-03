"""Grabación real de demostración y escenario sintético con giro de antena."""
import os

import numpy as np

from pulpro.analysis import scan_ae
from pulpro.io.gpf import read_gpf
from pulpro.sim.synthetic import Emitter, generate, scan_scenario

DEMO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pulpro", "resources", "demo",
                    "Tlemcen, Bousfer, Ghazaouet, Arzew 120s antena 121 grados.gpf")


def test_demo_file():
    p = read_gpf(DEMO)
    assert len(p.data["toa"]) == 9214
    pf, aoa = np.asarray(p.data["pf"]), np.asarray(p.data["aoa"])
    m = (abs(pf - 2851) < 6) & (abs(aoa - 113) < 12)   # radar de 2834/2851 MHz a 113°, PRI 2294 µs
    _e, per, _w, _t, _x = scan_ae.analyze(np.asarray(p.data["toa"])[m], np.asarray(p.data["pa"])[m])
    assert abs(per - 5.1) < 0.1


def test_scan_scenario_arp():
    pdw, lab, ems = scan_scenario()
    toa, pa = pdw.data["toa"], pdw.data["pa"]
    for i, e in enumerate(ems):
        assert e.scan_period > 0
        m = lab == i
        _e, per, _w, _t, _x = scan_ae.analyze(toa[m], pa[m])
        assert abs(per - e.scan_period / 1e6) < 0.03 * e.scan_period / 1e6, (e.name, per)
        gaps = np.diff(toa[m])
        assert (gaps > 0.5 * e.scan_period).sum() >= 2          # solo se ven las iluminaciones


def test_sensitivity_default_unchanged():
    a, _ = generate([Emitter("v", 1000.0, scan_period=4e6)], 1e6, seed=1)
    assert len(a.data["toa"]) > 900                              # sin pa_min no se pierde ningún pulso
