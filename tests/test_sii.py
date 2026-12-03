"""Lector de los .sii del simulador inter/intrapulso de SITRADISER (carpeta «ficheros sii»)."""
import glob
import os

import numpy as np
import pytest

from pulpro.analysis import intra as IN
from pulpro.analysis import preproc as P
from pulpro.io.formats import detect, read_pulses
from pulpro.io.sii import SiiFile
from pulpro.io.signal import SignalFile
from pulpro.sim.output import truth_for

D = r"C:\Users\cesareo\Desktop\pulpro\ficheros sii"
pytestmark = pytest.mark.skipif(not os.path.isdir(D), reason="sin la carpeta de ficheros .sii")


def test_all_files_open():
    fs = sorted(glob.glob(os.path.join(D, "*.sii")))
    assert len(fs) >= 40
    for f in fs:
        assert detect(f) == "sii"
        p = read_pulses(f)
        s = SignalFile(f)
        assert s.fmt == "SII" and s.NSeg == len(p) and set(s.channels) == {"AM", "FM", "I", "Q"}
        assert np.allclose(s.te(), p.get("toa") - 1.0)


def test_legacy_2004_numbering():
    """Los .sii de 2004 (``ttc`` en vez de ``ind_bd_ttc``) usan la numeración sin Costas."""
    f = SiiFile(os.path.join(D, "emisor-6_ pri perio  bak 13.sii"))
    assert f.legacy and f.bd[0]["Tipo"] == 5 and f.bd[0]["cfg"].n == 13 and f.bd[0]["cfg"].simetria == "<"
    g = SiiFile(os.path.join(D, "sta_bar.sii"))                    # 2014: Barker ya es el tipo 5
    assert not g.legacy and g.bd[0]["Tipo"] == 5


def test_regenerated_signal_is_deterministic_and_matches_pdw():
    f = SiiFile(os.path.join(D, "SenalPulsada2.sii"))
    a, b = f.segment(7), SiiFile(f.path).segment(7)
    assert np.array_equal(a, b)
    assert a.size == int(np.ceil((f.pw[6] + 2) * f.fm))
    s = SignalFile(f.path)
    r = P.preprocess(s, P.PrepParams(fm=0, unir=0.1, seg_num=100))
    assert len(r.toa) == 100
    assert np.max(np.abs(np.array(r.toa) - f.toa[:100])) < 0.02
    assert np.max(np.abs(np.array(r.pf) - f.pf[:100])) < 0.5


@pytest.mark.parametrize("name, ttc", [("SenalPulsada2.sii", 30), ("señal2.sii", 31), ("sli_fm_tri.sii", 32),
                                       ("sta_bar.sii", 27), ("emisor-6_ pri perio  bak 13.sii", 27),
                                       ("señal3.sii", 10)])
def test_intrapulse_recognises_modulation(name, ttc):
    s = SignalFile(os.path.join(D, name))
    f = s.sii
    for k in (0, f.toa.size // 2, f.toa.size - 1):
        z, fm, _ = s.iq(f.toa[k], f.pw[k], f.pf[k])
        assert IN.ana_intra(z, fm, 0.5, False, 0.05, 2.0, 0.0).ttc == ttc


def test_truth_per_emitter():
    path = os.path.join(D, "SenalPulsada5.sii")
    meta, em, sp = truth_for(path)
    assert len(meta["emisores"]) == 4 and em.size == len(read_pulses(path)) and sp is None
    assert set(np.unique(em)) == {0, 1, 2, 3}
