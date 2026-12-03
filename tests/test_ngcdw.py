"""NG-CDW: lectura/escritura, extracción de chirps de una grabación continua y verdad del simulador CW."""
import os

import numpy as np
import pytest

from pulpro.analysis import cdw as X
from pulpro.io.continuous import ContinuousSignal
from pulpro.io.ngcdw import (CDW_TEMP, CDW_FREQ, CDW_PHASE, CDW_FP, CDW_DRFM, JUMP, CDWSet, NGCDWError,
                             read_ngcdw, signal_path, to_csv, write_ngcdw)
from pulpro.io.ngpdw import NGPDWError, read_ngpdw
from pulpro.sim.cw import CwCfg, simulate, truth_cdw


class Mem:
    """Grabación en memoria con la interfaz de ContinuousSignal."""

    def __init__(self, z, fs, rf=9.4e9):
        self.z, self.fs, self.n, self.rf, self.if_, self.path = z, fs, z.size, rf, 0.0, "mem.sigmf-data"

    def read(self, a, b):
        return self.z[a:b]


def test_struct_sizes():
    assert (CDW_TEMP.size, CDW_FREQ.size, CDW_PHASE.size, CDW_FP.size, CDW_DRFM.size, JUMP.itemsize) == \
        (40, 22, 16, 38, 5, 8)


def _sample():
    rows = []
    for i in range(600):
        rows.append(dict(toa_ns=1_700_000_000_000_000_000 + i * 100_000, dur_ns=100_000.0, bri_ns=0.0, burst_id=i // 300,
                         chirp_id=i % 300, aoa_deg=45.0, aoa_conf=0.5, pa_dbm=-40.0, snr_db=20.0,
                         f_start=9399.0, f_stop=9401.0, bw=2.0, slope=0.02, slope_dev=0.5, waveform=1, submod=2,
                         phase0=10.0, phase_noise=3.0, coherence=0.9, c2c=-5.0, similarity=0.99, emitter_class=3,
                         anomaly=0, drfm=1, drfm_err_db=-30.0,
                         hash=bytes(range(32)), steps=np.array([9399.0, 9400.0]),
                         if_law=(1000.0, np.linspace(9399, 9401, 11)),
                         jumps=np.array([(100, 180.0), (300, -180.0)], JUMP)))
    return CDWSet.from_rows(rows, meta={"signal_file": "x.sigmf-data", "plataforma": "prueba ñ"})


@pytest.mark.parametrize("prof", ["B", "C"])
def test_roundtrip(tmp_path, prof):
    s = _sample()
    p = write_ngcdw(str(tmp_path / "a"), s, prof)
    assert p.endswith(".ngcdw")
    r = read_ngcdw(p)
    assert len(r) == 600 and r.info["perfiles"] == prof and r.info["mensajes"] == 1 + 3
    assert r.info["mensajes_crc_erroneo"] == 0
    assert r.meta["plataforma"] == "prueba ñ" and r.meta["software"] == "PULPRO"
    for c in ("toa_ns", "dur_ns", "burst_id", "chirp_id", "waveform", "submod"):
        assert np.array_equal(r.data[c], s.data[c]), c
    for c in ("f_start", "slope", "pa_dbm", "slope_dev"):
        assert np.allclose(r.data[c], s.data[c], rtol=1e-6), c
    if prof == "B":
        assert np.all(np.isnan(r.data["phase0"])) and not r.extra[0]
    else:
        assert np.allclose(r.data["c2c"], -5.0) and np.all(r.data["drfm"] == 1)
        e = r.extra[5]
        assert e["hash"] == bytes(range(32)) and np.allclose(e["steps"], [9399, 9400])
        assert e["if_law"][0] == 1000.0 and e["if_law"][1].size == 11
        assert list(e["jumps"]["t"]) == [100, 300]
        assert r.data["emitter_class"][0] == 3


def test_profile_a_rejected(tmp_path):
    with pytest.raises(NGCDWError):
        write_ngcdw(str(tmp_path / "a.ngcdw"), _sample(), "A")


def test_ngpdw_reader_points_to_viewer(tmp_path):
    p = write_ngcdw(str(tmp_path / "a.ngpdw"), _sample(), "B")
    with pytest.raises(NGPDWError, match="NG-CDW"):
        read_ngpdw(p)
    assert len(read_ngcdw(p)) == 600


def test_csv(tmp_path):
    to_csv(_sample(), str(tmp_path / "a.csv"))
    lines = open(tmp_path / "a.csv", encoding="utf-8").read().splitlines()
    assert len(lines) == 601 and "FMCW lineal" in lines[1]


@pytest.mark.parametrize("bb,wf,n_ref", [(1, 1, 100), (2, 2, 200), (0, 3, 199), (3, 4, None)])
def test_extract_vs_truth(tmp_path, bb, wf, n_ref):
    c = CwCfg(fs_hz=2e6, duracion_s=0.05, portadora_hz=0, bb=bb, f_bb_hz=2000, mod="FM", indice=400e3, snr_db=20)
    r = simulate(c, str(tmp_path / "s.sigmf-data"), truth=True)
    ref = read_ngcdw(r["verdad"])
    if n_ref:
        assert len(ref) == n_ref
    s = ContinuousSignal(r["fichero"])
    m = X.extract(s, cfg=X.CdwCfg(bloque=1 << 16))                  # bloques pequeños: prueba las costuras
    k = X.compare(m, ref)
    assert k.emparejados >= len(ref) - 3 and k.n_med <= len(ref)
    assert k.forma_ok == 1.0 and np.all(m.data["waveform"] == wf)
    assert k.err_toa_ns < 1000 and k.err_dur_pct < 0.5 and k.err_f_mhz < 0.003
    if wf in (1, 2):
        assert k.err_slope_pct < 0.5
    assert np.unique(m.data["burst_id"]).size == 1 and np.all(m.data["bri_ns"] == 0)
    m.source = str(tmp_path / "m.ngcdw")
    assert signal_path(m) is None or os.path.isfile(signal_path(m))


def test_extract_low_snr(tmp_path):
    c = CwCfg(fs_hz=2e6, duracion_s=0.02, portadora_hz=0, bb=1, f_bb_hz=2000, mod="FM", indice=400e3, snr_db=5)
    r = simulate(c, str(tmp_path / "s.sigmf-data"), truth=True)
    m = X.extract(ContinuousSignal(r["fichero"]))
    k = X.compare(m, read_ngcdw(r["verdad"]))
    assert k.emparejados >= 37 and k.forma_ok == 1.0 and k.err_slope_pct < 2


def test_windows_cw_bpsk(tmp_path):
    for name, c, wf in (("cw", CwCfg(fs_hz=2e6, duracion_s=0.02, portadora_hz=100e3, mod="FM", indice=0), 0),
                        ("bpsk", CwCfg(fs_hz=2e6, duracion_s=0.02, portadora_hz=100e3, bb=3, niveles=2,
                                       f_bb_hz=50e3, mod="PM", indice=2 * np.pi, snr_db=20), 7)):
        r = simulate(c, str(tmp_path / f"{name}.sigmf-data"))
        m = X.extract(ContinuousSignal(r["fichero"]))
        assert len(m) == 20 and np.all(m.data["waveform"] == wf), name
        assert np.allclose(m.data["f_start"], 9400.0, atol=0.003)
        nj = [len(e.get("jumps", [])) for e in m.extra]
        assert (np.median(nj) > 15) if wf == 7 else not any(nj)


def test_bursts_and_phase(tmp_path):
    fs, T = 2e6, 0.2e-3
    n = int(0.03 * fs)
    t = np.arange(n) / fs
    ph = np.mod(t, T)
    on = np.mod(t, 2e-3) < 1e-3                                      # 5 chirps encendido, 1 ms apagado
    rng = np.random.default_rng(1)
    z = np.exp(1j * 2 * np.pi * (-300e3 * ph + 0.5 * 600e3 / T * ph ** 2)) * on
    z = z + 0.05 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    m = X.extract(Mem(z, fs), cfg=X.CdwCfg(bloque=1 << 15, if_law_pts=16))
    assert np.unique(m.data["burst_id"]).size == 15
    assert np.allclose(m.data["bri_ns"], 2_000_000, atol=1000)                    # ±1 muestra
    full = m.data["burst_id"] > 0
    assert np.all(np.bincount(m.data["burst_id"][full])[1:] == 5)
    bad = ~np.isclose(m.data["slope"], 600e3 / T / 1e12, rtol=0.01)
    assert not bad.any(), (m.data["slope"][bad], m.data["toa_ns"][bad], m.data["dur_ns"][bad])
    assert np.allclose(m.data["dur_ns"], 200_000, rtol=0.01)
    assert np.all(m.data["coherence"] > 0.9) and np.all(m.data["phase_noise"] < 10)
    assert all(e["if_law"][1].size == 16 for e in m.extra)
    p = write_ngcdw(str(tmp_path / "b.ngcdw"), m, "C")
    assert len(read_ngcdw(p)) == len(m)


def test_truth_none_without_fm():
    assert truth_cdw(CwCfg(mod="AM")) is None
