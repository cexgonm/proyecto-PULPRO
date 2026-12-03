"""Motor de simulación por bloques (fase 3a): generadores de simula, receptor, salida y verdad."""
import csv
import os

import numpy as np
import pytest

from pulpro.sim.engine import EmitterCfg, PriCfg, ReceiverCfg, Scenario, ScanCfg, Simulator, ValCfg, validate
from pulpro.sim.output import run, truth_for

IDEAL = ReceiverCfg(sensibilidad_dbm=-200, solapes="ninguno")


def _one(em, dur=2.0, rx=IDEAL, seed=1, block=2_000_000):
    sim = Simulator(Scenario("t", dur, seed, "", [em], rx), block)
    bs = list(sim.blocks())
    return {k: np.concatenate([getattr(b, k) for b in bs]) for k in ("toa", "pa", "pw", "pf", "emisor", "espureo")}


def _em(pri, pw=None, pf=None, scan=None, **kw):
    return EmitterCfg("E", pri, pw or ValCfg(0, [1.0]), pf or ValCfg(0, [9000.0]), scan or ScanCfg(0), **kw)


# ------------------------------------------------------------------------ PRI
def test_pri_constant_stagger_and_groups():
    d = np.diff(_one(_em(PriCfg(0, [1000.0])))["toa"])
    assert np.allclose(d, 1000.0)
    d = np.diff(_one(_em(PriCfg(8, [300.0, 400.0, 500.0], 0)))["toa"])
    assert np.allclose(d[:6], [400, 500, 300, 400, 500, 300])               # como pri_gen: empieza en p2
    t = _one(_em(PriCfg(3, [1000.0], 0, grupo_us=[0.0, 12.0, 30.0])))["toa"]
    assert np.allclose(np.diff(t)[:3], [12, 18, 970])


def test_pri_jitter_window_and_uniform():
    d = np.diff(_one(_em(PriCfg(2, [1000.0], 10)), dur=20)["toa"])
    assert d.mean() == pytest.approx(1000, rel=1e-3)
    assert np.mean(np.abs(d - 1000) < 100) > 0.99                           # ±10 % al 99,9 % por pulso
    d = np.diff(_one(_em(PriCfg(4, [1000.0], 10)), dur=20)["toa"])
    assert d.min() >= 950 - 1e-6 and d.max() <= 1050 + 1e-6


def test_pri_sliding_wobulated_switch_dwell():
    d = np.diff(_one(_em(PriCfg(5, [1000.0], 20, [20000.0])))["toa"])
    assert d.min() == pytest.approx(900, abs=1) and d.max() == pytest.approx(1100, abs=11)
    d = np.diff(_one(_em(PriCfg(6, [1000.0], 20, [50000.0])), dur=5)["toa"])
    assert d.min() == pytest.approx(900, abs=1) and d.max() == pytest.approx(1100, abs=1)
    sp = np.abs(np.fft.rfft(d - d.mean()))
    assert np.argmax(sp) == pytest.approx(d.size / 50, abs=1)                # un ciclo cada 50 pulsos
    d = np.diff(_one(_em(PriCfg(7, [300.0, 500.0], 0)), dur=5)["toa"])
    assert set(np.round(d)) == {300, 500}
    d = np.diff(_one(_em(PriCfg(9, [200.0, 250.0], 0, [2000.0, 5000.0])))["toa"])
    runs = np.diff(np.flatnonzero(np.diff(np.round(d)) != 0))
    assert set(runs[:6]) <= {10, 20, 25}                                     # ceil(Tv / PRI) pulsos por dwell


def test_values_switched_and_hopping():
    r = _one(_em(PriCfg(0, [100.0]), pw=ValCfg(1, [1.0, 2.0, 3.0]), pf=ValCfg(2, [9000.0, 9500.0])))
    assert np.allclose(r["pw"][:4], [2, 3, 1, 2])                           # w(rem(1:N, L) + 1)
    assert 9000 <= r["pf"].min() and r["pf"].max() <= 9500 and r["pf"].std() > 100


# ----------------------------------------------------------------------- scan
def test_circular_scan_recovered_by_scan_analysis():
    from pulpro.analysis.scan_ae import analyze
    em = _em(PriCfg(0, [500.0]), scan=ScanCfg(1, [3e6], 60e3), pa_dbm=-30)
    r = _one(em, dur=30)
    assert r["toa"].size == pytest.approx(30 / 3 * 60e3 / 500, rel=0.05)     # solo pulsos dentro del haz
    _, per, _, typ, _ = analyze(r["toa"], r["pa"])
    assert per == pytest.approx(3.0, rel=0.01) and typ.tipo == "CIRCULAR"


def test_validation_messages():
    assert validate(_em(PriCfg(0, [100.0, 200.0])))
    assert validate(_em(PriCfg(0, [100.0]), scan=ScanCfg(2, [1e6], 1e3)))
    assert not validate(_em(PriCfg(8, [100.0, 200.0])))


# ------------------------------------------------------------------ receptor
def test_receiver_sensitivity_band_and_overlap():
    strong = _em(PriCfg(0, [100.0]), pw=ValCfg(0, [5.0]), pa_dbm=-30)
    weak = EmitterCfg("D", PriCfg(0, [100.0]), ValCfg(0, [5.0]), ValCfg(0, [5000.0]), ScanCfg(0), -40, t0_us=2.0)
    sim = Simulator(Scenario("t", 0.01, 1, "", [strong, weak], ReceiverCfg(sensibilidad_dbm=-200)))
    toa = np.concatenate([b.toa for b in sim.blocks()])
    assert sim.stats["solapados"] == 100 and toa.size == 100                 # el fuerte tapa al débil
    sim = Simulator(Scenario("t", 0.01, 1, "", [strong, weak], ReceiverCfg(-35, solapes="ninguno")))
    list(sim.blocks())
    assert sim.stats["bajo_sensibilidad"] == 100
    sim = Simulator(Scenario("t", 0.01, 1, "", [strong, weak], ReceiverCfg(-200, f_min_mhz=6000, solapes="ninguno")))
    list(sim.blocks())
    assert sim.stats["fuera_de_banda"] == 100


def test_output_sorted_across_blocks_and_reproducible():
    ems = [_em(PriCfg(1, [97.0], 30), pa_dbm=-40), _em(PriCfg(2, [131.0], 30), pa_dbm=-45, aoa_deg=90)]
    rx = ReceiverCfg(-200, sigma_toa_ns=300, solapes="ninguno")
    a = np.concatenate([b.toa for b in Simulator(Scenario("t", 3, 5, "", ems, rx), 2000).blocks()])
    b = np.concatenate([b.toa for b in Simulator(Scenario("t", 3, 5, "", ems, rx), 2000).blocks()])
    assert np.all(np.diff(a) >= 0) and np.array_equal(a, b)
    c = np.concatenate([b.toa for b in Simulator(Scenario("t", 3, 5, "", ems, IDEAL), 2000).blocks()])
    e = np.concatenate([b.toa for b in Simulator(Scenario("t", 3, 5, "", ems, IDEAL), 500000).blocks()])
    assert np.array_equal(c, e)                                              # sin ruido: no depende del bloque


# -------------------------------------------------------------------- salida
def test_run_writes_ngpdw_csv_mcm_and_truth(tmp_path):
    from pulpro.io.formats import read_pulses
    from pulpro.io.ngpdw import read_ngpdw
    ems = [_em(PriCfg(8, [300.0, 410.0], 0), pa_dbm=-40, mop=3, pbw_mhz=4.0),
           EmitterCfg("B", PriCfg(0, [777.0]), ValCfg(0, [2.0]), ValCfg(0, [3000.0]), ScanCfg(0), -50, 45,
                      espureos_pct=5, perdidos_pct=5)]
    sc = Scenario("s", 2.0, 3, "2026-11-30T10:00:00Z", ems, ReceiverCfg(-70, sigma_toa_ns=5, res_toa_ns=5))
    base = str(tmp_path / "sim")
    s = run(sc, base, ("ngpdw", "csv", "mcm"), block_pulses=3000)
    ng = read_ngpdw(base + ".ngpdw")
    assert len(ng) == s["entregados"] and ng.info["mensajes_crc_erroneo"] == 0 and "aviso_crc_cabecera" not in ng.info
    assert not ng.info.get("_reordenado") and ng.info["inicio_utc"].startswith("2026-11-30T10:00")
    meta, em, sp = truth_for(base + ".ngpdw")
    assert em.size == len(ng) and sp.sum() == s["espureos"] > 0
    assert np.allclose(ng.get("pf")[em == 1], 3000.0) and np.allclose(ng.get("aoa")[em == 1], 45.0)
    assert set(np.unique(ng.get("mop")[em == 0])) == {3.0}
    m = read_pulses(base + ".mcm")
    assert len(m) == len(ng)
    assert np.allclose(m.get("toa") - m.get("toa")[0], ng.get("toa") - ng.get("toa")[0], atol=1e-3)
    with open(base + ".csv", encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh, delimiter=";"))
    assert len(rows) == len(ng) + 1 and rows[1][-1] in ("E", "B")
    sc2 = Scenario.from_dict(meta["escenario"])
    assert sc2.emisores[0].pri.pri == [300.0, 410.0] and sc2.receptor.res_toa_ns == 5


def test_mcm_limit(tmp_path, monkeypatch):
    import pulpro.sim.output as O
    monkeypatch.setattr(O, "MCM_MAX", 100)
    with pytest.raises(MemoryError, match="NG-PDW"):
        run(Scenario("s", 1.0, 1, "", [_em(PriCfg(0, [1000.0]))], IDEAL), str(tmp_path / "x"), ("mcm",))


# ------------------------------------------------------------ señal (fase 3b)
from pulpro.sim.intra import IntraCfg, costas_sequences, waveform  # noqa: E402


def _freq(w, fm):
    return np.angle(w[1:] * np.conj(w[:-1])) / (2 * np.pi) * fm


def test_waveforms_match_genintra():
    rng = np.random.default_rng(0)
    w = waveform(IntraCfg(1, 20.0, 1, "/"), 10.0, 200.0, rng)
    f = _freq(w, 200.0)
    assert w.size == 2000 and f[0] == pytest.approx(-10, abs=0.1) and f[-1] == pytest.approx(10, abs=0.1)
    f = _freq(waveform(IntraCfg(1, 20.0, 1, "/\\"), 10.0, 200.0, rng), 200.0)
    assert f[0] < -9 and f[1000] > 9 and f[-1] < -9                         # sube y baja
    p = np.angle(waveform(IntraCfg(5, 0, 13, ">"), 13.0, 100.0, rng))
    chips = np.round(np.abs(p[50::100]) / np.pi).astype(int)
    assert chips.tolist() == [1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1]       # Barker 13
    st = np.round(_freq(waveform(IntraCfg(2, 24.0, 4, "/"), 8.0, 200.0, rng), 200.0), 1)
    assert len(set(st)) == 4                                                 # 4 escalones
    for n in (7, 13):
        c = costas_sequences(n)
        assert len(c) and all(sorted(r) == list(range(1, n)) for r in c)    # permutaciones de 1…n−1
    assert IntraCfg(5, 0, 6).validate() and not IntraCfg(4, 30, 7).validate()


@pytest.mark.parametrize("modo", ["externo", "interno"])
def test_signal_simulation_feeds_intra_and_preproc(tmp_path, modo):
    from pulpro.analysis import intra as IN
    from pulpro.analysis.preproc import PrepParams, preprocess
    from pulpro.io.ngpdw import read_ngpdw
    from pulpro.io.signal import SignalFile, signal_for_mcm
    mods = [(dict(tipo=0), 9405.0, 10), (dict(tipo=1, bw_mhz=20.0), 9390.0, 30), (dict(tipo=5, n=13, simetria=">"), 9400.0, 27)]
    ems = [EmitterCfg(f"E{i}", PriCfg(0, [1000.0 + 97 * i]), ValCfg(0, [6.0]), ValCfg(0, [f]), ScanCfg(0), -50,
                      intra=dict(dict(bw_mhz=0.0, n=13, simetria="/"), **m), t0_us=17.0 * i) for i, (m, f, _) in enumerate(mods)]
    sc = Scenario("s", 0.03, 4, "2026-11-30T12:00:00Z", ems, ReceiverCfg(-90, solapes="ninguno"),
                  senal=dict(activo=True, fs_mhz=200.0, rf_mhz=9400.0, seg_us=20.0, pre_us=3.0, ruido_dbm=-85.0,
                             am=modo == "interno", modo=modo))
    base = str(tmp_path / "s")
    s = run(sc, base, ("ngpdw",), block_pulses=20)                          # bloques pequeños: segmentos entre bloques
    assert ("ngiq" in s["ficheros"]) == (modo == "externo")
    ng = read_ngpdw(base + ".ngpdw")
    assert len(ng) == s["entregados"] and ng.info["mensajes_crc_erroneo"] == 0
    sig = SignalFile(signal_for_mcm(ng))
    assert sig.am_derived == (modo == "externo")
    _, em, _ = truth_for(base + ".ngpdw")
    toa, pw, pf = ng.get("toa"), ng.get("pw"), ng.get("pf")
    for i, (_, f, ttc) in enumerate(mods):
        for k in np.flatnonzero(em == i)[:3]:
            r = IN.ana_intra(*sig.iq(toa[k], pw[k], pf[k])[:2])
            assert r.ttc == ttc and r.f_med == pytest.approx(f - 9400.0, abs=0.3)
    r = preprocess(sig, PrepParams(unir=0.1))
    rt = np.array(r.toa)
    d = np.abs(rt[:, None] - toa[None, :]).min(1)
    assert np.mean(d < 0.02) > 0.95 and abs(rt.size - len(ng)) <= 0.05 * len(ng)


# ---------------------------------------------------------- exportación I/Q (3c)
def _sim_signal(tmp_path):
    ems = [EmitterCfg("A", PriCfg(0, [500.0]), ValCfg(0, [4.0]), ValCfg(0, [9410.0]), ScanCfg(0), -50,
                      intra={"tipo": 1, "bw_mhz": 10.0, "n": 13, "simetria": "/"}),
           EmitterCfg("B", PriCfg(0, [730.0]), ValCfg(0, [2.0]), ValCfg(0, [9395.0]), ScanCfg(0), -55, t0_us=111.0)]
    sc = Scenario("x", 0.01, 3, "2026-11-30T12:00:00Z", ems, ReceiverCfg(-90, solapes="ninguno"),
                  senal=dict(activo=True, fs_mhz=100.0, rf_mhz=9400.0, seg_us=10.0, pre_us=2.0, ruido_dbm=-80.0))
    base = str(tmp_path / "x")
    run(sc, base, ("ngpdw",))
    from pulpro.io.ngpdw import read_ngpdw
    from pulpro.io.signal import SignalFile
    ng = read_ngpdw(base + ".ngpdw")
    return ng, SignalFile(base + ".ngiq"), truth_for(base + ".ngpdw")


@pytest.mark.parametrize("fmt", ["wav", "sigmf", "bin_be", "wv"])
def test_iq_export_formats(tmp_path, fmt):
    import json
    from scipy.io import wavfile
    from pulpro.io.iqexport import complex_segment, export_iq, plan
    ng, sig, (meta, em, _) = _sim_signal(tmp_path)
    labels = [meta["emisores"][i] for i in em]
    p = plan(sig, ng.get("toa"), ng.get("pw"), ng.get("pf"), labels)
    assert len(p.segments) == sig.NSeg and len(p.annotations) == len(ng)
    r = export_iq(sig, str(tmp_path / "out"), fmt, p, meta={"origen": "test", "inicio_ns": ng.info["t0_utc_ns"]})
    n = p.n_samples
    if fmt == "wav":
        fs, d = wavfile.read(r["fichero"])
        assert fs == 100_000_000 and d.shape == (n, 2) and d.dtype == np.int16
        iq = d[:, 0] + 1j * d[:, 1]
    elif fmt == "sigmf":
        iq = np.fromfile(r["fichero"], "<i2").astype(float)
        iq = iq[0::2] + 1j * iq[1::2]
        m = json.load(open(r["fichero"].replace("-data", "-meta"), encoding="utf-8"))
        assert m["global"]["core:datatype"] == "ci16_le" and m["captures"][0]["core:frequency"] == 9.4e9
        assert len(m["annotations"]) == len(ng) and {a["core:label"] for a in m["annotations"]} == {"A", "B"}
    elif fmt == "bin_be":
        iq = np.fromfile(r["fichero"], ">i2").astype(float)
        iq = iq[0::2] + 1j * iq[1::2]
    else:
        b = open(r["fichero"], "rb").read()
        assert b.startswith(b"{TYPE: SMU-WV,0}") and f"{{SAMPLES: {n}}}".encode() in b and b.endswith(b"}")
        start = b.index(b": #") + 3
        iq = np.frombuffer(b[start:-1], "<i2").astype(float)
        iq = iq[0::2] + 1j * iq[1::2]
    assert iq.size == n
    k = p.segments[3]
    s0 = int(round((sig.te()[k - 1] - p.t_start_us) * p.fs_mhz))
    seg = complex_segment(sig, k)
    got = iq[s0:s0 + seg.size] / (32767 / r["fondo_escala_v"])
    assert np.allclose(got, seg, atol=2 * r["fondo_escala_v"] / 32767)       # misma señal, I + jQ
    assert r["pico_dbfs"] == pytest.approx(-1.0, abs=0.01)


def test_iq_export_noise_in_gaps(tmp_path):
    from pulpro.io.iqexport import export_iq, plan
    ng, sig, _ = _sim_signal(tmp_path)
    p = plan(sig, t_range=(0, 3000))
    r = export_iq(sig, str(tmp_path / "g.iq"), "bin_le", p, gap="ruido")
    iq = np.fromfile(r["fichero"], "<i2").astype(float)
    iq = (iq[0::2] + 1j * iq[1::2]) * r["fondo_escala_v"] / 32767
    te = sig.te()
    gap = iq[int(round((te[p.segments[0] - 1] + 10.5 - p.t_start_us) * 100)):][:100]
    seg = iq[:150]                                                            # pretrigger: solo ruido
    assert np.std(gap) == pytest.approx(np.std(seg), rel=0.5) and np.std(gap) > 0


def test_wav_switches_to_rf64(tmp_path, monkeypatch):
    from scipy.io import wavfile
    import pulpro.io.iqexport as X
    ng, sig, _ = _sim_signal(tmp_path)
    p = X.plan(sig, t_range=(0, 2000))
    monkeypatch.setattr(X, "WAV_LIMIT", 1000)
    r = X.export_iq(sig, str(tmp_path / "big.wav"), "wav", p)
    head = open(r["fichero"], "rb").read(16)
    assert head[:4] == b"RF64" and head[12:16] == b"ds64"
    fs, d = wavfile.read(r["fichero"])
    assert fs == 100_000_000 and d.shape == (p.n_samples, 2)


@pytest.mark.skipif(not os.path.isdir(r"C:\Users\cesareo\Desktop\pulpro\ejemplos\capturas lecroy"),
                    reason="sin las capturas LeCroy")
def test_iq_export_from_lecroy_i_only(tmp_path):
    from pulpro.analysis import intra as IN
    from pulpro.io.formats import read_pulses
    from pulpro.io.iqexport import export_iq, plan
    from pulpro.io.signal import SignalFile
    base = r"C:\Users\cesareo\Desktop\pulpro\ejemplos\capturas lecroy\almeria2017\14NOV\GHAZAOUETAD"
    sig, pdw = SignalFile(base + ".lam"), read_pulses(base + ".mcm")
    idx = np.arange(10)
    p = plan(sig, pdw.get("toa")[idx], pdw.get("pw")[idx], pdw.get("pf")[idx])
    r = export_iq(sig, str(tmp_path / "lc.sigmf-data"), "sigmf", p)
    iq = np.fromfile(r["fichero"], "<i2").astype(float)
    iq = (iq[0::2] + 1j * iq[1::2]) * r["fondo_escala_v"] / 32767
    k = 3
    s0 = int(round((pdw.get("toa")[k] - p.t_start_us) * p.fs_mhz))
    x = iq[s0:s0 + int(pdw.get("pw")[k] * p.fs_mhz)]
    a = IN.ana_intra(x - x.mean(), p.fs_mhz)
    b = IN.ana_intra(*sig.iq(pdw.get("toa")[k], pdw.get("pw")[k], pdw.get("pf")[k])[:2])
    assert abs(abs(a.f_med) - abs(b.f_med)) < 1.0                            # misma frecuencia (señal analítica)
