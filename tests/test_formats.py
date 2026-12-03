"""Formatos de ficheros de pulsos: GPF 1.0/2.0 (lectura) y NG-PDW (lectura y escritura)."""
import os
import struct
import zlib

import numpy as np
import pytest

from pulpro.core.pdw import PDWSet
from pulpro.core.project import Project
from pulpro.io import ngpdw as NG
from pulpro.io.formats import detect, read_pulses, write_pulses
from pulpro.io.mcm import read_mcm
from pulpro.sim.synthetic import demo_scenario

D = r"C:\Users\cesareo\Desktop\pulpro\formato ficheros"
GPF_PAIRS = [(os.path.join(D, "grabacion_radar.gpf"), os.path.join(D, "grabacion_radar.mcm"), "2.0"),
             (os.path.join(D, "gpf antiguo 1_0", "9-dic Grabacion radares Falah2 SH1_ANTPS78.gpf"),
              os.path.join(D, "gpf antiguo 1_0", "9-dic Grabacion radares Falah2 SH1_ANTPS78.mcm"), "1.0")]


def _demo():
    pdw, _, _ = demo_scenario()
    data = dict(pdw.data)
    n = len(pdw)
    data["pbw"] = np.where(np.arange(n) % 3 == 0, 12.5, 0.0)
    data["snr"] = np.linspace(5, 30, n)
    data["chan"] = (np.arange(n) % 4 + 1).astype(float)
    data["mop"] = np.where(data["pbw"] > 0, 3.0, 1.0)
    return PDWSet(data=data, info={"t0_utc_ns": 1_700_000_000_000_000_000}, source="sintético")


@pytest.mark.parametrize("profile", ["A", "B", "C"])
def test_ngpdw_round_trip(tmp_path, profile):
    pdw = _demo()
    path = write_pulses(str(tmp_path / "demo"), pdw, fmt=".ngpdw" if profile == "B" else f".ngpdw-{profile}")
    assert path.endswith(".ngpdw") and detect(path) == "ngpdw"
    r = read_pulses(path)
    assert len(r) == len(pdw) and r.info["mensajes_crc_erroneo"] == 0 and r.info["perfiles"] == profile
    for k, tol in (("toa", 1e-3), ("pw", 1e-3), ("aoa", 1e-4), ("pbw", 1e-6), ("snr", 1e-4), ("chan", 0)):
        assert np.max(np.abs(r.get(k) - pdw.get(k))) <= tol, k
    assert np.max(np.abs(r.get("pf") - pdw.get("pf")) / pdw.get("pf")) < 1e-6          # float32
    pos = pdw.get("pa") > 0                                        # 0 V = −∞ dBm → NaN en NG-PDW
    assert np.max(np.abs(r.get("pa")[pos] - pdw.get("pa")[pos]) / pdw.get("pa")[pos]) < 1e-5
    assert r.info["t0_utc_ns"] == pdw.info["t0_utc_ns"]
    if profile == "A":
        assert not r.has("mop")                                    # sin PDW_EXTENDED
    else:
        assert np.array_equal(r.get("mop"), pdw.get("mop"))


def test_ngpdw_header_and_crc_layout(tmp_path):
    path = write_pulses(str(tmp_path / "x.ngpdw"), _demo(), idx=np.arange(10))
    b = open(path, "rb").read()
    assert b[:4] == b"NGFL" and struct.unpack_from("<I", b, 4)[0] == NG.FILE_VERSION == 3
    assert zlib.crc32(b[:178]) & 0xFFFFFFFF == struct.unpack_from("<I", b, 178)[0]
    pos = NG.FILE_HDR.size
    magic, ver, mtype, prof = struct.unpack_from("<HBBB", b, pos)
    assert (magic, ver, mtype, prof) == (0x4E47, 1, NG.MSG_CONTROL, 2)
    flen = struct.unpack_from("<I", b, pos + 22)[0]
    pos += flen
    assert struct.unpack_from("<HBB", b, pos)[2] == NG.MSG_PDW
    assert struct.unpack_from("<HH", b, pos + 32) == (NG.T_CORE, 36)


def test_ngpdw_reads_30_byte_header_and_relative_toa(tmp_path):
    """Mensaje escrito literalmente como el ejemplo de la guía (cabecera de 30 bytes) y TOA relativo a t0."""
    t0 = 10 ** 18
    payload = b""
    for k in range(5):
        core = NG.PDW_CORE.pack(1000 * k, 1500, 9400.0, 0.0, -50.0, 20.0, 45.0, 1, 1, 0)
        payload += NG.TLV.pack(NG.T_CORE, len(core)) + core
    hdr = bytearray(NG.MSG_HDR.pack(0x4E47, 1, 1, 1, 0, 7, 0, t0, 30 + len(payload), 0))
    msg = hdr + payload
    msg[26:30] = struct.pack("<I", zlib.crc32(bytes(msg)) & 0xFFFFFFFF)
    fh = NG.FILE_HDR.pack(b"NGFL", 1, t0, t0, b"ESM-1", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, b"\0" * 64, 0)
    p = tmp_path / "ej.ngpdw"
    p.write_bytes(fh + b"basura" + bytes(msg))
    r = read_pulses(str(p))
    assert len(r) == 5 and np.allclose(r.get("toa"), [0, 1, 2, 3, 4]) and np.allclose(r.get("pw"), 1.5)
    assert r.info["t0_utc_ns"] == t0 and r.info["esm_id"] == "ESM-1" and r.info["bytes_descartados"] == 6


def test_mcm_skips_absent_optional_descriptors(tmp_path):
    pdw, _, _ = demo_scenario()
    out = write_pulses(str(tmp_path / "a.mcm"), pdw)
    import scipy.io as sio
    m = sio.loadmat(out)
    assert "snr" not in m and "imod" not in m and "toa" in m
    out2 = write_pulses(str(tmp_path / "b.mcm"), _demo())
    assert read_mcm(out2).has("snr")


@pytest.mark.parametrize("gpf, mcm, ver", GPF_PAIRS)
def test_gpf_matches_converted_mcm(gpf, mcm, ver):
    if not os.path.isfile(gpf):
        pytest.skip("sin los ficheros GPF de ejemplo")
    p, q = read_pulses(gpf), read_mcm(mcm)
    assert p.info["formato"] == f"GPF {ver}" and len(p) == len(q)
    for k in ("toa", "pf", "pw"):
        assert np.max(np.abs(p.get(k) - q.get(k))) < 1e-9, k
    if ver == "1.0":
        assert np.max(np.abs(p.get("aoa") - q.get("aoa"))) < 1e-9
    else:
        assert np.allclose(p.get("aoa"), q.get("aoa") * 360 / 65536)   # el .mcm 2.0 deja el AOA sin convertir
        assert np.max(np.abs(p.get("pa") - q.get("pa"))) < 1e-12
    assert p.info["inicio_utc"].startswith("2024-11-14" if ver == "2.0" else "2021-12-09")


def test_project_on_gpf_saves_and_reloads(tmp_path):
    gpf = GPF_PAIRS[0][0]
    if not os.path.isfile(gpf):
        pytest.skip("sin los ficheros GPF de ejemplo")
    prj = Project.from_file(gpf)
    prj.ws.new_static("Largos", np.nonzero(prj.pdw.get("pw") > 100)[0])
    path = str(tmp_path / "g.pulpro")
    prj.save(path)
    again = Project.load(path)
    assert len(again.pdw) == 326 and [l.name for l in again.ws.user_layers()] == ["Largos"]
