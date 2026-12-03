"""NG-PDW revisión 3: ipm_type = TMT NyP, TLV 0x0106 PDW_PRI_FIRSTLOOK y lectura de ficheros v1."""
import struct
import zlib

import numpy as np

import pulpro.io.ngpdw as NG
from pulpro.core import tmt
from pulpro.core.pdw import PDWSet


def _pdw(n=600):
    rng = np.random.default_rng(5)
    toa = np.cumsum(rng.uniform(100, 300, n))
    ttc = rng.choice([10, 27, 30, 31, 32, 20, 0], n).astype(float)
    mop = np.floor(ttc / 10)
    fl = np.where(rng.random(n) < 0.7, rng.uniform(100, 300, n), np.nan)
    return PDWSet({"toa": toa, "pa": np.full(n, 0.1), "pw": np.full(n, 2.0), "pf": np.full(n, 9400.0),
                   "pbw": np.full(n, 10.0), "ttc": ttc, "mop": mop, "pri_fl": fl,
                   "pri_fl_conf": np.where(np.isfinite(fl), 0.83, np.nan),
                   "pri_fl_flags": np.where(np.isfinite(fl), NG.FL_LOCKED | NG.FL_JITTER, np.nan)},
                  info={"t0_utc_ns": 1_700_000_000_000_000_000})


def test_tmt_tables():
    assert tmt.name(0x10) == "PMOP_BARKER_13" and tmt.mop_of(0x10) == 2
    assert tmt.mop_of(0x01) == 3 and tmt.mop_of(0x00) == 1 and tmt.mop_of(0xFE) == 0 and tmt.mop_of(0xFF) == -1
    codes = tmt.from_pulpro(np.array([10, 27, 31, 0, np.nan]), np.array([1, 2, 3, 0, 3]), 5)
    assert list(codes) == [0x00, 0x10, 0x02, 0xFE, 0x1D]       # sin TTC: FMOP no caracterizada
    # TTC incoherente con el MOP: manda el MOP
    assert tmt.from_pulpro(np.array([27.0]), np.array([3.0]), 1)[0] == 0x1D


def test_rev3_round_trip_tmt_and_first_look(tmp_path):
    p = _pdw()
    path = str(tmp_path / "r3.ngpdw")
    NG.write_ngpdw(path, p)
    raw = open(path, "rb").read()
    assert struct.unpack_from("<I", raw, 4)[0] == 3
    r = NG.read_ngpdw(path)
    assert np.array_equal(r.get("mop"), p.get("mop"))
    assert np.array_equal(r.get("ttc"), p.get("ttc"))           # los TTC de la prueba tienen TMT exacto
    fl = p.get("pri_fl")
    ok = np.isfinite(fl)
    assert r.info["pulsos_con_pri_first_look"] == ok.sum()
    assert np.allclose(r.get("pri_fl")[ok], fl[ok], rtol=1e-6) and np.all(np.isnan(r.get("pri_fl")[~ok]))
    assert np.allclose(r.get("pri_fl_conf")[ok], 0.83) and np.all(r.get("pri_fl_flags")[ok] == 3)
    # pendiente solo en FMOP: bw / pw = 5 MHz/µs
    ext = raw.find(struct.pack("<HH", NG.T_EXT, NG.PDW_EXT.size))
    slope = struct.unpack_from("<f", raw, ext + 4)[0]
    first_fmop = p.get("ttc")[0] in (30, 31, 32)
    assert slope == (5.0 if first_fmop else 0.0)


def test_rev1_file_keeps_mop_meaning(tmp_path):
    """Un fichero de la revisión 1/2 (file_version 1) lleva el MOP en ipm_type."""
    p = _pdw(50)
    path = str(tmp_path / "v1.ngpdw")
    NG.write_ngpdw(path, p)
    b = bytearray(open(path, "rb").read())
    b[4:8] = struct.pack("<I", 1)
    b[178:182] = struct.pack("<I", zlib.crc32(bytes(b[:178])) & 0xFFFFFFFF)
    # ipm_type de cada PDW_EXTENDED ← MOP (como escribía PULPRO antes de la revisión 3)
    pos, k = 0, 0
    mop = p.get("mop")
    tag = struct.pack("<HH", NG.T_EXT, NG.PDW_EXT.size)
    while True:
        pos = b.find(tag, pos)
        if pos < 0:
            break
        b[pos + 8] = int(mop[k])
        k += 1
        pos += 4
    open(path, "wb").write(bytes(b))
    r = NG.read_ngpdw(path)
    assert np.array_equal(r.get("mop"), mop) and not r.has("ttc")
