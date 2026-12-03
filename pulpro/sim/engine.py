"""Motor de simulación de pulsos (PDW) por bloques, para escenarios largos con muchos emisores.

Porta los generadores de SITRADISER/simula (pri_gen.m, pw_gen.m, pf_gen.m, scan_gen.m,
distrada.m, simradar.m) a un modelo **por bloques de tiempo con estado**: cada emisor genera
sus pulsos de forma incremental, de modo que la memoria no depende de la duración. El
original generaba toda la secuencia de golpe (``t = 0:pri:Dur``), lo que limitaba las
simulaciones a unos pocos segundos de señal.

Mejoras de PULPRO sobre simula:

* Escenario con N emisores entrelazados y la **verdad** de cada pulso (emisor, espúreo).
* Modelo de receptor: sensibilidad, cobertura de frecuencia, saturación, ruido de medida
  (TOA, PW, PF, PA, AOA), cuantificación del TOA, tiempo muerto y solape de pulsos.
* AOA, MOP y ancho de banda intrapulso por emisor.
* Reproducible: la misma semilla da exactamente el mismo fichero. Cada emisor tiene su propio
  generador aleatorio, así que sus pulsos no dependen del tamaño de bloque; el ruido del
  receptor y los espúreos/perdidos sí se sortean por bloques.
* Salida en orden estricto de TOA (también entre bloques), para que la verdad se asocie
  pulso a pulso.

Diferencias con el original (documentadas, no son errores de este port):

* Scan circular/raster/helicoidal: el original rellenaba los haces con un bucle que se
  detenía en el primer haz sin pulsos (con PRI larga se perdían los haces siguientes); aquí
  se calcula la fase del scan de cada pulso, sin bucle.
* La tolerancia de amplitud usa la media de la PA del bloque en vez de la de toda la serie.
* ``appsim.m`` llamaba a ``simradar`` con los argumentos desordenados (versión antigua de la
  firma); aquí cada parámetro tiene nombre.

Unidades: tiempos en µs, frecuencias en MHz, PA en voltios sobre 50 Ω (``pa_dbm`` del emisor
y la sensibilidad del receptor en dBm), ángulos en grados.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Iterator

import numpy as np
from scipy.special import erfinv

from pulpro.io.gpf import dbm_to_volts, volts_to_dbm

K999 = math.sqrt(2) * float(erfinv(0.999))   # ±V % cubre el 99,9 % de la gaussiana (como el original)

PRI_TIPOS = {0: "Constante", 1: "Jitter periódico", 2: "Jitter acumulativo", 3: "Grupos", 4: "Aleatoria uniforme",
             5: "Deslizante", 6: "Vobulada (sinusoidal)", 7: "Conmutación aleatoria", 8: "Stagger",
             9: "Dwell-switch"}
VAL_TIPOS = {0: "Constante", 1: "Conmutada (secuencia)", 2: "Salto aleatorio en un rango",
             3: "Salto aleatorio entre valores"}
SCAN_TIPOS = {0: "Fijo (spot)", 1: "Circular", 2: "Sectorial", 3: "Raster circular", 4: "Raster sectorial",
              5: "Helicoidal", 6: "Cónico"}


# =================================================================== configuración
@dataclass
class PriCfg:
    tipo: int = 0
    pri: list = field(default_factory=lambda: [1000.0])      # µs (uno o una secuencia)
    var_pct: float = 10.0                                    # ventana de variación, % de la PRI
    periodo_us: list = field(default_factory=lambda: [1e6])  # periodo de variación (5, 6) o duraciones de dwell (9)
    grupo_us: list = field(default_factory=lambda: [0.0])    # desplazamientos de los pulsos del grupo (3)


@dataclass
class ValCfg:
    tipo: int = 0
    valores: list = field(default_factory=lambda: [1.0])
    tol_pct: float = 0.0


@dataclass
class ScanCfg:
    tipo: int = 0
    periodo_us: list = field(default_factory=lambda: [5e6])  # sectorial: [ida, vuelta]
    iluminacion_us: float = 50e3                             # tiempo que el haz pasa por el receptor
    niveles: int = 5                                         # raster
    tol_pct: float = 0.0


@dataclass
class EmitterCfg:
    nombre: str = "Emisor"
    pri: PriCfg = field(default_factory=PriCfg)
    pw: ValCfg = field(default_factory=lambda: ValCfg(valores=[1.0]))
    pf: ValCfg = field(default_factory=lambda: ValCfg(valores=[9400.0]))
    scan: ScanCfg = field(default_factory=ScanCfg)
    pa_dbm: float = -30.0                                    # PA de pico en el receptor
    aoa_deg: float = 0.0
    mop: int = 1                                             # código MOP de SITRADISER (-1 desconocido)
    pbw_mhz: float = 0.0                                     # ancho de banda intrapulso
    t0_us: float = 0.0                                       # comienza a emitir
    t_fin_us: float | None = None                            # deja de emitir (None = hasta el final)
    espureos_pct: float = 0.0                                # distrada: pulsos insertados
    perdidos_pct: float = 0.0                                # distrada: pulsos suprimidos
    activo: bool = True
    intra: dict = field(default_factory=lambda: {"tipo": 0, "bw_mhz": 0.0, "n": 13, "simetria": "/"})


@dataclass
class ReceiverCfg:
    sensibilidad_dbm: float = -70.0
    saturacion_dbm: float | None = None
    f_min_mhz: float | None = None
    f_max_mhz: float | None = None
    res_toa_ns: float = 0.0                                  # cuantificación del TOA (0 = sin cuantificar)
    sigma_toa_ns: float = 0.0
    sigma_pw_ns: float = 0.0
    sigma_pf_mhz: float = 0.0
    sigma_pa_db: float = 0.0
    sigma_aoa_deg: float = 0.0
    tiempo_muerto_ns: float = 0.0
    solapes: str = "perder_debil"                            # "perder_debil" o "ninguno"


@dataclass
class Scenario:
    nombre: str = "Escenario"
    duracion_s: float = 10.0
    semilla: int = 1
    inicio_utc: str = ""                                     # ISO; vacío = sin fecha
    emisores: list = field(default_factory=list)
    receptor: ReceiverCfg = field(default_factory=ReceiverCfg)
    senal: dict = field(default_factory=dict)                # SignalCfg (fase 3b) como diccionario

    # ------------------------------------------------------------- JSON
    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Scenario":
        em = []
        for e in d.get("emisores", []):
            e = dict(e)
            e["pri"] = PriCfg(**e.get("pri", {}))
            e["pw"] = ValCfg(**e.get("pw", {}))
            e["pf"] = ValCfg(**e.get("pf", {}))
            e["scan"] = ScanCfg(**e.get("scan", {}))
            em.append(EmitterCfg(**e))
        return Scenario(nombre=d.get("nombre", "Escenario"), duracion_s=d.get("duracion_s", 10.0),
                        semilla=d.get("semilla", 1), inicio_utc=d.get("inicio_utc", ""), emisores=em,
                        receptor=ReceiverCfg(**d.get("receptor", {})), senal=dict(d.get("senal", {})))

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2)

    @staticmethod
    def load(path: str) -> "Scenario":
        with open(path, encoding="utf-8") as fh:
            return Scenario.from_dict(json.load(fh))

    def pulse_rate(self) -> float:
        """Pulsos por segundo esperados (antes del receptor)."""
        r = 0.0
        for e in self.emisores:
            if e.activo:
                r += 1e6 / max(np.mean(e.pri.pri), 1e-3) * max(1, len(e.pri.grupo_us) if e.pri.tipo == 3 else 1)
        return r


def validate(e: EmitterCfg) -> list[str]:
    """Errores de configuración de un emisor (mensajes como los de pri_gen.m y compañía)."""
    err = []
    p = e.pri
    if not p.pri or any(x <= 0 for x in p.pri):
        err.append("Los valores de PRI deben ser positivos")
    if p.tipo in (0, 1, 2, 3, 4, 5, 6) and len(p.pri) > 1:
        err.append(f"PRI {PRI_TIPOS[p.tipo]}: se ha especificado más de un valor de PRI")
    if p.tipo in (5, 6):
        if not p.periodo_us or p.periodo_us[0] <= 0:
            err.append("El periodo de variación de PRI debe ser mayor que cero")
        elif round(p.periodo_us[0] / p.pri[0]) < 2:
            err.append("El periodo de variación de PRI es excesivamente pequeño o la PRI muy grande")
        if p.var_pct <= 0:
            err.append("La variación de PRI debe ser mayor que cero")
    if p.tipo == 9 and (not p.periodo_us or any(x <= 0 for x in p.periodo_us)):
        err.append("Dwell-switch: hay que dar las duraciones de cada dwell")
    if p.tipo == 3 and not p.grupo_us:
        err.append("No se ha especificado ningún grupo")
    for nm, v in (("PW", e.pw), ("PF", e.pf)):
        if not v.valores or any(x <= 0 for x in v.valores):
            err.append(f"Los valores de {nm} deben ser positivos")
    from pulpro.sim.intra import IntraCfg
    err += IntraCfg(**e.intra).validate() if isinstance(e.intra, dict) else []
    s = e.scan
    if s.tipo != 0:
        if not s.periodo_us or any(x <= 0 for x in s.periodo_us):
            err.append("El periodo de scan debe ser positivo")
        elif s.tipo in (2, 4) and len(s.periodo_us) != 2:
            err.append("El scan sectorial necesita dos periodos (ida y vuelta)")
        elif s.tipo in (1, 3, 5) and s.iluminacion_us > s.periodo_us[0]:
            err.append("El tiempo de iluminación es mayor que el periodo de scan")
        if s.tipo != 6 and s.iluminacion_us <= 0:
            err.append("El tiempo de iluminación debe ser positivo")
    return err


# ====================================================================== generadores
class _EmitterGen:
    """Genera los pulsos de un emisor por tramos, conservando el estado entre bloques."""

    BATCH = 65536

    def __init__(self, cfg: EmitterCfg, eid: int, seed: int):
        self.c, self.eid = cfg, eid
        self.rng = np.random.default_rng([seed, eid])
        self.k = 0                     # índice global del siguiente pulso (o grupo)
        self.last = cfg.t0_us          # TOA del último pulso de los tipos acumulativos
        self.dwell = [0, 0]            # (índice de dwell, pulsos que quedan en él)
        self.buf: dict[str, np.ndarray] | None = None
        p = cfg.pri
        self.vstd = (np.mean(p.pri) * p.var_pct / 100) / K999
        self.groups = np.asarray(sorted(p.grupo_us), float) if p.tipo == 3 else None

    # ----------------------------------------------------------------- PRI
    def _toas(self, n: int) -> np.ndarray:
        c, p, rng = self.c, self.c.pri, self.rng
        k = np.arange(self.k, self.k + n, dtype=float)
        pri = p.pri[0]
        t = p.tipo
        if t == 0:
            toa = c.t0_us + pri * k
        elif t == 1:
            toa = c.t0_us + pri * k + self.vstd * rng.standard_normal(n)
        elif t == 3:
            base = c.t0_us + pri * k + self.vstd * rng.standard_normal(n)
            toa = (base[:, None] + self.groups[None, :]).ravel()
        else:
            if t == 2:
                d = pri + self.vstd * rng.standard_normal(n)
            elif t == 4:
                d = pri + (pri * p.var_pct / 100) * (0.5 - rng.random(n))
            elif t == 5:
                nc = round(p.periodo_us[0] / pri)
                d = (pri - pri * p.var_pct / 200) + (pri * p.var_pct / 100 / nc) * np.mod(k, nc + 1)
            elif t == 6:
                nc = round(p.periodo_us[0] / pri)
                d = pri + (pri * p.var_pct / 200) * np.sin(2 * np.pi * k / nc)
            elif t == 7:
                d = np.asarray(p.pri, float)[rng.integers(0, len(p.pri), n)]
            elif t == 8:
                d = np.asarray(p.pri, float)[np.mod(k, len(p.pri)).astype(int)]
            else:                                                     # 9: dwell-switch
                d = np.empty(n)
                i = 0
                while i < n:
                    j, left = self.dwell
                    if left == 0:
                        pr, tv = p.pri[j % len(p.pri)], p.periodo_us[j % len(p.periodo_us)]
                        left = max(1, math.ceil(tv / pr))
                    pr = p.pri[j % len(p.pri)]
                    m = min(left, n - i)
                    d[i:i + m] = pr
                    i += m
                    left -= m
                    self.dwell = [j + 1 if left == 0 else j, left]
            if self.k == 0:
                d[0] = 0.0                                            # el primer pulso cae en t0
            toa = self.last + np.cumsum(d)
            self.last = float(toa[-1])
            if t in (7, 8, 9):
                toa = toa + self.vstd * rng.standard_normal(n)
        return toa

    # ------------------------------------------------------------- PW y PF
    def _values(self, v: ValCfg, k: np.ndarray) -> np.ndarray:
        w = np.asarray(v.valores, float)
        rng = self.rng
        if v.tipo == 0:
            x = np.full(k.size, w[0])
        elif v.tipo == 1:
            x = w[np.mod(k + 1, w.size)]                              # w(rem(1:N, L) + 1) del original
        elif v.tipo == 2:
            x = w.min() + (w.max() - w.min()) * rng.random(k.size)
        else:
            x = w[rng.integers(0, w.size, k.size)]
        if v.tol_pct > 0:
            x = x + (v.tol_pct * x.mean() / 100) / K999 * rng.standard_normal(k.size)
        return x

    # ---------------------------------------------------------------- scan
    def _scan(self, trel: np.ndarray) -> np.ndarray:
        s = self.c.scan
        amp = 1.0
        if s.tipo == 0:
            return np.full(trel.size, amp)
        th = s.iluminacion_us
        tc = th / 2
        a = (1 - 0.01) / tc ** 2 if tc > 0 else 0.0
        if s.tipo in (1, 3, 5):
            T = s.periodo_us[0]
            i = np.floor(trel / T)
            ph = trel - i * T
            g = np.where(ph <= th, amp * (1 - a * (ph - tc) ** 2), 0.0)
            if s.tipo != 1:
                g = g * (1 + np.mod(i, s.niveles)) / s.niveles
            return g
        if s.tipo in (2, 4):
            T1, T2 = s.periodo_us
            C = T1 + T2
            i = np.floor(trel / C)
            ph = trel - i * C
            g = np.zeros(trel.size)
            for j, start in enumerate((0.0, T2)):                     # dos pasadas por ciclo (scan_gen.m)
                inb = (ph >= start) & (ph <= start + th)
                lvl = 1.0
                if s.tipo == 4:
                    lvl = (1 + np.mod(2 * i + j, s.niveles)) / s.niveles
                g = np.where(inb, amp * lvl * (1 - a * (ph - start - tc) ** 2), g)
            return g
        T = s.periodo_us[0]                                           # 6: cónico
        return ((0.5 + 0.25 * np.sin(2 * np.pi * trel / T)) / 0.75) ** 2 * amp

    # ------------------------------------------------------------------ lote
    def _batch(self) -> dict[str, np.ndarray]:
        c = self.c
        n = self.BATCH
        toa = self._toas(n)
        npg = 1 if self.groups is None else self.groups.size
        k = np.arange(self.k * npg, self.k * npg + toa.size)
        self.k += n
        g = self._scan(toa - c.t0_us)
        if c.scan.tol_pct > 0:
            on = g > 0
            if on.any():
                g[on] += (c.scan.tol_pct * g[on].mean() / 100) / K999 * self.rng.standard_normal(on.sum())
                g = np.maximum(g, 0)
        keep = g > 0
        amp = float(dbm_to_volts(np.array([c.pa_dbm]))[0])
        out = {"toa": toa, "pa": g * amp, "pw": self._values(c.pw, k), "pf": self._values(c.pf, k)}
        out = {key: val[keep] for key, val in out.items()}
        order = np.argsort(out["toa"], kind="stable")                 # jitter/grupos pueden desordenar
        return {key: val[order] for key, val in out.items()}

    def take(self, t_end: float) -> dict[str, np.ndarray]:
        """Pulsos con TOA < t_end que aún no se han entregado."""
        c = self.c
        t_stop = min(t_end, c.t_fin_us if c.t_fin_us is not None else np.inf)
        parts = []
        while True:
            if self.buf is None or self.buf["toa"].size == 0:
                self.buf = self._batch()
            i = int(np.searchsorted(self.buf["toa"], t_stop))
            parts.append({key: v[:i] for key, v in self.buf.items()})
            self.buf = {key: v[i:] for key, v in self.buf.items()}
            if self.buf["toa"].size:
                break
        out = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
        if t_stop < t_end:                                            # el emisor ya terminó
            self.buf = {key: v[:0] for key, v in out.items()}
            self.buf["toa"] = np.array([np.inf])
            for key in ("pa", "pw", "pf"):
                self.buf[key] = np.zeros(1)
        return out


# ============================================================================ bloque
@dataclass
class Block:
    toa: np.ndarray
    pa: np.ndarray
    pw: np.ndarray
    pf: np.ndarray
    aoa: np.ndarray
    mop: np.ndarray
    pbw: np.ndarray
    emisor: np.ndarray            # índice del emisor (verdad)
    espureo: np.ndarray           # True si es un pulso insertado (distrada)

    def __len__(self):
        return self.toa.size


_FIELDS = ("toa", "pa", "pw", "pf", "aoa", "mop", "pbw", "emisor", "espureo")


def _concat(bs: list[Block]) -> Block:
    cat = {f: np.concatenate([getattr(b, f) for b in bs]) for f in _FIELDS}
    o = np.argsort(cat["toa"], kind="stable")
    return Block(**{f: v[o] for f, v in cat.items()})


def _slice(b: Block, a: int, e: int) -> Block:
    return Block(**{f: getattr(b, f)[a:e] for f in _FIELDS})


def _distrada(b: dict, cfg: EmitterCfg, rng, t0: float, t1: float) -> tuple[dict, np.ndarray]:
    n = b["toa"].size
    spur = np.zeros(n, bool)
    if n == 0:
        return b, spur
    if cfg.perdidos_pct > 0:
        m = rng.random(n) >= cfg.perdidos_pct / 100
        b = {k: v[m] for k, v in b.items()}
        spur = spur[m]
        n = b["toa"].size
    ne = int(np.floor(n * cfg.espureos_pct / 100)) if n else 0
    if ne > 0:
        src = rng.integers(0, n, ne)
        extra = {k: v[src] for k, v in b.items()}
        extra["toa"] = t0 + (t1 - t0) * rng.random(ne)
        b = {k: np.concatenate([b[k], extra[k]]) for k in b}
        spur = np.concatenate([spur, np.ones(ne, bool)])
    return b, spur


class Simulator:
    """Recorre el escenario por bloques de tiempo y aplica el modelo de receptor."""

    def __init__(self, sc: Scenario, block_pulses: int = 2_000_000):
        self.sc = sc
        act = [(i, e) for i, e in enumerate(sc.emisores) if e.activo]
        for _, e in act:
            err = validate(e)
            if err:
                raise ValueError(f"{e.nombre}: " + "; ".join(err))
        self.gens = [(i, e, _EmitterGen(e, i, sc.semilla)) for i, e in act]
        self.rng = np.random.default_rng([sc.semilla, 99991])
        self.dur_us = sc.duracion_s * 1e6
        rate = max(sc.pulse_rate(), 1.0)
        self.block_us = float(min(self.dur_us, max(1e3, block_pulses / rate * 1e6)))
        self.last_end = -np.inf        # fin (TOA + PW + tiempo muerto) del último pulso entregado
        self.last_pa = 0.0
        self.stats = {"generados": 0, "fuera_de_banda": 0, "bajo_sensibilidad": 0, "solapados": 0,
                      "saturados": 0, "entregados": 0, "espureos": 0, "bloques": 0}

    def blocks(self) -> Iterator[Block]:
        """Bloques en orden estricto de TOA en todo el fichero.

        El ruido de TOA y el jitter pueden hacer que un pulso del final de un bloque caiga
        después del primero del siguiente; cada bloque se entrega fusionado con el principio
        del siguiente, de modo que la salida (y la verdad) queda ordenada.
        """
        t = 0.0
        cur = None
        while t < self.dur_us:
            t1 = min(t + self.block_us, self.dur_us)
            b = self._block(t, t1)
            self.stats["bloques"] += 1
            t = t1
            if cur is None:
                cur = b
                continue
            cat = _concat([cur, b])
            if len(cur):
                n_out = int(np.searchsorted(cat.toa, cur.toa.max(), side="right"))
                out, cur = _slice(cat, 0, n_out), _slice(cat, n_out, len(cat))
                if len(out):
                    yield out
            else:
                cur = cat
        if cur is not None and len(cur):
            yield cur

    def _block(self, t0: float, t1: float) -> Block:
        parts = []
        for eid, cfg, gen in self.gens:
            d = gen.take(t1)
            d, spur = _distrada(d, cfg, gen.rng, t0, t1)
            n = d["toa"].size
            parts.append(dict(d, aoa=np.full(n, cfg.aoa_deg), mop=np.full(n, float(cfg.mop)),
                              pbw=np.full(n, cfg.pbw_mhz), emisor=np.full(n, eid, np.int16), espureo=spur))
        if not parts:
            return Block(*(np.empty(0) for _ in range(7)), np.empty(0, np.int16), np.empty(0, bool))
        cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        o = np.argsort(cat["toa"], kind="stable")
        cat = {k: v[o] for k, v in cat.items()}
        self.stats["generados"] += cat["toa"].size
        return self._receiver(cat)

    # --------------------------------------------------------------- receptor
    def _receiver(self, d: dict) -> Block:
        r, rng, st = self.sc.receptor, self.rng, self.stats
        n = d["toa"].size
        keep = np.ones(n, bool)
        if r.f_min_mhz is not None or r.f_max_mhz is not None:
            fb = np.ones(n, bool)
            if r.f_min_mhz is not None:
                fb &= d["pf"] >= r.f_min_mhz
            if r.f_max_mhz is not None:
                fb &= d["pf"] <= r.f_max_mhz
            st["fuera_de_banda"] += int((~fb).sum())
            keep &= fb
        with np.errstate(divide="ignore"):
            pa_dbm = volts_to_dbm(d["pa"])
        if r.sigma_pa_db > 0:
            pa_dbm = pa_dbm + r.sigma_pa_db * rng.standard_normal(n)
        sens = pa_dbm >= r.sensibilidad_dbm
        st["bajo_sensibilidad"] += int((keep & ~sens).sum())
        keep &= sens
        d = {k: v[keep] for k, v in d.items()}
        pa_dbm = pa_dbm[keep]
        n = d["toa"].size
        # solapes y tiempo muerto: un pulso que empieza antes de que acabe el anterior
        if n and r.solapes == "perder_debil":
            toa, pw = d["toa"], d["pw"]
            alive = np.ones(n, bool)
            dead = r.tiempo_muerto_ns / 1000
            end = toa + pw + dead
            # candidato = empieza antes de que acabe algún pulso anterior; los demás no se tocan
            before = np.maximum.accumulate(np.concatenate(([self.last_end], end)))[:-1]
            cand = toa < before
            if cand.any():                                             # bucle solo en los grupos solapados
                idx = np.flatnonzero(cand)
                starts = idx[np.concatenate(([True], np.diff(idx) > 1))]
                stops = np.concatenate((idx[np.flatnonzero(np.diff(idx) > 1)] + 1, [idx[-1] + 1]))
                for s, e in zip(starts, stops):
                    if s > 0:
                        prev_end, prev_pa, prev_i = end[s - 1], pa_dbm[s - 1], s - 1
                    else:
                        prev_end, prev_pa, prev_i = self.last_end, self.last_pa, -1
                    for i in range(s, e):
                        if toa[i] < prev_end:
                            if pa_dbm[i] > prev_pa and prev_i >= 0:
                                alive[prev_i] = False                  # el fuerte tapa al débil
                            else:
                                alive[i] = False
                                continue
                        prev_end, prev_pa, prev_i = end[i], pa_dbm[i], i
            st["solapados"] += int((~alive).sum())
            if alive.any():
                last = np.flatnonzero(alive)[-1]
                self.last_end = max(self.last_end, float(end[alive].max()))
                self.last_pa = float(pa_dbm[last])
            d = {k: v[alive] for k, v in d.items()}
            pa_dbm = pa_dbm[alive]
            n = d["toa"].size
        if r.saturacion_dbm is not None:
            sat = pa_dbm > r.saturacion_dbm
            st["saturados"] += int(sat.sum())
            pa_dbm = np.minimum(pa_dbm, r.saturacion_dbm)
        # ruido de medida y cuantificación
        toa = d["toa"]
        if r.sigma_toa_ns > 0:
            toa = toa + r.sigma_toa_ns / 1000 * rng.standard_normal(n)
        if r.res_toa_ns > 0:
            q = r.res_toa_ns / 1000
            toa = np.round(toa / q) * q
        pw = d["pw"] + (r.sigma_pw_ns / 1000 * rng.standard_normal(n) if r.sigma_pw_ns > 0 else 0)
        pf = d["pf"] + (r.sigma_pf_mhz * rng.standard_normal(n) if r.sigma_pf_mhz > 0 else 0)
        aoa = d["aoa"] + (r.sigma_aoa_deg * rng.standard_normal(n) if r.sigma_aoa_deg > 0 else 0)
        o = np.argsort(toa, kind="stable")
        st["entregados"] += n
        st["espureos"] += int(d["espureo"].sum())
        return Block(toa=toa[o], pa=dbm_to_volts(pa_dbm)[o], pw=np.maximum(pw, 0)[o], pf=pf[o],
                     aoa=np.mod(aoa, 360)[o], mop=d["mop"][o], pbw=d["pbw"][o], emisor=d["emisor"][o],
                     espureo=d["espureo"][o])
