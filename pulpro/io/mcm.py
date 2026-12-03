"""Lectura y escritura de ficheros de descriptores .mcm de SITRADISER.

Un .mcm es un fichero MAT (v5) con las variables ``toa, pa, pw, pf, aoa, ttc,
pbw`` como vectores fila y, opcionalmente, ``info`` (estructura con los datos
de la captura) o ``fichero_am`` (nombre del fichero de señal, formato antiguo).
"""
from __future__ import annotations

import os

import numpy as np
import scipy.io as sio

from pulpro.core.pdw import OPTIONAL, PARAMS, PDWSet


def _to_python(obj):
    """Convierte estructuras de MATLAB leídas por scipy en tipos de Python."""
    if isinstance(obj, sio.matlab.mat_struct):
        return {name: _to_python(getattr(obj, name)) for name in obj._fieldnames}
    if isinstance(obj, np.ndarray):
        if obj.dtype == object:
            return [_to_python(x) for x in obj.ravel()]
        if obj.size == 1:
            return obj.item()
        return obj
    return obj


def _to_matlab(obj):
    """Prepara un diccionario de Python para que scipy lo grabe como estructura."""
    if isinstance(obj, dict):
        return {k: _to_matlab(v) for k, v in obj.items()}
    if obj is None:
        return np.zeros((0, 0))
    if isinstance(obj, list):
        if not obj:
            return np.zeros((0, 0))
        arr = np.empty(len(obj), dtype=object)
        for i, v in enumerate(obj):
            arr[i] = _to_matlab(v)
        return arr
    return obj


def read_mcm(path: str) -> PDWSet:
    """Lee un fichero .mcm y devuelve la captura como ``PDWSet``."""
    m = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    data: dict[str, np.ndarray] = {}
    if "mop" not in m:
        for alias in ("fmop", "MOP"):
            if alias in m:
                m["mop"] = m[alias]
                break
    for k in PARAMS:
        if k in m:
            v = np.asarray(m[k], dtype=float).ravel()
            if v.size:
                data[k] = v
    if "toa" not in data:
        raise ValueError(f"{os.path.basename(path)} no contiene TOAs")
    info: dict = {}
    if "info" in m:
        conv = _to_python(m["info"])
        if isinstance(conv, dict):
            info = conv
    if "fichero_am" in m and "name" not in info:
        info["fichero_am"] = str(m["fichero_am"])
    # Los TOA deben estar ordenados para el análisis de PRI.
    order = np.argsort(data["toa"], kind="stable")
    if np.any(order != np.arange(order.size)):
        data = {k: v[order] for k, v in data.items()}
        info["_reordenado"] = True
    return PDWSet(data=data, info=info, source=os.path.abspath(path))


def write_mcm(path: str, pdw: PDWSet, idx: np.ndarray | None = None, extra: dict | None = None) -> None:
    """Graba un .mcm con todos los pulsos o con un subconjunto (una capa)."""
    if idx is None:
        idx = np.arange(len(pdw))
    idx = np.asarray(idx, dtype=int)
    out = {}
    for k in PARAMS:
        if k in pdw.data:
            out[k] = np.asarray(pdw.data[k][idx], dtype=float).reshape(1, -1)
        elif k in OPTIONAL:
            continue                      # SITRADISER no los conoce: solo se graban si la captura los trae
        else:
            out[k] = np.zeros((0, 0), dtype=np.uint8)
    for k, v in (extra or {}).items():               # p. ej. patrón PRI precalculado (pri_min, pri_tipo...)
        out[k] = np.asarray(v, dtype=float)[idx].reshape(1, -1)
    info = {k: v for k, v in pdw.info.items() if not k.startswith("_")}
    if info:
        if "fichero_am" in info and len(info) == 1:
            out["fichero_am"] = info["fichero_am"]
        else:
            out["info"] = _to_matlab(info)
    if not path.lower().endswith(".mcm"):
        path += ".mcm"
    # savemat añade .mat si el nombre no termina en .mat, por eso se usa un fichero abierto.
    with open(path, "wb") as fh:
        sio.savemat(fh, out, format="5", oned_as="row")
