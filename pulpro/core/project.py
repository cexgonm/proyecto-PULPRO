"""Proyecto PULPRO: captura + capas + Signal Explorer, guardado en JSON (.pulpro)."""
from __future__ import annotations

import json
import os

from pulpro import __version__
from pulpro.core.explorer import SignalExplorer
from pulpro.core.layers import LayerWorkspace
from pulpro.core.pdw import PDWSet
from pulpro.core.pri_patterns import PriPatterns
from pulpro.io.formats import read_pulses

PROJECT_EXT = ".pulpro"
LAYER_EXT = ".layer"


class Project:
    def __init__(self, pdw: PDWSet):
        self.pdw = pdw
        self.ws = LayerWorkspace(pdw)
        self.explorer = SignalExplorer(self.ws)
        self.path: str | None = None
        self.pri_results: list[dict] = []     # resúmenes de cálculos de PRI (trazabilidad)
        self.analysis_results: list[dict] = []  # resultados de análisis (automático, interpulso, scan, ECM...)
        self.signal_path: str | None = None     # fichero de señal bruta (AM/FM/IQ) elegido a mano
        self.pri_patterns = PriPatterns(len(pdw))  # patrón PRI precalculado por pulso (NG-PDW)
        self.pri_patterns.load_from_pdw(pdw)

    @classmethod
    def from_file(cls, path: str) -> "Project":
        """Captura de pulsos en cualquier formato soportado (.mcm, .gpf 1.0/2.0, NG-PDW)."""
        return cls(read_pulses(path))

    from_mcm = from_file          # compatibilidad

    def save(self, path: str) -> None:
        if not path.lower().endswith(PROJECT_EXT):
            path += PROJECT_EXT
        base = os.path.dirname(os.path.abspath(path))
        src = self.pdw.source
        doc = {
            "pulpro": __version__,
            "captura": {
                "ruta": src,
                "ruta_relativa": os.path.relpath(src, base) if src else "",
                "npdw": len(self.pdw),
            },
            "workspace": self.ws.to_dict(),
            "explorer": self.explorer.to_dict(),
            "pri": self.pri_results,
            "analisis": self.analysis_results,
            "senal": self.signal_path,
            "patrones_pri": self.pri_patterns.to_dict(),
        }
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
        self.path = path

    @classmethod
    def load(cls, path: str) -> "Project":
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
        cap = doc["captura"]
        base = os.path.dirname(os.path.abspath(path))
        candidates = [cap.get("ruta", ""), os.path.join(base, cap.get("ruta_relativa", ""))]
        src = next((c for c in candidates if c and os.path.isfile(c)), None)
        if src is None:
            raise FileNotFoundError(
                "No se encuentra la captura del proyecto: " + (cap.get("ruta") or cap.get("ruta_relativa")))
        prj = cls.from_file(src)
        if len(prj.pdw) != cap.get("npdw", len(prj.pdw)):
            raise ValueError("La captura ha cambiado: el número de PDWs no coincide con el del proyecto")
        prj.ws.load_dict(doc["workspace"])
        prj.explorer.load_dict(doc.get("explorer", {}))
        prj.pri_results = doc.get("pri", [])
        prj.analysis_results = doc.get("analisis", [])
        if doc.get("patrones_pri"):
            prj.pri_patterns = PriPatterns(len(prj.pdw))
            prj.pri_patterns.load_dict(doc["patrones_pri"])
        sp = doc.get("senal")
        prj.signal_path = sp if sp and os.path.isfile(sp) else None
        prj.path = path
        return prj

    def export_layer(self, lid: str, path: str) -> None:
        if not path.lower().endswith(LAYER_EXT):
            path += LAYER_EXT
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.ws.export_layer(lid), fh, ensure_ascii=False, indent=1)

    def import_layer(self, path: str):
        with open(path, encoding="utf-8") as fh:
            return self.ws.import_layer(json.load(fh))
