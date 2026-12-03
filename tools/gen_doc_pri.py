"""Genera docs/ALGORITMOS_PRI.md a partir de las fichas registradas en el código.

Uso:  python tools/gen_doc_pri.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pulpro import pri  # noqa: E402

lines = [
    "# Algoritmos de cálculo de PRI en PULPRO",
    "",
    "Documento generado automáticamente desde las fichas del código (`pulpro/pri/algorithms.py`).",
    "Para regenerarlo: `python tools/gen_doc_pri.py`.",
    "",
    "## Tabla comparativa (0-5)",
    "",
    "| Método | Descubre PRI | " + " | ".join(lab for _, lab in pri.RATING_KEYS) + " |",
    "|---|---|" + "---|" * len(pri.RATING_KEYS),
]
for a in pri.all_algorithms():
    i = a.info
    lines.append(f"| {i.name} | {'sí' if i.discovers else 'no'} | "
                 + " | ".join(str(i.ratings.get(k, 0)) for k, _ in pri.RATING_KEYS) + " |")
lines.append("")
for a in pri.all_algorithms():
    i = a.info
    lines += [f"## {i.name}", "",
              f"*Familia:* {i.family} · *Complejidad:* {i.complexity} · "
              f"*Descubre el PRI:* {'sí' if i.discovers else 'no'} · *Origen:* {i.origin}", "",
              i.summary, "", "**Aporta frente a los demás**", ""]
    lines += [f"- {g}" for g in i.gains]
    lines += ["", "**Empeora frente a los demás**", ""]
    lines += [f"- {l}" for l in i.losses]
    lines += ["", f"**Recomendado para:** {i.best_for}", "", "| Parámetro | Por defecto | Descripción |", "|---|---|---|"]
    for p in i.params:
        lines.append(f"| {p.label} | {p.default} | {p.help} |")
    if i.references:
        lines += ["", "Referencias:", ""] + [f"- {r}" for r in i.references]
    lines.append("")

os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
out = os.path.join(ROOT, "docs", "ALGORITMOS_PRI.md")
with open(out, "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines))
print("Escrito", out)
