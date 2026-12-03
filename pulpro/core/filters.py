"""Filtros paramétricos sobre descriptores.

Permite expresiones como::

    pf > 9000 and pf < 9500 and pw < 2
    between(aoa, 30, 40) or pa >= 0.8
    not (dtoa < 100)

La expresión se analiza con ``ast`` y solo se admiten nombres de
descriptores, números, comparaciones, ``and/or/not``, ``& | ~``, operaciones
aritméticas y las funciones de la lista blanca. Nunca se ejecuta código
arbitrario.
"""
from __future__ import annotations

import ast

import numpy as np

from pulpro.core.pdw import PDWSet

_FUNCS = {
    "between": lambda x, a, b: (x >= min(a, b)) & (x <= max(a, b)),
    "abs": np.abs,
    "isnan": np.isnan,
    "log10": np.log10,
}

_ALLOWED_NODES = (
    ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub, ast.UAdd,
    ast.Invert, ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.Pow,
    ast.BitAnd, ast.BitOr, ast.Compare, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq,
    ast.Name, ast.Load, ast.Constant, ast.Call,
)


class FilterError(ValueError):
    pass


def _check(tree: ast.AST, names: set[str]) -> None:
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise FilterError(f"Elemento no permitido en el filtro: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id not in names and node.id not in _FUNCS:
            raise FilterError(f"Nombre desconocido: {node.id}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS:
                raise FilterError("Solo se permiten las funciones: " + ", ".join(_FUNCS))
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            raise FilterError("Solo se admiten constantes numéricas")


class _Eval(ast.NodeVisitor):
    def __init__(self, env: dict[str, np.ndarray]):
        self.env = env

    def visit_Expression(self, node):
        return self.visit(node.body)

    def visit_Constant(self, node):
        return node.value

    def visit_Name(self, node):
        if node.id in self.env:
            return self.env[node.id]
        return _FUNCS[node.id]

    def visit_BoolOp(self, node):
        vals = [np.asarray(self.visit(v), dtype=bool) for v in node.values]
        out = vals[0]
        for v in vals[1:]:
            out = (out & v) if isinstance(node.op, ast.And) else (out | v)
        return out

    def visit_UnaryOp(self, node):
        v = self.visit(node.operand)
        if isinstance(node.op, (ast.Not, ast.Invert)):
            return ~np.asarray(v, dtype=bool)
        if isinstance(node.op, ast.USub):
            return -v
        return v

    def visit_BinOp(self, node):
        a, b = self.visit(node.left), self.visit(node.right)
        op = node.op
        if isinstance(op, ast.BitAnd):
            return np.asarray(a, dtype=bool) & np.asarray(b, dtype=bool)
        if isinstance(op, ast.BitOr):
            return np.asarray(a, dtype=bool) | np.asarray(b, dtype=bool)
        if isinstance(op, ast.Add):
            return a + b
        if isinstance(op, ast.Sub):
            return a - b
        if isinstance(op, ast.Mult):
            return a * b
        if isinstance(op, ast.Div):
            return a / b
        if isinstance(op, ast.Mod):
            return a % b
        if isinstance(op, ast.Pow):
            return a ** b
        raise FilterError("Operador no soportado")

    def visit_Compare(self, node):
        left = self.visit(node.left)
        out = None
        for op, comp in zip(node.ops, node.comparators):
            right = self.visit(comp)
            if isinstance(op, ast.Lt):
                r = left < right
            elif isinstance(op, ast.LtE):
                r = left <= right
            elif isinstance(op, ast.Gt):
                r = left > right
            elif isinstance(op, ast.GtE):
                r = left >= right
            elif isinstance(op, ast.Eq):
                r = left == right
            else:
                r = left != right
            out = r if out is None else (out & r)
            left = right
        return out

    def visit_Call(self, node):
        f = _FUNCS[node.func.id]
        return f(*[self.visit(a) for a in node.args])


def compile_filter(expr: str, pdw: PDWSet) -> ast.Expression:
    expr = expr.strip()
    if not expr:
        raise FilterError("El filtro está vacío")
    # Se aceptan también los operadores en mayúsculas o en español.
    norm = (" " + expr + " ").replace(" AND ", " and ").replace(" OR ", " or ").replace(" NOT ", " not ")
    norm = norm.replace(" Y ", " and ").replace(" O ", " or ").replace(" NO ", " not ")
    try:
        tree = ast.parse(norm.strip().lower(), mode="eval")
    except SyntaxError as e:
        raise FilterError(f"Sintaxis incorrecta: {e.msg}") from e
    _check(tree, set(pdw.available()))
    return tree


def evaluate(expr: str, pdw: PDWSet, idx: np.ndarray | None = None) -> np.ndarray:
    """Devuelve los índices (sobre la captura) que cumplen el filtro."""
    tree = compile_filter(expr, pdw)
    base = np.arange(len(pdw)) if idx is None else np.asarray(idx, dtype=int)
    env = {name: pdw.get(name)[base] for name in pdw.available()}
    with np.errstate(invalid="ignore", divide="ignore"):
        mask = _Eval(env).visit(tree)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape == ():
        mask = np.full(base.shape, bool(mask))
    return base[mask]
