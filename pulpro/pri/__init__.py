"""Cálculo de PRI: registro de algoritmos."""
from pulpro.pri import algorithms  # noqa: F401  (registra los algoritmos)
from pulpro.pri.base import REGISTRY, RATING_KEYS, PriResult  # noqa: F401


def get(key: str):
    return REGISTRY[key]


def all_algorithms():
    return list(REGISTRY.values())
