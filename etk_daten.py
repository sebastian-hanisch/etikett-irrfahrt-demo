"""Vorgerechnete Messreihen (`daten/vorgerechnet.json`, erzeugt mit `tools/vorrechnen.py`)."""

import json
from functools import lru_cache
from pathlib import Path

DATEI = Path(__file__).resolve().parent / "daten" / "vorgerechnet.json"


@lru_cache(maxsize=1)
def laden() -> dict:
    return json.loads(DATEI.read_text(encoding="utf-8"))


def kipp(daten: dict, bauart: str, a: int, stufe: str):
    """Zelle der Messreihe „kippt“ oder None (z. B. gleicher Grad mit nur einer Querkante)."""
    return daten["kipp"].get(f"{bauart}_{a}_{stufe}")


def gitter(daten: dict, a: int, tueren: int):
    return daten["gitter"].get(f"{a}_{tueren}")


def gegner(daten: dict, schluessel: str) -> dict:
    return daten["gegner"][schluessel]


def richtung_summe(daten: dict) -> tuple:
    """Über alle Zellen mit streuenden Graden und alle natürlichen Ziehungen: (einseitig zum Platz mit mehr Nachbarn, einseitig zum Platz mit weniger)."""
    mehr = sum(z["alle"]["zu_mehr_nachbarn"] for z in daten["kipp"].values() if z["bauart"] == "streuend")
    weniger = sum(z["alle"]["zu_weniger_nachbarn"] for z in daten["kipp"].values() if z["bauart"] == "streuend")
    return mehr, weniger
