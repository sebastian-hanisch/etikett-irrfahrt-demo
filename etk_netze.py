"""Netze: einfach, ungerichtet, mit Knotennamen und Koordinaten für die Karte (ohne Streamlit, nur numpy).

Angepasste Kopie von `trz_netze.py` aus der Demo „Trefferzeit“ (Klasse `Netz`, Hilfsfunktionen, Handnetz, Gitterhallen mit der Netzfamilie „k gleichmäßig verteilte
Türen“); neu sind die Handnetze mit beliebig wählbaren Türen zwischen den zwei Dreiecken, darunter die Drei-Türen-Variante.

Halle 0 (links) ist die Klasse A, Halle 1 (rechts) die Klasse B."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass(frozen=True)
class Netz:
    name: str
    n: int
    kanten: tuple          # sortierte Paare (u, v) mit u < v
    knoten: tuple          # Name je Knoten
    pos: tuple             # (x, y) je Knoten, nur für die Karte


def netz(name: str, n: int, kanten, knoten=None, pos=None) -> Netz:
    """Netz aus einer Kantenliste; Schleifen, Doppelkanten und Knoten außerhalb 0 … n−1 werden abgewiesen."""
    paare = []
    for u, v in kanten:
        if u == v or not (0 <= u < n and 0 <= v < n):
            raise ValueError(f"ungültige Kante ({u}, {v}) bei {n} Knoten")
        paare.append((min(u, v), max(u, v)))
    if len(set(paare)) != len(paare):
        raise ValueError("doppelte Kante")
    knoten = tuple(str(i) for i in range(n)) if knoten is None else tuple(knoten)
    if pos is None:
        winkel = 2 * np.pi * np.arange(n) / max(n, 1)
        pos = tuple((float(np.cos(w)), float(np.sin(w))) for w in winkel)
    return Netz(name, n, tuple(sorted(paare)), knoten, tuple(pos))


def adjazenz(g: Netz) -> np.ndarray:
    A = np.zeros((g.n, g.n))
    if g.kanten:
        k = np.array(g.kanten)
        A[k[:, 0], k[:, 1]] = 1.0
        A[k[:, 1], k[:, 0]] = 1.0
    return A


def grade(g: Netz) -> np.ndarray:
    d = np.zeros(g.n, dtype=np.int64)
    for u, v in g.kanten:
        d[u] += 1
        d[v] += 1
    return d


def nachbarn(g: Netz) -> list:
    """Sortierte Nachbarlisten (die Reihenfolge legt fest, welche Ziehung welchen Schritt bedeutet)."""
    nb = [[] for _ in range(g.n)]
    for u, v in g.kanten:
        nb[u].append(v)
        nb[v].append(u)
    return [sorted(x) for x in nb]


def ist_zusammenhaengend(g: Netz) -> bool:
    if g.n == 0:
        return False
    nb = nachbarn(g)
    gesehen, stapel = {0}, [0]
    while stapel:
        u = stapel.pop()
        for w in nb[u]:
            if w not in gesehen:
                gesehen.add(w)
                stapel.append(w)
    return len(gesehen) == g.n


def hat_kante(g: Netz, u: int, v: int) -> bool:
    return (min(u, v), max(u, v)) in g.kanten


# ----------------------------------------------------------------------------------------------------------------------------------
# Handnetze: zwei Dreiecke {0, 1, 2} und {3, 4, 5}, dazwischen ein bis drei Türen
# ----------------------------------------------------------------------------------------------------------------------------------

HANDNETZ_POS = ((0.0, 1.4), (0.0, 0.0), (1.2, 0.7), (2.8, 0.7), (4.0, 0.0), (4.0, 1.4))
DREIECKE = ((0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5))
MOEGLICHE_TUEREN = tuple((u, v) for u in (0, 1, 2) for v in (3, 4, 5))   # alle neun Kanten zwischen den Dreiecken
EINE_TUER = ((2, 3),)
ZWEI_TUEREN = ((0, 5), (2, 3))
DREI_TUEREN = ((0, 3), (0, 4), (1, 3))          # die Drei-Türen-Variante: ohne die Tür 2–3
HAND_A = (0, 1, 2)                              # Etikettplätze in der linken Halle
HAND_B = (3, 4, 5)                              # Etikettplätze in der rechten Halle


def hand_netz(tueren) -> Netz:
    """Handnetz mit den angegebenen Türen (ein bis drei verschiedene Kanten zwischen den Dreiecken)."""
    tueren = tuple(sorted((min(u, v), max(u, v)) for u, v in tueren))
    if not 1 <= len(tueren) <= 3 or len(set(tueren)) != len(tueren) or any(t not in MOEGLICHE_TUEREN for t in tueren):
        raise ValueError("ein bis drei verschiedene Türen zwischen den beiden Dreiecken")
    namen = {EINE_TUER: "Handnetz zwei Hallen, eine Tür", ZWEI_TUEREN: "Handnetz zwei Hallen, zwei Türen", DREI_TUEREN: "Handnetz, Drei-Türen-Variante"}
    name = namen.get(tueren, f"Handnetz, Türen {tuer_text(tueren)}")
    return netz(name, 6, list(DREIECKE) + list(tueren), pos=HANDNETZ_POS)


def tuer_schluessel(tueren) -> str:
    """Kurzschlüssel für Adresszeile und Auswahl, etwa „03-04-13“."""
    return "-".join(f"{min(t)}{max(t)}" for t in sorted((min(u, v), max(u, v)) for u, v in tueren))


def tueren_aus_schluessel(schluessel: str) -> tuple:
    return tuple((int(teil[0]), int(teil[1])) for teil in schluessel.split("-"))


def tuer_text(tueren) -> str:
    return ", ".join(f"{u}–{v}" for u, v in sorted(tueren))


def alle_tuerwahlen(anzahl: int) -> list:
    """Alle Mengen von `anzahl` Türen zwischen den beiden Dreiecken, in fester Reihenfolge."""
    return [tuple(c) for c in combinations(MOEGLICHE_TUEREN, anzahl)]


def alle_schluessel() -> tuple:
    """Alle 129 Türwahlen als Schlüssel; die drei benannten Netze stehen vorn."""
    vorn = [tuer_schluessel(t) for t in (EINE_TUER, ZWEI_TUEREN, DREI_TUEREN)]
    rest = [tuer_schluessel(t) for k in (1, 2, 3) for t in alle_tuerwahlen(k)]
    return tuple(vorn + [s for s in rest if s not in vorn])


# ----------------------------------------------------------------------------------------------------------------------------------
# Gitterhallen
# ----------------------------------------------------------------------------------------------------------------------------------

def hallenknoten(a: int, halle: int, zeile: int, spalte: int) -> int:
    """Knotennummer in den Gitterhallen: erst die linke Halle zeilenweise, dann die rechte."""
    if not (halle in (0, 1) and 0 <= zeile < a and 0 <= spalte < a):
        raise ValueError("Platz außerhalb der Halle")
    return halle * a * a + zeile * a + spalte


def tuerzeilen(a: int, k: int) -> list:
    """Zeilen der k gleichmäßig verteilten Türen: floor((i + 0,5)·a / k), in ganzen Zahlen gerechnet."""
    if not 1 <= k <= a:
        raise ValueError("1 bis a Türen")
    return [((2 * i + 1) * a) // (2 * k) for i in range(k)]


def gitter_kanten(a: int, zeilen) -> list:
    """Kanten zweier Gitter a×a mit je einer Tür in jeder Zeile aus `zeilen`."""
    if a < 2:
        raise ValueError("a mindestens 2")
    zeilen = list(zeilen)
    if len(set(zeilen)) != len(zeilen) or not zeilen:
        raise ValueError("mindestens eine Tür, jede Zeile höchstens einmal")
    kanten = []
    for h in (0, 1):
        for z in range(a):
            for s in range(a):
                u = hallenknoten(a, h, z, s)
                if z + 1 < a:
                    kanten.append((u, hallenknoten(a, h, z + 1, s)))
                if s + 1 < a:
                    kanten.append((u, hallenknoten(a, h, z, s + 1)))
    kanten += [(hallenknoten(a, 0, z, a - 1), hallenknoten(a, 1, z, 0)) for z in zeilen]
    return kanten


def gitterhallen(a: int, zeilen) -> Netz:
    kanten = gitter_kanten(a, zeilen)
    namen, pos = [], []
    for h, buchstabe in enumerate("LR"):
        for z in range(a):
            for s in range(a):
                namen.append(f"{buchstabe}({z},{s})")
                pos.append((float(s + h * (a + 1)), float(a - 1 - z)))
    return netz(f"Zwei Gitterhallen {a}×{a}", 2 * a * a, kanten, namen, pos)


def k_tueren(a: int, k: int) -> Netz:
    """Netzfamilie mit k gleichmäßig verteilten Türen (keine Ergänzung einer einzelnen Tür)."""
    return gitterhallen(a, tuerzeilen(a, k))
