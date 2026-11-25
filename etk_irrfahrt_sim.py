"""Simulation der einfachen Irrfahrt bis zum ersten Treffer eines von zwei Etikettplätzen, vektorisiert, mit SplitMix64 (ohne Streamlit, nur numpy).

Angepasste Kopie von `trz_irrfahrt_sim.py` aus der Demo „Trefferzeit“: `BlockZufall` und `nachbar_tabelle` sind unverändert, statt der Trefferzeit zu einem Ziel
wird gezählt, welcher von zwei Plätzen zuerst getroffen wird.

Der Generator liefert exakt dieselbe Folge wie die Klasse `SplitMix64` in `etk_rng.py` (Test: `tests/test_irrfahrt_sim.py`): der k-te Wert ist die Mischung von
Zufalls-Seed + k·γ, also lassen sich ganze Blöcke auf einmal rechnen. Gezogen wird nur ganzzahlig (u64 mod Grad), die Läufe sind damit plattformgleich.

Reihenfolge der Ziehungen: in jedem Schritt bekommt jeder noch laufende Läufer genau einen Wert, in aufsteigender Läufernummer. Der Nachbar ist der Eintrag
Nummer (u64 mod Grad) der aufsteigend sortierten Nachbarliste."""

import numpy as np

import etk_netze as N

GAMMA = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
MASK = (1 << 64) - 1


class BlockZufall:
    """SplitMix64 blockweise: `u64(m)` sind die nächsten m Werte der Folge."""

    def __init__(self, seed: int):
        self.seed = int(seed) & MASK
        self.gezogen = 0

    def u64(self, m: int) -> np.ndarray:
        nummer = np.arange(self.gezogen + 1, self.gezogen + m + 1, dtype=np.uint64)
        self.gezogen += m
        z = nummer * GAMMA + np.full(m, self.seed, dtype=np.uint64)      # uint64-Felder rechnen modulo 2^64
        z = (z ^ (z >> np.uint64(30))) * _M1
        z = (z ^ (z >> np.uint64(27))) * _M2
        return z ^ (z >> np.uint64(31))


def nachbar_tabelle(g: N.Netz):
    """(Tabelle n × Höchstgrad der sortierten Nachbarn, Grade als uint64)."""
    nb = N.nachbarn(g)
    grad = np.array([len(x) for x in nb], dtype=np.uint64)
    tabelle = np.zeros((g.n, max(1, int(grad.max(initial=0)))), dtype=np.int64)
    for u, liste in enumerate(nb):
        tabelle[u, : len(liste)] = liste
    return tabelle, grad


def simuliere_erste_ankunft(g: N.Netz, start: int, a: int, b: int, laeufe: int, seed: int, max_schritte: int = 1_000_000) -> np.ndarray:
    """Je Lauf: 1, wenn die Irrfahrt ab `start` zuerst `a` trifft, 0 bei `b`, −1, wenn sie nach `max_schritte` Schritten keinen von beiden getroffen hat.
    Start auf a oder b zählt sofort."""
    if a == b:
        raise ValueError("zwei verschiedene Etikettplätze")
    if not N.ist_zusammenhaengend(g):
        raise ValueError("Simulation nur auf zusammenhängenden Netzen")
    ergebnis = np.full(laeufe, -1, dtype=np.int64)
    if start in (a, b):
        ergebnis[:] = 1 if start == a else 0
        return ergebnis
    tabelle, grad = nachbar_tabelle(g)
    rng = BlockZufall(seed)
    ort = np.full(laeufe, start, dtype=np.int64)
    aktiv = np.arange(laeufe)
    schritt = 0
    while aktiv.size and schritt < max_schritte:
        schritt += 1
        hier = ort[aktiv]
        wahl = (rng.u64(aktiv.size) % grad[hier]).astype(np.int64)
        dort = tabelle[hier, wahl]
        ort[aktiv] = dort
        fertig = (dort == a) | (dort == b)
        if fertig.any():
            ergebnis[aktiv[fertig]] = (dort[fertig] == a).astype(np.int64)
            aktiv = aktiv[~fertig]
    return ergebnis
