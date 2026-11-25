"""Aus den Einstellungen die gezeigte Instanz: Netz, Hallen, Etikettplätze und ihre Werte (ohne Streamlit).

Das Handnetz ist durch Türen und Etikettplätze festgelegt. Bei den übrigen Netzen hängt die Verdrahtung (nur Zufallshallen) und die Etikettziehung am
Zufalls-Seed; beide haben eigene SplitMix64-Ströme."""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

import etk_constants as C
import etk_messung as M
import etk_netze as N
import etk_zufallshallen as Z
from etk_rng import SplitMix64

SEED_ANSICHT = 40_000_000


@dataclass(frozen=True)
class Settings:
    netz: str = C.NETZ_HAND
    tueren: str = "23"
    la: int = 0
    lb: int = 4
    a: int = C.DEFAULT_A
    etiketten: int = 1
    gtueren: str = "a"
    quer: str = "viertel"
    quer_ung: str = "klein"
    schwelle: str = "halb"
    seed: int = C.DEFAULT_SEED


@dataclass(frozen=True)
class Szene:
    g: N.Netz
    A: sp.csr_matrix
    halle: np.ndarray
    etiketten: np.ndarray
    y: np.ndarray
    kanten_zeigen: tuple      # die in der Karte gezeichneten Kanten (bei Zufallshallen nur die zwischen den Hallen)
    nur_quer: bool
    m_quer: int               # Kanten zwischen den Hallen


def netz_seed(seed: int) -> int:
    return SEED_ANSICHT + 2 * int(seed)


def etikett_seed(seed: int) -> int:
    return SEED_ANSICHT + 2 * int(seed) + 1


def hallengroessen(netz: str, a: int) -> tuple:
    return Z.ungleich_groessen(a) if netz == C.NETZ_UNGLEICH else (a * a, a * a)


def querkanten(netz: str, a: int, quer: str, quer_ung: str) -> int:
    if netz == C.NETZ_UNGLEICH:
        return a if quer_ung == "a" else Z.ungleich_groessen(a)[1]
    stufe = quer if not (netz == C.NETZ_GLEICH and quer == "1") else "a"
    return Z.querkanten_zahl(stufe, a)


def _querzahl(kanten, halle) -> int:
    return sum(1 for u, v in kanten if halle[u] != halle[v])


def _kanten_sparse(g: N.Netz) -> sp.csr_matrix:
    return Z.adjazenz_aus_kanten(g.n, g.kanten)


def baue_netz(netz: str, a: int, quer: str, quer_ung: str, gtueren: str, seed: int):
    """(Netz, Adjazenz, Halle je Knoten) für alle Netze außer dem Handnetz."""
    if netz == C.NETZ_GITTER:
        g = N.k_tueren(a, 1 if gtueren == "1" else a)
        return g, _kanten_sparse(g), np.repeat([0, 1], a * a)
    n0, n1 = hallengroessen(netz, a)
    bauart = "gleich" if netz == C.NETZ_GLEICH else "streuend"
    m_x = querkanten(netz, a, quer, quer_ung)
    hn = Z.baue(SplitMix64(netz_seed(seed)), bauart, n0, n1, m_x)
    name = f"{C.NETZ_TEXT[netz]}, {n0} + {n1} Plätze, {m_x} Querkanten"
    return Z.netz_objekt(hn, name, n0, n1), hn.A, hn.halle


def baue_szene(s: Settings) -> Szene:
    if s.netz == C.NETZ_HAND:
        g = N.hand_netz(N.tueren_aus_schluessel(s.tueren))
        halle = np.array([0, 0, 0, 1, 1, 1])
        etiketten, y = np.array([s.la, s.lb]), np.array([1.0, 0.0])
        return Szene(g, _kanten_sparse(g), halle, etiketten, y, g.kanten, False, _querzahl(g.kanten, halle))
    g, A, halle = baue_netz(s.netz, s.a, s.quer, s.quer_ung, s.gtueren, s.seed)
    etiketten, y = M.ziehe_etiketten(SplitMix64(etikett_seed(s.seed)), halle, s.etiketten)
    nur_quer = s.netz != C.NETZ_GITTER
    zeigen = tuple(k for k in g.kanten if halle[k[0]] != halle[k[1]]) if nur_quer else g.kanten
    return Szene(g, A, halle, etiketten, y, zeigen, nur_quer, _querzahl(g.kanten, halle))


def e2_instanz(bauart: str, a: int, stufe: str, seed: int, gezielt: bool):
    """Eine Instanz für Experiment 2: (Adjazenz, Halle, Etiketten, y) oder None, wenn es keine gezielte Ziehung gibt. Ein Etikett je Halle."""
    netz = C.NETZ_GLEICH if bauart == "gleich" else C.NETZ_STREUEND
    _, A, halle = baue_netz(netz, a, stufe, "klein", "a", seed)
    rng = SplitMix64(etikett_seed(seed))
    if gezielt:
        wahl = M.ziehe_gleiche_grade(rng, halle, M.grade_von(A))
        if wahl is None:
            return None
        return A, halle, wahl[0], wahl[1]
    etiketten, y = M.ziehe_etiketten(rng, halle, 1)
    return A, halle, etiketten, y
