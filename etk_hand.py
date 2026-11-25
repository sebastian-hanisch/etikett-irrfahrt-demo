"""Rechnungen von Hand am kleinen Netz (ohne Streamlit): „Ausbreiten und festhalten“, der Klumpen und die Zählung aller Türwahlen zwischen den Dreiecken."""

from fractions import Fraction

import numpy as np

import etk_harmonisch as H
import etk_netze as N

HALB = Fraction(1, 2)


# ----------------------------------------------------------------------------------------------------------------------------------
# Ausbreiten und festhalten
# ----------------------------------------------------------------------------------------------------------------------------------

def ausbreiten_schritt(x: np.ndarray, A: np.ndarray, grad: np.ndarray, fest: dict) -> np.ndarray:
    """Jeder freie Platz nimmt das Mittel seiner Nachbarn, die Etikettplätze bleiben auf ihren Werten."""
    y = A @ x / grad
    for knoten, wert in fest.items():
        y[knoten] = wert
    return y


def ausbreiten(g: N.Netz, fest: dict, runden: int) -> np.ndarray:
    """Werte nach 0 … `runden` Runden (Start 0 an den freien Plätzen), eine Zeile je Runde."""
    A = N.adjazenz(g)
    grad = A.sum(axis=1)
    x = np.zeros(g.n)
    for knoten, wert in fest.items():
        x[knoten] = wert
    verlauf = [x]
    for _ in range(runden):
        x = ausbreiten_schritt(x, A, grad, fest)
        verlauf.append(x)
    return np.array(verlauf)


def runden_bis(g: N.Netz, fest: dict, schranke: float = 0.001, grenze: int = 100_000) -> int:
    """Zahl der Runden, bis der größte Fehler gegenüber der exakten Lösung höchstens `schranke` ist."""
    exakt = np.array([float(v) for v in H.bruch_werte(N.nachbarn(g), fest)])
    A = N.adjazenz(g)
    grad = A.sum(axis=1)
    x = np.zeros(g.n)
    for knoten, wert in fest.items():
        x[knoten] = wert
    for runde in range(grenze + 1):
        if np.max(np.abs(x - exakt)) <= schranke:
            return runde
        x = ausbreiten_schritt(x, A, grad, fest)
    raise RuntimeError("Schranke nicht erreicht")


# ----------------------------------------------------------------------------------------------------------------------------------
# Der Klumpen: m freie Plätze, alle paarweise verbunden; Etikett A hängt an a davon, Etikett B an b anderen
# ----------------------------------------------------------------------------------------------------------------------------------

def klumpen_werte(m: int, a: int, b: int) -> dict:
    """Exakte Werte: x (Nachbarn von A), y (Nachbarn von B), z (übrige Plätze); aus den drei Symmetriegleichungen."""
    if a < 1 or b < 1 or m < a + b:
        raise ValueError("a, b mindestens 1 und m mindestens a + b")
    r = m - a - b
    M = [[m - a + 1, -b, -r], [-a, m - b + 1, -r], [-a, -b, a + b]]
    x, y, z = H.bruch_loesen(M, [1, 0, 0])
    return {"x": x, "y": y, "z": z, "uebrige": r}


def klumpen_netz(m: int, a: int, b: int) -> N.Netz:
    """Das ausgeschriebene Netz: Plätze 0 … m−1 im Klumpen, Platz m = Etikett A (an 0 … a−1), Platz m+1 = Etikett B (an a … a+b−1)."""
    kanten = [(i, j) for i in range(m) for j in range(i + 1, m)]
    kanten += [(m, i) for i in range(a)] + [(m + 1, i) for i in range(a, a + b)]
    return N.netz(f"Klumpen m = {m}, a = {a}, b = {b}", m + 2, kanten)


# ----------------------------------------------------------------------------------------------------------------------------------
# Alle Türwahlen zwischen den Dreiecken
# ----------------------------------------------------------------------------------------------------------------------------------

def fall(tueren, ea: int, eb: int) -> dict:
    """Ein Handfall: exakte Werte, die Plätze ohne Etikett, und was die Schwellen ½ und Mittel falsch bzw. offen lassen."""
    g = N.hand_netz(tueren)
    f = H.bruch_werte(N.nachbarn(g), {ea: 1, eb: 0})
    frei = [x for x in range(6) if x not in (ea, eb)]
    mittel = sum(f[x] for x in frei) / len(frei)
    ergebnis = {"tueren": tuple(tueren), "a": ea, "b": eb, "f": f, "frei": frei, "mittel": mittel}
    for name, tau in (("halb", HALB), ("mittel", mittel)):
        falsch = sum(1 for x in frei if f[x] != tau and (f[x] > tau) != (x < 3))
        offen = sum(1 for x in frei if f[x] == tau)
        ergebnis[f"falsch_{name}"] = falsch
        ergebnis[f"offen_{name}"] = offen
    return ergebnis


def alle_faelle(anzahl_tueren: int) -> list:
    """Alle Türwahlen mit `anzahl_tueren` Türen und alle neun Etikettpaare (links, rechts)."""
    return [fall(t, a, b) for t in N.alle_tuerwahlen(anzahl_tueren) for a in N.HAND_A for b in N.HAND_B]


def zaehlung(anzahl_tueren: int) -> dict:
    faelle = alle_faelle(anzahl_tueren)
    return {
        "tueren": anzahl_tueren,
        "faelle": len(faelle),
        "halb_falsch": sum(f["falsch_halb"] > 0 for f in faelle),
        "halb_falsch_oder_offen": sum(f["falsch_halb"] + f["offen_halb"] > 0 for f in faelle),
        "mittel_falsch": sum(f["falsch_mittel"] > 0 for f in faelle),
        "mittel_offen": sum(f["offen_mittel"] > 0 for f in faelle),
    }
