"""Zufallshallen: zwei zufällig verdrahtete Hallen mit Querkanten (ohne Streamlit; Zufall: SplitMix64, nur Ganzzahlen, daher plattformgleich).

Bauarten:
* **streuend** (streuende Grade): in jeder Halle round(4,5·Größe) verschiedene zufällige Kanten (mittlerer Innengrad 9), dazu m_x verschiedene zufällige Querkanten.
* **gleich** (gleicher Grad): jeder Platz hat genau D Nachbarn (D = 9, bei m_x = Plätze je Halle D = 10). Die m_x Querkanten verbinden je m_x verschiedene Plätze beider
  Hallen paarweise; diese Plätze haben innen einen Nachbarn weniger. Die Kanten innen entstehen durch Paaren von Stummeln; Schleifen und Doppelkanten werden durch
  Tauschen mit einer zufälligen guten Kante aufgelöst (nicht exakt gleichverteilt über alle solchen Netze).

Gerechnet wird auf der größten Zusammenhangskomponente. Liegt eine Halle nicht zu mindestens 90 % darin (bei nur einer Querkante kann das vorkommen), wird das Netz
neu gezogen und die Zahl der neuen Ziehungen vermerkt."""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

import etk_netze as N

INNENGRAD = 9
MINDESTANTEIL = 0.9
BAUARTEN = ("streuend", "gleich")
QUER_STUFEN = ("1", "a", "viertel", "N")


def kante(u: int, v: int) -> tuple:
    return (u, v) if u < v else (v, u)


def zufaellige_innenkanten(rng, groesse: int, versatz: int, mittlerer_grad: int = INNENGRAD) -> list:
    """round(Größe · mittlerer Grad / 2) verschiedene Kanten innerhalb einer Halle (höchstens alle möglichen)."""
    m = min(int(round(groesse * mittlerer_grad / 2)), groesse * (groesse - 1) // 2)
    gesehen = set()
    while len(gesehen) < m:
        u, v = rng.below(groesse), rng.below(groesse)
        if u != v:
            gesehen.add(kante(versatz + u, versatz + v))
    return sorted(gesehen)


def zufaellige_querkanten(rng, n0: int, n1: int, m_x: int) -> list:
    """m_x verschiedene Kanten zwischen Halle 0 (Knoten 0 … n0−1) und Halle 1 (n0 … n0+n1−1)."""
    if m_x > n0 * n1:
        raise ValueError("mehr Querkanten als mögliche Paare")
    gesehen = set()
    while len(gesehen) < m_x:
        gesehen.add((rng.below(n0), n0 + rng.below(n1)))
    return sorted(gesehen)


def netz_mit_gradfolge(rng, grade, versatz: int) -> list:
    """Einfacher Graph mit vorgegebener Gradfolge: Stummel mischen und paaren, Schleifen und Doppelkanten durch Kantentausch auflösen."""
    stummel = []
    for i, d in enumerate(grade):
        stummel += [versatz + i] * d
    if len(stummel) % 2:
        raise ValueError("Gradsumme muss gerade sein")
    rng.shuffle(stummel)
    gut, gesehen, schlecht = [], set(), []
    for j in range(0, len(stummel), 2):
        u, v = stummel[j], stummel[j + 1]
        if u == v or kante(u, v) in gesehen:
            schlecht.append((u, v))
        else:
            gesehen.add(kante(u, v))
            gut.append(kante(u, v))
    versuche = 0
    while schlecht:
        versuche += 1
        if versuche > 100_000:
            raise RuntimeError("Gradfolge ließ sich nicht verdrahten")
        u, v = schlecht[-1]
        k = rng.below(len(gut))
        x, y = gut[k]
        if rng.below(2):
            x, y = y, x
        # (u, v) und (x, y) durch (u, x) und (v, y) ersetzen
        if u == x or v == y or kante(u, x) in gesehen or kante(v, y) in gesehen or kante(u, x) == kante(v, y):
            continue
        gesehen.remove(kante(x, y))
        gesehen.add(kante(u, x))
        gesehen.add(kante(v, y))
        gut[k] = kante(u, x)
        gut.append(kante(v, y))
        schlecht.pop()
    return gut


def kanten_streuend(rng, n0: int, n1: int, m_x: int) -> list:
    return zufaellige_innenkanten(rng, n0, 0) + zufaellige_innenkanten(rng, n1, n0) + zufaellige_querkanten(rng, n0, n1, m_x)


def grad_gleich(n_halle: int, m_x: int) -> int:
    """Gesamtgrad D der Bauart „gleich“: 9, bei einer Querkante je Platz 10."""
    return INNENGRAD + 1 if m_x == n_halle else INNENGRAD


def kanten_gleich(rng, n_halle: int, m_x: int) -> list:
    D = grad_gleich(n_halle, m_x)
    if (n_halle * D - m_x) % 2:
        raise ValueError("Gradsumme je Halle wäre ungerade")
    links, rechts = list(range(n_halle)), list(range(n_halle))
    rng.shuffle(links)
    rng.shuffle(rechts)
    links, rechts = links[:m_x], rechts[:m_x]
    kanten = [(u, n_halle + v) for u, v in zip(links, rechts)]
    for versatz, gewaehlt in ((0, set(links)), (n_halle, set(rechts))):
        grade = [D - (1 if i in gewaehlt else 0) for i in range(n_halle)]
        kanten += netz_mit_gradfolge(rng, grade, versatz)
    return kanten


@dataclass(frozen=True)
class Hallennetz:
    A: sp.csr_matrix       # symmetrische Adjazenz der größten Komponente
    halle: np.ndarray      # 0 oder 1 je Knoten
    kanten: tuple          # Paare (u, v), u < v, in der neuen Nummerierung
    neu_gezogen: int       # so oft musste neu gezogen werden


def adjazenz_aus_kanten(n: int, kanten) -> sp.csr_matrix:
    e = np.asarray(kanten, dtype=np.int64)
    A = sp.csr_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n))
    if A.nnz != 2 * len(e) or A.diagonal().sum() != 0:
        raise ValueError("Doppelkante oder Schleife")
    return A


def groesste_komponente(n0: int, n1: int, kanten):
    """(Knoten der größten Komponente, Adjazenz darauf, Halle je Knoten, Kanten darin)."""
    A = adjazenz_aus_kanten(n0 + n1, kanten)
    _, marke = connected_components(A, directed=False)
    behalten = np.flatnonzero(marke == np.bincount(marke).argmax())
    neu = -np.ones(n0 + n1, dtype=np.int64)
    neu[behalten] = np.arange(len(behalten))
    halle = (behalten >= n0).astype(np.int64)
    innen = tuple(sorted((int(neu[u]), int(neu[v])) for u, v in kanten if neu[u] >= 0 and neu[v] >= 0))
    return behalten, A[behalten][:, behalten].tocsr(), halle, innen


def baue(rng, bauart: str, n0: int, n1: int, m_x: int, versuche: int = 100) -> Hallennetz:
    """Ein Netz der Bauart; neu ziehen, falls eine Halle nicht zu mindestens 90 % in der größten Komponente liegt."""
    for versuch in range(versuche):
        if bauart == "streuend":
            kanten = kanten_streuend(rng, n0, n1, m_x)
        elif bauart == "gleich":
            if n0 != n1:
                raise ValueError("die Bauart „gleich“ braucht gleich große Hallen")
            kanten = kanten_gleich(rng, n0, m_x)
        else:
            raise ValueError(bauart)
        _, A, halle, innen = groesste_komponente(n0, n1, kanten)
        if np.sum(halle == 0) >= MINDESTANTEIL * n0 and np.sum(halle == 1) >= MINDESTANTEIL * n1:
            return Hallennetz(A, halle, innen, versuch)
    raise RuntimeError("kein Netz mit beiden Hallen in der größten Komponente gefunden")


def querkanten_zahl(stufe: str, a: int) -> int:
    """Zahl der Querkanten bei a² Plätzen je Halle: „1“, „a“, „viertel“ (etwa ein Viertel der Plätze je Halle, gerade) oder „N“ (eine je Platz)."""
    n_halle = a * a
    werte = {"1": 1, "a": a, "viertel": 2 * round(n_halle / 8), "N": n_halle}
    return werte[stufe]


def ungleich_groessen(a: int) -> tuple:
    """Hallengrößen 80/20 bei zusammen 2a² Plätzen: (große Halle, kleine Halle)."""
    klein = int(round(0.4 * a * a))
    return 2 * a * a - klein, klein


def netz_objekt(hn: Hallennetz, name: str, n0: int, n1: int) -> N.Netz:
    """`Netz` für die Karte: jede Halle als Rechteckraster, Plätze zeilenweise nach ihrer Nummer (die Lage hat keine Bedeutung)."""
    pos, namen = [], []
    breiten = []
    for h, groesse in enumerate((n0, n1)):
        anzahl = int(np.sum(hn.halle == h))
        spalten = int(np.ceil(np.sqrt(anzahl)))
        breiten.append(spalten)
    versatz = [0.0, breiten[0] + max(3.0, 0.15 * breiten[0])]
    zaehler = [0, 0]
    for i in range(len(hn.halle)):
        h = int(hn.halle[i])
        z, s = divmod(zaehler[h], breiten[h])
        pos.append((float(versatz[h] + s), float(breiten[0] - 1 - z)))
        namen.append(f"{'L' if h == 0 else 'R'}{zaehler[h]}")
        zaehler[h] += 1
    return N.Netz(name, len(hn.halle), hn.kanten, tuple(namen), tuple(pos))
