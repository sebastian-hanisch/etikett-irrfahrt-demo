"""Harmonische Werte f und die Schwellen, mit denen aus f zwei Klassen werden (ohne Streamlit).

Klasse A (Etikett mit Wert 1) gehört zur linken Halle (Halle 0), Klasse B (Wert 0) zur rechten Halle (Halle 1). `maske` bezeichnet immer die unbeschrifteten Knoten.
Eine Vorhersage ist je Knoten der Anteil für A: 1, 0 oder ½ (liegt genau auf der Schwelle, zählt halb)."""

from fractions import Fraction

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, cg, splu

LU_BIS = 300
CG_TOL = 1e-13
TOL = 1e-12
EINSEITIG = 0.9        # „einseitig“: mindestens dieser Anteil der unbeschrifteten Plätze bekommt dieselbe Klasse


def als_sparse(A) -> sp.csr_matrix:
    return sp.csr_matrix(A, dtype=float)


def loese_freie(L_uu, rechts, verfahren: str) -> np.ndarray:
    """Das Gleichungssystem der freien Plätze: „lu“ (dünn besetzte LU-Zerlegung) oder „cg“ (konjugierte Gradienten mit Diagonalvorkonditionierung, für große Netze)."""
    if verfahren == "lu":
        try:
            return splu(L_uu.tocsc()).solve(rechts)
        except RuntimeError as fehler:                      # singuläre Matrix: eine Komponente ohne Etikett hat kein f
            raise ValueError("eine Zusammenhangskomponente hat kein Etikett") from fehler
    if verfahren == "cg":
        diagonale = L_uu.diagonal()
        if np.any(diagonale <= 0):
            raise ValueError("eine Zusammenhangskomponente hat kein Etikett")
        vor = LinearOperator(L_uu.shape, matvec=lambda x: x / diagonale)
        loesung, info = cg(L_uu, rechts, rtol=CG_TOL, atol=0.0, maxiter=20_000, M=vor)
        if info != 0:
            raise ValueError("konjugierte Gradienten ohne Konvergenz")
        return loesung
    raise ValueError(verfahren)


def werte(A, etiketten, y, verfahren: str = "auto") -> np.ndarray:
    """f mit f = y an den Etikettplätzen und an jedem anderen Platz dem Mittel der Nachbarn (L_UU f_U = −L_UE y).

    „auto“ nimmt bis LU_BIS Knoten die LU-Zerlegung, darüber konjugierte Gradienten (bei zufällig verdrahteten Netzen füllt sich die LU-Zerlegung stark)."""
    A = als_sparse(A)
    n = A.shape[0]
    etiketten = np.asarray(etiketten, dtype=np.int64)
    y = np.asarray(y, dtype=float)
    if len(set(etiketten.tolist())) != len(etiketten):
        raise ValueError("jeder Platz höchstens ein Etikett")
    anzahl, marke = connected_components(A, directed=False)
    if len(set(marke[etiketten].tolist())) < anzahl:
        raise ValueError("eine Zusammenhangskomponente hat kein Etikett")
    grad = np.asarray(A.sum(axis=1)).ravel()
    L = (sp.diags(grad) - A).tocsr()
    frei = np.ones(n, dtype=bool)
    frei[etiketten] = False
    U = np.flatnonzero(frei)
    f = np.zeros(n)
    f[etiketten] = y
    if len(U):
        rechts = -(L[U][:, etiketten] @ y)
        art = ("lu" if n <= LU_BIS else "cg") if verfahren == "auto" else verfahren
        f[U] = loese_freie(L[U][:, U], rechts, art)
        if not np.all(np.isfinite(f[U])):
            raise ValueError("eine Zusammenhangskomponente hat kein Etikett")
    return f


def bruch_loesen(M, b) -> list:
    """Gauß-Elimination in Brüchen (kleine Systeme)."""
    n = len(M)
    Z = [[Fraction(x) for x in M[i]] + [Fraction(b[i])] for i in range(n)]
    for c in range(n):
        p = next((r for r in range(c, n) if Z[r][c] != 0), None)
        if p is None:
            raise ValueError("eine Zusammenhangskomponente hat kein Etikett")
        Z[c], Z[p] = Z[p], Z[c]
        Z[c] = [v / Z[c][c] for v in Z[c]]
        for r in range(n):
            if r != c and Z[r][c] != 0:
                faktor = Z[r][c]
                Z[r] = [x - faktor * y for x, y in zip(Z[r], Z[c])]
    return [Z[i][n] for i in range(n)]


def bruch_werte(nachbarlisten, fest: dict) -> list:
    """Exakte Werte in Brüchen für kleine Netze (`fest`: Knoten → Wert, etwa {u: 1, v: 0})."""
    n = len(nachbarlisten)
    frei = [x for x in range(n) if x not in fest]
    nummer = {x: i for i, x in enumerate(frei)}
    M = [[Fraction(0)] * len(frei) for _ in frei]
    b = [Fraction(0)] * len(frei)
    for x in frei:
        i = nummer[x]
        M[i][i] = Fraction(len(nachbarlisten[x]))
        for y in nachbarlisten[x]:
            if y in fest:
                b[i] += fest[y]
            else:
                M[i][nummer[y]] -= 1
    loesung = bruch_loesen(M, b) if frei else []
    f = [None] * n
    for x, wert in fest.items():
        f[x] = Fraction(wert)
    for x in frei:
        f[x] = loesung[nummer[x]]
    return f


# ----------------------------------------------------------------------------------------------------------------------------------
# Schwellen und Kennzahlen
# ----------------------------------------------------------------------------------------------------------------------------------

def vorhersage(f, tau: float, tol: float = TOL) -> np.ndarray:
    """Anteil für Klasse A je Knoten: 1 über der Schwelle, 0 darunter, ½ auf ihr (Toleranz 1e-12)."""
    f = np.asarray(f, dtype=float)
    return np.where(f > tau + tol, 1.0, np.where(f < tau - tol, 0.0, 0.5))


def schwelle_mittel(f, maske) -> float:
    """Schwelle am Mittel der Werte aller unbeschrifteten Plätze (bei zwei Klassen dasselbe wie class mass normalization mit q = ½)."""
    return float(np.mean(np.asarray(f)[maske]))


def schwelle_cmn(mittel: float, q: float) -> float:
    """Schwelle, die der class mass normalization (Zhu u. a. 2003) mit dem Anteil q der Klasse A entspricht: Klasse A genau dann, wenn
    q·f/Σf > (1−q)·(1−f)/Σ(1−f)."""
    if not 0 < q < 1:
        raise ValueError("Anteil q zwischen 0 und 1")
    return (1 - q) * mittel / (q * (1 - mittel) + (1 - q) * mittel)


def cmn_regel(f, maske, q: float) -> np.ndarray:
    """Die CMN-Regel direkt (nicht über die Schwelle): Vorhersage je Knoten."""
    f = np.asarray(f, dtype=float)
    links = q * f / f[maske].sum()
    rechts = (1 - q) * (1 - f) / (1 - f[maske]).sum()
    return np.where(links > rechts, 1.0, np.where(links < rechts, 0.0, 0.5))


def anteil_wahl(score, maske, anteil: float, tol: float = TOL) -> np.ndarray:
    """Die höchsten `anteil`·(Zahl der unbeschrifteten Plätze) Werte bekommen Klasse A. Gleiche Werte an der Grenze teilen sich die restlichen Plätze anteilig
    (damit hängt das Ergebnis nicht an der Nummerierung)."""
    score = np.asarray(score, dtype=float)
    U = np.flatnonzero(maske)
    k = int(round(anteil * len(U)))
    p = np.zeros(len(score))
    if k <= 0:
        return p
    reihe = np.sort(score[U])[::-1]
    grenze = reihe[min(k, len(U)) - 1]
    darueber = U[score[U] > grenze + tol]
    gleich = U[np.abs(score[U] - grenze) <= tol]
    p[darueber] = 1.0
    p[gleich] = (min(k, len(U)) - len(darueber)) / len(gleich)
    return p


def anteil_richtig(p, halle, maske) -> float:
    """Anteil richtiger unbeschrifteter Plätze; `p` ist der Anteil für Klasse A (Halle 0). Gleichstand zählt halb."""
    p = np.asarray(p, dtype=float)
    return float(np.mean(np.where(np.asarray(halle)[maske] == 0, p[maske], 1.0 - p[maske])))


def je_klasse_richtig(p, halle, maske) -> tuple:
    """Trefferanteil je Klasse (A, B); None, wenn eine Klasse unter den unbeschrifteten Plätzen fehlt."""
    halle = np.asarray(halle)
    ergebnis = []
    for h in (0, 1):
        teil = maske & (halle == h)
        ergebnis.append(anteil_richtig(p, halle, teil) if teil.any() else None)
    return tuple(ergebnis)


def anteil_an_a(p, maske) -> float:
    return float(np.mean(np.asarray(p)[maske]))


def einseitig(f, maske, tau: float = 0.5, tol: float = TOL) -> tuple:
    """(einseitig?, Klasse 'A' / 'B' / None): mindestens 90 % der unbeschrifteten Plätze strikt auf derselben Seite der Schwelle."""
    fu = np.asarray(f)[maske]
    oben = float(np.mean(fu > tau + tol))
    unten = float(np.mean(fu < tau - tol))
    if max(oben, unten) < EINSEITIG:
        return False, None
    return True, "A" if oben >= unten else "B"


def spanne(f, maske) -> float:
    """95-%-Quantil minus 5-%-Quantil der Werte an den unbeschrifteten Plätzen."""
    fu = np.asarray(f)[maske]
    return float(np.quantile(fu, 0.95) - np.quantile(fu, 0.05))


def auc(f, halle, maske) -> float:
    """Anteil der Paare (Platz aus Halle A, Platz aus Halle B), die f richtig ordnet (Gleichstand halb); Fläche unter der ROC-Kurve."""
    fu = np.asarray(f, dtype=float)[maske]
    hu = np.asarray(halle)[maske]
    a, b = fu[hu == 0], np.sort(fu[hu == 1])
    if not len(a) or not len(b):
        return float("nan")
    unter = np.searchsorted(b, a, side="left")
    bis = np.searchsorted(b, a, side="right")
    return float((unter + 0.5 * (bis - unter)).sum() / (len(a) * len(b)))
