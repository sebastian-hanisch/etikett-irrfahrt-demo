"""Die Gegner der Schwellen-Regeln (ohne Streamlit): label spreading, nächstes Etikett, Spektralschnitt; dazu für den Kasten Poisson learning und personalisiertes
PageRank je Etikett.

Alle Vorhersagen sind wie in `etk_harmonisch` je Knoten der Anteil für Klasse A (1, 0 oder ½). `etiketten` sind die Etikettplätze, `y` ihre Werte (1 = A, 0 = B)."""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import eigsh, splu

import etk_harmonisch as H

ALPHAS = (0.5, 0.9, 0.99, 0.999, 0.9999, 0.99999, 0.999999)
DICHT_BIS = 300          # bis zu dieser Knotenzahl rechnet der Spektralschnitt mit dem dichten Eigenlöser
NULL_VORZEICHEN = 1e-9


def normierte_adjazenz(A) -> sp.csr_matrix:
    """S = D^(−1/2) A D^(−1/2)."""
    A = H.als_sparse(A)
    grad = np.asarray(A.sum(axis=1)).ravel()
    w = sp.diags(1.0 / np.sqrt(grad))
    return (w @ A @ w).tocsr()


def spreading_zerlegung(A, alpha: float):
    """LU-Zerlegung von I − αS (einmal je Netz und α)."""
    S = normierte_adjazenz(A)
    return splu((sp.identity(S.shape[0], format="csc") - alpha * S).tocsc())


def spreading_werte(zerlegung, n: int, etiketten, y) -> np.ndarray:
    """F = (I − αS)^(−1) Y (label spreading, Zhou u. a. 2003, ohne den Faktor 1 − α): zwei Spalten, A und B."""
    etiketten, y = np.asarray(etiketten), np.asarray(y)
    Y = np.zeros((n, 2))
    Y[etiketten[y == 1], 0] = 1.0
    Y[etiketten[y == 0], 1] = 1.0
    return zerlegung.solve(Y)


def spreading_roh(F) -> np.ndarray:
    """Die größere Spalte gewinnt."""
    A, B = F[:, 0], F[:, 1]
    return (A > B).astype(float) + 0.5 * (A == B)


def spreading_normiert(F, maske, q: float = 0.5) -> np.ndarray:
    """Dieselbe Massennormierung wie bei CMN: Klasse A, wenn q·F_A/Σ F_A > (1−q)·F_B/Σ F_B (q = ½ unterstellt gleiche Anteile)."""
    A, B = F[:, 0], F[:, 1]
    links = q * A / A[maske].sum()
    rechts = (1 - q) * B / B[maske].sum()
    return (links > rechts).astype(float) + 0.5 * (links == rechts)


def spreading_anteilsschwelle(F, maske, q: float) -> np.ndarray:
    """Die obersten q der Plätze nach dem normierten Unterschied (F_A/ΣF_A − F_B/ΣF_B) / (Summe der beiden)."""
    na = F[:, 0] / F[maske, 0].sum()
    nb = F[:, 1] / F[maske, 1].sum()
    return H.anteil_wahl((na - nb) / (na + nb), maske, q)


def spreading_score(F, maske) -> np.ndarray:
    na = F[:, 0] / F[maske, 0].sum()
    nb = F[:, 1] / F[maske, 1].sum()
    return (na - nb) / (na + nb)


def naechstes_etikett(A, etiketten, y) -> np.ndarray:
    """Jeder Platz bekommt die Klasse des Etiketts mit den wenigsten Schritten; gleich weit zählt halb."""
    A = H.als_sparse(A)
    etiketten, y = np.asarray(etiketten), np.asarray(y)
    ha = dijkstra(A, directed=False, unweighted=True, indices=etiketten[y == 1], min_only=True)
    hb = dijkstra(A, directed=False, unweighted=True, indices=etiketten[y == 0], min_only=True)
    return np.where(ha < hb, 1.0, np.where(ha > hb, 0.0, 0.5))


def zweiter_vektor(A) -> np.ndarray:
    """D^(−1/2) mal Eigenvektor zum zweitgrößten Eigenwert von S (der Fiedler-Vektor der normierten Laplace-Matrix). Vorzeichen beliebig."""
    A = H.als_sparse(A)
    n = A.shape[0]
    grad = np.asarray(A.sum(axis=1)).ravel()
    S = normierte_adjazenz(A)
    if n <= DICHT_BIS:
        werte, vektoren = np.linalg.eigh(S.toarray())
        v = vektoren[:, -2]
    else:
        v0 = np.sin(np.arange(n) * 0.7 + 0.2)             # fester Startvektor: gleiche Rechnung bei gleichem Netz
        werte, vektoren = eigsh(S, k=2, which="LA", v0=v0, tol=1e-10)
        v = vektoren[:, np.argsort(-werte)[1]]
    return v / np.sqrt(grad)


def spektralschnitt(vektor, etiketten, y) -> np.ndarray:
    """Zwei Gruppen nach dem Vorzeichen; die Etiketten benennen die Gruppen nur (Mehrheit der Vorzeichen). Steht es unentschieden, zählt alles halb."""
    etiketten, y = np.asarray(etiketten), np.asarray(y)
    seite = np.where(np.abs(vektor) <= NULL_VORZEICHEN, 0.0, np.sign(vektor))
    stimmen = float(np.sum(np.where(y == 1, 1.0, -1.0) * seite[etiketten]))
    if stimmen == 0:
        return np.full(len(vektor), 0.5)
    return np.where(seite == 0, 0.5, np.where(seite == np.sign(stimmen), 1.0, 0.0))


# ----------------------------------------------------------------------------------------------------------------------------------
# Kasten „Drei Verfahren, eine Rangfolge“ (nur je ein Etikett)
# ----------------------------------------------------------------------------------------------------------------------------------

def poisson_u(A, ea: int, eb: int) -> np.ndarray:
    """Poisson learning für je ein Etikett: L u = (e_A − e_B)/2 mit Σ d_i u_i = 0 (Klasse A, wo u > 0). Gelöst mit dem geerdeten Laplace."""
    A = H.als_sparse(A)
    n = A.shape[0]
    grad = np.asarray(A.sum(axis=1)).ravel()
    L = (sp.diags(grad) - A).tocsr()
    b = np.zeros(n)
    b[ea] += 0.5
    b[eb] -= 0.5
    u = np.zeros(n)
    rest = np.arange(1, n)
    u[rest] = splu(L[rest][:, rest].tocsc()).solve(b[rest])
    return u - float(grad @ u) / float(grad.sum())


def pagerank(A, start: int, sprung: float) -> np.ndarray:
    """Personalisiertes PageRank: Aufenthaltsverteilung einer Irrfahrt, die in jedem Schritt mit Wahrscheinlichkeit `sprung` zum Start zurückspringt."""
    A = H.als_sparse(A)
    n = A.shape[0]
    grad = np.asarray(A.sum(axis=1)).ravel()
    M = (A @ sp.diags(1.0 / grad)).tocsc()                  # spaltenstochastisch: von x gleich wahrscheinlich zu einem Nachbarn
    e = np.zeros(n)
    e[start] = 1.0
    return sprung * splu((sp.identity(n, format="csc") - (1 - sprung) * M).tocsc()).solve(e)
