"""Gegner und Kasten an Mini-Fällen: label spreading, nächstes Etikett, Spektralschnitt, Poisson learning, PageRank je Etikett, Friedkin–Johnsen."""

from fractions import Fraction as Fr

import numpy as np
import pytest

import etk_harmonisch as H
import etk_netze as N
import etk_verfahren as V
import etk_zufallshallen as Z
from etk_rng import SplitMix64

THREE = N.hand_netz(N.DREI_TUEREN)
A3 = Z.adjazenz_aus_kanten(6, THREE.kanten)
HALLE = np.array([0, 0, 0, 1, 1, 1])
FREI = np.array([False, True, True, True, True, False])
ETIK = np.array([0, 5])
Y = np.array([1.0, 0.0])


def test_naechstes_etikett_drei_von_vier():
    p = V.naechstes_etikett(A3, ETIK, Y)
    # Plätze 3 und 4 liegen von beiden Etiketten gleich weit: sie zählen halb
    assert list(p[[3, 4]]) == [0.5, 0.5] and list(p[[1, 2]]) == [1.0, 1.0]
    assert H.anteil_richtig(p, HALLE, FREI) == pytest.approx(3 / 4)


def test_spektralschnitt_vier_von_vier_und_potenzverfahren():
    v = V.zweiter_vektor(A3)
    p = V.spektralschnitt(v, ETIK, Y)
    assert H.anteil_richtig(p, HALLE, FREI) == 1.0
    # zweiter Weg ohne Eigenlöser: Potenzverfahren auf (S + I)/2, den obersten Eigenvektor Wurzel(d) herausprojiziert
    d = N.grade(THREE).astype(float)
    S = np.diag(d**-0.5) @ N.adjazenz(THREE) @ np.diag(d**-0.5)
    oben = np.sqrt(d) / np.linalg.norm(np.sqrt(d))
    w = np.arange(1.0, 7.0)
    for _ in range(3000):
        w = (S @ w + w) / 2
        w -= oben * (oben @ w)
        w /= np.linalg.norm(w)
    assert np.array_equal(np.sign(w) * np.sign(w[0]), np.sign(v) * np.sign(v[0]))


def test_spektralschnitt_gleiches_vorzeichen_zaehlt_halb():
    v = np.array([0.5, 0.4, 0.3, -0.2, -0.3, -0.4])
    assert (V.spektralschnitt(v, np.array([0, 1]), Y) == 0.5).all()                          # beide Etiketten auf derselben Seite
    assert list(V.spektralschnitt(v, np.array([0, 5]), Y)) == [1, 1, 1, 0, 0, 0]
    assert list(V.spektralschnitt(v, np.array([5, 0]), Y)) == [0, 0, 0, 1, 1, 1]
    nahe_null = np.array([0.5, 1e-12, 0.3, -0.2, -0.3, -0.4])
    assert V.spektralschnitt(nahe_null, np.array([0, 5]), Y)[1] == 0.5


def test_spektralschnitt_grosses_netz_gegen_dichten_loeser():
    hn = Z.baue(SplitMix64(3), "streuend", 200, 200, 40)
    v = V.zweiter_vektor(hn.A)                                                               # n > DICHT_BIS: eigsh
    d = np.asarray(hn.A.sum(axis=1)).ravel()
    S = np.diag(d**-0.5) @ hn.A.toarray() @ np.diag(d**-0.5)
    w = np.linalg.eigh(S)[1][:, -2] / np.sqrt(d)
    assert min(np.max(np.abs(v - w)), np.max(np.abs(v + w))) < 1e-6


def test_label_spreading_gegen_dichte_loesung_und_iteration():
    alpha = 0.9
    zerlegung = V.spreading_zerlegung(A3, alpha)
    F = V.spreading_werte(zerlegung, 6, ETIK, Y)
    d = N.grade(THREE).astype(float)
    S = np.diag(d**-0.5) @ N.adjazenz(THREE) @ np.diag(d**-0.5)
    Yv = np.zeros((6, 2))
    Yv[0, 0] = Yv[5, 1] = 1
    assert F == pytest.approx(np.linalg.solve(np.eye(6) - alpha * S, Yv), abs=1e-10)
    X = Yv.copy()
    for _ in range(600):
        X = alpha * S @ X + Yv
    assert F == pytest.approx(X, abs=1e-9)


def test_massennormierung_und_gleichstand():
    F = np.array([[3.0, 1.0], [1.0, 1.0], [1.0, 3.0]])
    maske = np.ones(3, bool)
    assert list(V.spreading_roh(F)) == [1.0, 0.5, 0.0]
    assert list(V.spreading_normiert(F, maske)) == [1.0, 0.5, 0.0]
    # Spaltensummen je 5; mit q = 0,7: (2,1 | 0,3), (0,7 | 0,3), (0,7 | 0,9) – nur die dritte Zeile geht an B. Mit q = 0,9: (0,9 | 0,3) auch dort A.
    assert list(V.spreading_normiert(F, maske, 0.7)) == [1.0, 1.0, 0.0]
    assert list(V.spreading_normiert(F, maske, 0.9)) == [1.0, 1.0, 1.0]
    assert list(V.spreading_anteilsschwelle(F, maske, 2 / 3)) == [1.0, 1.0, 0.0]


def test_poisson_ist_verschobene_harmonische_loesung():
    u = V.poisson_u(A3, 0, 5)
    f = np.array([float(x) for x in H.bruch_werte(N.nachbarn(THREE), {0: 1, 5: 0})])
    grad = N.grade(THREE)
    mittel = Fr(67, 98)
    assert float(grad @ f / grad.sum()) == pytest.approx(float(mittel), rel=1e-12)
    # R_05 hier über den um J/n verschobenen Laplace (eine Zahl; der kombinatorische Weg steht im Orakel-Test)
    n = 6
    L = np.diag(grad) - N.adjazenz(THREE)
    G = np.linalg.inv(L + np.ones((n, n)) / n) - np.ones((n, n)) / n
    R = G[0, 0] + G[5, 5] - 2 * G[0, 5]
    assert u == pytest.approx((f - float(mittel)) * R / 2, abs=1e-12)
    assert np.array_equal(u[FREI] > 0, f[FREI] > float(mittel))
    assert H.anteil_richtig(H.vorhersage(f, float(mittel)), HALLE, FREI) == 1.0
    assert grad @ u == pytest.approx(0, abs=1e-12)


def test_pagerank_je_etikett_gleiche_klassen_wie_poisson():
    pa, pb = V.pagerank(A3, 0, 1e-7), V.pagerank(A3, 5, 1e-7)
    assert pa.sum() == pytest.approx(1) and pb.sum() == pytest.approx(1)
    u = V.poisson_u(A3, 0, 5)
    assert np.array_equal((pa - pb)[FREI] > 0, u[FREI] > 0)
    # großer Sprung: die Verteilung bleibt beim Start
    assert V.pagerank(A3, 0, 0.999)[0] > 0.99


@pytest.mark.parametrize("seed", range(20))
def test_pagerank_ordnet_je_nachbarzahl_wie_f(seed):
    """Auf 20 Zufallsnetzen: die Reihenfolge von (p_A − p_B)/d (Sprungwahrscheinlichkeit 1e-7) ist die von f, wo sich f um mehr als 1e-4 unterscheidet."""
    rng = SplitMix64(8_800 + seed)
    hn = Z.baue(rng, "streuend", 30 + rng.below(30), 30, 3 + rng.below(30))
    grad = np.asarray(hn.A.sum(axis=1)).ravel()
    n = len(grad)
    h0, h1 = np.flatnonzero(hn.halle == 0), np.flatnonzero(hn.halle == 1)
    a, b = int(h0[rng.below(len(h0))]), int(h1[rng.below(len(h1))])
    f = H.werte(hn.A, [a, b], [1.0, 0.0])
    q = (V.pagerank(hn.A, a, 1e-7) - V.pagerank(hn.A, b, 1e-7)) / grad
    frei = [i for i in range(n) if i not in (a, b)]
    for i in frei:
        for j in frei:
            if f[i] - f[j] > 1e-4:
                assert q[i] > q[j]


def test_friedkin_johnsen_ist_dieselbe_loesung():
    """x* = (I − ΛW)⁻¹ (I − Λ) x0 mit Empfänglichkeit 0 an den Etiketten und 1 sonst (Demo „Meinungsbildung“), in Brüchen; Startwerte der freien Plätze ohne Einfluss."""
    nb = N.nachbarn(THREE)
    lam = [0 if x in (0, 5) else 1 for x in range(6)]
    for x0 in ([Fr(1), Fr(3, 10), Fr(7, 10), Fr(1, 5), Fr(9, 10), Fr(0)], [Fr(1), Fr(0), Fr(0), Fr(1), Fr(1), Fr(0)]):
        M = [[Fr(int(i == j)) - (Fr(lam[i], len(nb[i])) if j in nb[i] else 0) for j in range(6)] for i in range(6)]
        xs = H.bruch_loesen(M, [(1 - lam[i]) * x0[i] for i in range(6)])
        assert xs == H.bruch_werte(nb, {0: 1, 5: 0})
