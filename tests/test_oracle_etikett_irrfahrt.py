"""Orakel: f auf unabhängigen Wegen, auf Zufallsnetzen bis 8 Plätze gegen die Demo-Kerne.

* Wälder-Zählung: f(x) = Anteil der Wälder aus zwei Bäumen (u und v getrennt), in denen x bei u hängt (reine Aufzählung, kein Gleichungssystem).
* Trefferzeiten: f(x) = (H(x,v) + H(v,u) − H(x,u)) / (H(u,v) + H(v,u)), H in Brüchen mit eigener Gauß-Elimination.
* Identität mit R: f(x) = ½ + (R_xv − R_xu) / (2 R_uv), R aus Spannbaum- und Zweierwald-Zählungen.
* sklearn `LabelPropagation` mit der Adjazenz als Kern, tol 1e-13 (die Voreinstellung bricht früher ab und ist kein Orakel).
* Das Zählen der gekippten Ziehungen und der Rangfolgen (AUC) gegen eine einfache Schleife."""

from fractions import Fraction
from itertools import combinations

import numpy as np
import pytest

import etk_hand as HA
import etk_harmonisch as H
import etk_messung as M
import etk_netze as N
import etk_zufallshallen as Z
from etk_rng import SplitMix64


def zufallsnetz(seed: int, n_min: int = 3, n_max: int = 8):
    """Zusammenhängendes Netz: zufälliger Baum plus zufällige Zusatzkanten; zwei verschiedene Etikettplätze."""
    rng = SplitMix64(seed)
    n = n_min + rng.below(n_max - n_min + 1)
    kanten = {Z.kante(i, rng.below(i)) for i in range(1, n)}
    for i, j in combinations(range(n), 2):
        if rng.random() < 0.25:
            kanten.add((i, j))
    u = rng.below(n)
    v = (u + 1 + rng.below(n - 1)) % n
    return N.netz("zufall", n, sorted(kanten)), u, v


def waelder(n, kanten, u=None, v=None):
    """Alle Wälder mit n−1 Kanten (Spannbäume) bzw. n−2 Kanten, die u und v trennen; je Wald die Wurzelnummer jedes Knotens."""
    groesse = n - 1 if u is None else n - 2
    for teil in combinations(kanten, groesse):
        eltern = list(range(n))

        def finde(x):
            while eltern[x] != x:
                x = eltern[x]
            return x

        gut = True
        for a, b in teil:
            ra, rb = finde(a), finde(b)
            if ra == rb:
                gut = False
                break
            eltern[ra] = rb
        if gut and (u is None or finde(u) != finde(v)):
            yield [finde(x) for x in range(n)]


def f_ueber_waelder(n, kanten, u, v):
    gesamt, bei_u = 0, [0] * n
    for wurzel in waelder(n, kanten, u, v):
        gesamt += 1
        for x in range(n):
            bei_u[x] += wurzel[x] == wurzel[u]
    return [Fraction(t, gesamt) for t in bei_u]


def widerstaende(n, kanten):
    baeume = sum(1 for _ in waelder(n, kanten))
    return {(a, b): Fraction(0) if a == b else Fraction(sum(1 for _ in waelder(n, kanten, a, b)), baeume) for a in range(n) for b in range(n)}


def _gauss(M, b):
    n = len(M)
    Z_ = [list(M[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        p = next(r for r in range(c, n) if Z_[r][c] != 0)
        Z_[c], Z_[p] = Z_[p], Z_[c]
        for r in range(n):
            if r != c and Z_[r][c] != 0:
                faktor = Z_[r][c] / Z_[c][c]
                Z_[r] = [x - faktor * y for x, y in zip(Z_[r], Z_[c])]
    return [Z_[i][n] / Z_[i][i] for i in range(n)]


def trefferzeiten(nb, ziel):
    frei = [x for x in range(len(nb)) if x != ziel]
    nr = {x: i for i, x in enumerate(frei)}
    M = [[Fraction(0)] * len(frei) for _ in frei]
    for x in frei:
        M[nr[x]][nr[x]] = Fraction(1)
        for w in nb[x]:
            if w != ziel:
                M[nr[x]][nr[w]] -= Fraction(1, len(nb[x]))
    sol = _gauss(M, [Fraction(1)] * len(frei))
    return [Fraction(0) if x == ziel else sol[nr[x]] for x in range(len(nb))]


@pytest.mark.parametrize("seed", range(40))
def test_waelder_und_trefferzeiten_gegen_beide_kerne(seed):
    g, u, v = zufallsnetz(1000 + seed)
    nb = N.nachbarn(g)
    exakt = H.bruch_werte(nb, {u: 1, v: 0})
    assert exakt == f_ueber_waelder(g.n, g.kanten, u, v)
    Hv, Hu = trefferzeiten(nb, v), trefferzeiten(nb, u)
    C = Hv[u] + Hu[v]
    assert exakt == [(Hv[x] + Hu[v] - Hu[x]) / C for x in range(g.n)]
    A = Z.adjazenz_aus_kanten(g.n, g.kanten)
    soll = np.array([float(x) for x in exakt])
    for verfahren in ("lu", "cg"):
        assert H.werte(A, [u, v], [1.0, 0.0], verfahren) == pytest.approx(soll, abs=1e-9)


@pytest.mark.parametrize("seed", range(12))
def test_identitaet_mit_widerstand_aus_waldzaehlung(seed):
    g, u, v = zufallsnetz(2000 + seed, 3, 7)
    R = widerstaende(g.n, g.kanten)
    soll = [Fraction(1, 2) + (R[(x, v)] - R[(x, u)]) / (2 * R[(u, v)]) for x in range(g.n)]
    assert H.bruch_werte(N.nachbarn(g), {u: 1, v: 0}) == soll


@pytest.mark.parametrize("seed", range(10))
def test_sklearn_label_propagation_als_zweiter_loeser(seed):
    ss = pytest.importorskip("sklearn.semi_supervised")
    hn = Z.baue(SplitMix64(3000 + seed), "streuend", 40, 40, 6 + seed)
    n = len(hn.halle)
    A = hn.A.toarray()
    rng = SplitMix64(4000 + seed)
    etiketten = [int(np.flatnonzero(hn.halle == 0)[rng.below(int((hn.halle == 0).sum()))]), int(np.flatnonzero(hn.halle == 1)[rng.below(int((hn.halle == 1).sum()))])]
    ziel = -np.ones(n, dtype=int)
    ziel[etiketten[0]], ziel[etiketten[1]] = 1, 0
    X = np.arange(n).reshape(-1, 1).astype(float)

    def kern(a, b):
        return A[np.ix_(a[:, 0].astype(int), b[:, 0].astype(int))]

    modell = ss.LabelPropagation(kernel=kern, tol=1e-13, max_iter=1_000_000).fit(X, ziel)
    verteilung = modell.label_distributions_
    spalte_a = list(modell.classes_).index(1)
    anteil = verteilung[:, spalte_a] / verteilung.sum(axis=1)
    assert anteil == pytest.approx(H.werte(hn.A, etiketten, [1.0, 0.0]), abs=1e-6)


@pytest.mark.parametrize("seed", range(20))
def test_mehrere_etiketten_gegen_dichte_loesung(seed):
    hn = Z.baue(SplitMix64(5000 + seed), "streuend", 30, 25, 4 + seed % 7)
    n = len(hn.halle)
    rng = SplitMix64(6000 + seed)
    etiketten = []
    while len(etiketten) < 6:
        k = rng.below(n)
        if k not in etiketten:
            etiketten.append(k)
    y = [float(rng.below(2)) for _ in etiketten]
    L = np.diag(np.asarray(hn.A.sum(axis=1)).ravel()) - hn.A.toarray()
    frei = [i for i in range(n) if i not in etiketten]
    soll = np.zeros(n)
    soll[etiketten] = y
    soll[frei] = np.linalg.solve(L[np.ix_(frei, frei)], -L[np.ix_(frei, etiketten)] @ y)
    for verfahren in ("lu", "cg"):
        assert H.werte(hn.A, etiketten, y, verfahren) == pytest.approx(soll, abs=1e-9)


def _falsch(f, frei, tau):
    """Freie Plätze strikt auf der falschen Seite: Halle {0, 1, 2} gehört zu Werten über der Schwelle."""
    return sum(1 for x in frei if f[x] != tau and (f[x] > tau) != (x < 3))


@pytest.mark.parametrize("k", [1, 2, 3])
def test_handzaehlung_aller_tuerwahlen_ueber_waelder(k):
    """Experiment 5 noch einmal, f nur aus der Wälder-Zählung (kein Gleichungssystem)."""
    halb_falsch = halb_mit_offen = mittel_falsch = mittel_offen = faelle = 0
    for tueren in N.alle_tuerwahlen(k):
        g = N.hand_netz(tueren)
        for a in N.HAND_A:
            for b in N.HAND_B:
                f = f_ueber_waelder(6, g.kanten, a, b)
                frei = [x for x in range(6) if x not in (a, b)]
                mittel = sum(f[x] for x in frei) / 4
                halb, offen_halb = _falsch(f, frei, Fraction(1, 2)), sum(f[x] == Fraction(1, 2) for x in frei)
                halb_falsch += halb > 0
                halb_mit_offen += halb + offen_halb > 0
                mittel_falsch += _falsch(f, frei, mittel) > 0
                mittel_offen += any(f[x] == mittel for x in frei)
                faelle += 1
    z = HA.zaehlung(k)
    assert (faelle, halb_falsch, halb_mit_offen, mittel_falsch, mittel_offen) == (
        z["faelle"], z["halb_falsch"], z["halb_falsch_oder_offen"], z["mittel_falsch"], z["mittel_offen"])


def test_messzelle_gegen_dichte_rechnung():
    """Gekippt-Zählung und Richtung einer kleinen Messzelle: eigene Schleife mit dichtem Löser gegen `kipp_zelle`."""
    netze = 4
    einseitig = mehr = weniger = 0
    for i in range(netze):
        hn = M.zell_netz("streuend", 10, "viertel", i)
        A = hn.A.toarray()
        grad = A.sum(1)
        L = np.diag(grad) - A
        rng = SplitMix64(M.SEED_ZIEHUNG + 1000 * M.zell_nummer("streuend", 10, "viertel") + i)
        n = len(grad)
        h0 = [x for x in range(n) if hn.halle[x] == 0]
        h1 = [x for x in range(n) if hn.halle[x] == 1]
        for _ in range(M.ZIEHUNGEN_JE_NETZ):
            s = h0[rng.below(len(h0))]
            t = h1[rng.below(len(h1))]
            frei = [x for x in range(n) if x not in (s, t)]
            f = np.zeros(n)
            f[s] = 1.0
            f[frei] = np.linalg.solve(L[np.ix_(frei, frei)], A[frei, s])
            oben = sum(f[x] > 0.5 + 1e-12 for x in frei)
            unten = sum(f[x] < 0.5 - 1e-12 for x in frei)
            if max(oben, unten) >= 0.9 * len(frei) - 1e-9:
                einseitig += 1
                zu_a = oben > unten
                if grad[s] != grad[t]:
                    if zu_a == (grad[s] > grad[t]):
                        mehr += 1
                    else:
                        weniger += 1
    z = M.kipp_zelle("streuend", 10, "viertel", netze=netze, gezielt=False)["alle"]
    assert (einseitig, mehr, weniger) == (z["einseitig"], z["zu_mehr_nachbarn"], z["zu_weniger_nachbarn"])
    assert einseitig > 0                                                                       # sonst prüfte der Vergleich nichts


def _auc_schleife(f, halle, maske):
    paare = [(f[i], f[j]) for i in range(len(f)) for j in range(len(f)) if maske[i] and maske[j] and halle[i] == 0 and halle[j] == 1]
    return sum(1.0 if a > b else (0.5 if a == b else 0.0) for a, b in paare) / len(paare)


@pytest.mark.parametrize("seed", range(20))
def test_kennzahlen_gegen_schleifen(seed):
    rng = SplitMix64(7000 + seed)
    n = 5 + rng.below(25)
    f = np.array([rng.below(6) / 5 for _ in range(n)])                                        # viele Gleichstände
    halle = np.array([i % 2 for i in range(n)])
    maske = np.array([rng.random() > 0.2 for _ in range(n)])
    maske[:2] = True
    assert H.auc(f, halle, maske) == pytest.approx(_auc_schleife(f, halle, maske))
    fu = [f[i] for i in range(n) if maske[i]]
    oben = sum(x > 0.5 + 1e-12 for x in fu) / len(fu)
    unten = sum(x < 0.5 - 1e-12 for x in fu) / len(fu)
    kippt, klasse = H.einseitig(f, maske)
    assert kippt == (max(oben, unten) >= 0.9)
    if kippt:
        assert klasse == ("A" if oben >= unten else "B")
    p = H.vorhersage(f, 0.5)
    richtig = [(p[i] if halle[i] == 0 else 1 - p[i]) for i in range(n) if maske[i]]
    assert H.anteil_richtig(p, halle, maske) == pytest.approx(sum(richtig) / len(richtig))
