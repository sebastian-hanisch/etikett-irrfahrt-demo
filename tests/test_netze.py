"""Netze: Handnetze mit ihren Türen, Gitterhallen mit der Türfamilie und die zwei Bauarten der Zufallshallen (Zählungen von Hand)."""

import math

import numpy as np
import pytest

import etk_netze as N
import etk_zufallshallen as Z
from etk_rng import SplitMix64


def test_handnetze_grade_und_tueren():
    assert list(N.grade(N.hand_netz(N.EINE_TUER))) == [2, 2, 3, 3, 2, 2]
    assert list(N.grade(N.hand_netz(N.ZWEI_TUEREN))) == [3, 2, 3, 3, 2, 3]
    assert list(N.grade(N.hand_netz(N.DREI_TUEREN))) == [4, 3, 2, 4, 3, 2]
    assert (2, 3) not in N.hand_netz(N.DREI_TUEREN).kanten


def test_schluessel_und_alle_tuerwahlen():
    assert N.tuer_schluessel(N.DREI_TUEREN) == "03-04-13"
    assert N.tueren_aus_schluessel("05-23") == ((0, 5), (2, 3))
    assert [len(N.alle_tuerwahlen(k)) for k in (1, 2, 3)] == [9, 36, 84]
    schluessel = N.alle_schluessel()
    assert len(schluessel) == len(set(schluessel)) == 129
    assert schluessel[:3] == ("23", "05-23", "03-04-13")
    with pytest.raises(ValueError):
        N.hand_netz(((0, 1),))                      # keine Kante zwischen den Dreiecken
    with pytest.raises(ValueError):
        N.hand_netz(((2, 3), (2, 3)))


def test_tuerfamilie_zeilen_nach_formel():
    for a in range(2, 31):
        for k in range(1, a + 1):
            assert N.tuerzeilen(a, k) == [math.floor((i + 0.5) * a / k) for i in range(k)]
    assert N.tuerzeilen(20, 1) == [10] and N.tuerzeilen(20, 20) == list(range(20))


@pytest.mark.parametrize("a", [2, 5, 20, 28])
def test_gitterhallen_zaehlung(a):
    g = N.k_tueren(a, a)
    # je Halle 2·a·(a−1) Gitterkanten, dazu a Türen; zusammen ein Rechteck a × 2a
    assert g.n == 2 * a * a and len(g.kanten) == 4 * a * (a - 1) + a
    assert N.ist_zusammenhaengend(g)
    d = N.grade(g)
    # bei a = 2 ist das Rechteck 2 × 4: Ecken 2, die vier mittleren Plätze 3; ab a = 3 gibt es innere Plätze mit 4
    assert d.min() == 2 and d.max() == (3 if a == 2 else 4)


@pytest.mark.parametrize("seed,a,stufe", [(1, 6, "a"), (2, 10, "viertel"), (3, 10, "N"), (4, 20, "viertel")])
def test_gleicher_grad_jeder_platz_genau_d(seed, a, stufe):
    n = a * a
    m_x = Z.querkanten_zahl(stufe, a)
    kanten = Z.kanten_gleich(SplitMix64(seed), n, m_x)
    assert len(set(kanten)) == len(kanten) and all(u != v for u, v in kanten)
    grad = np.bincount(np.array(kanten).ravel(), minlength=2 * n)
    assert set(grad.tolist()) == {Z.grad_gleich(n, m_x)}
    quer = [(u, v) for u, v in kanten if (u < n) != (v < n)]
    assert len(quer) == m_x
    assert len({u for u, _ in quer}) == m_x and len({v for _, v in quer}) == m_x        # die Querkanten paaren verschiedene Plätze


def test_grad_gleich_und_querkantenstufen():
    assert Z.grad_gleich(400, 100) == 9 and Z.grad_gleich(400, 400) == 10
    assert [Z.querkanten_zahl(s, 20) for s in Z.QUER_STUFEN] == [1, 20, 100, 400]
    assert [Z.querkanten_zahl("viertel", a) for a in (10, 40, 56)] == [24, 400, 784]
    assert Z.ungleich_groessen(20) == (640, 160)


def test_gleicher_grad_ungerade_gradsumme_abgewiesen():
    with pytest.raises(ValueError):
        Z.kanten_gleich(SplitMix64(1), 100, 1)      # 100·9 − 1 ist ungerade


def test_jede_gerade_hallenseite_des_reglers_geht_bei_gleichem_grad():
    for a in range(6, 29, 2):
        for stufe in ("a", "viertel", "N"):
            n = a * a
            assert (n * Z.grad_gleich(n, Z.querkanten_zahl(stufe, a)) - Z.querkanten_zahl(stufe, a)) % 2 == 0, (a, stufe)


def test_streuend_zaehlung_und_reproduzierbar():
    kanten = Z.kanten_streuend(SplitMix64(9), 100, 100, 24)
    assert len(kanten) == 450 + 450 + 24 and len(set(kanten)) == len(kanten)
    assert sum((u < 100) != (v < 100) for u, v in kanten) == 24
    assert kanten == Z.kanten_streuend(SplitMix64(9), 100, 100, 24)
    assert kanten != Z.kanten_streuend(SplitMix64(10), 100, 100, 24)


def test_groesste_komponente_und_neu_ziehen():
    # Halle 1 (Plätze 3, 4, 5) hat ohne Querkante keine Verbindung: Komponente = eine Halle
    kanten = [(0, 1), (1, 2), (3, 4), (4, 5)]
    behalten, A, halle, innen = Z.groesste_komponente(3, 3, kanten + [(2, 3)])
    assert len(behalten) == 6 and A.nnz == 10 and list(halle) == [0, 0, 0, 1, 1, 1]
    behalten, A, halle, innen = Z.groesste_komponente(3, 3, kanten)
    assert len(behalten) == 3
    hn = Z.baue(SplitMix64(5), "streuend", 100, 100, 1)
    assert np.sum(hn.halle == 0) >= 90 and np.sum(hn.halle == 1) >= 90


def test_netz_objekt_hat_je_halle_ein_raster():
    hn = Z.baue(SplitMix64(1), "streuend", 36, 36, 6)
    g = Z.netz_objekt(hn, "x", 36, 36)
    assert g.n == len(hn.halle)
    assert max(g.pos[i][0] for i in range(g.n) if hn.halle[i] == 0) < min(g.pos[i][0] for i in range(g.n) if hn.halle[i] == 1)
    assert len(set(g.pos)) == g.n
