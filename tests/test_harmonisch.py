"""Harmonische Werte und Schwellen an den Handnetzen (Brüche aus der Handrechnung) und an Mini-Fällen."""

from fractions import Fraction as Fr

import numpy as np
import pytest

import etk_harmonisch as H
import etk_netze as N
import etk_zufallshallen as Z
from etk_rng import SplitMix64

ONE, TWO, THREE = N.EINE_TUER, N.ZWEI_TUEREN, N.DREI_TUEREN


def F(s):
    return [Fr(v) for v in s.split()]


# Handrechnung: A (Wert 1) und B (Wert 0) auf den genannten Plätzen
FAELLE = [
    (1, 4, "6/7 1 5/7 2/7 0 1/7", "2/3 1 2/3 1/3 0 1/3"),
    (0, 4, "1 6/7 5/7 2/7 0 1/7", "1 15/17 13/17 7/17 0 8/17"),
    (2, 3, "1 1 1 0 0 0", "5/7 6/7 1 0 1/7 2/7"),
    (1, 3, "4/5 1 3/5 0 0 0", "10/17 1 9/17 0 2/17 4/17"),
]


@pytest.mark.parametrize("a,b,eine,zwei", FAELLE)
def test_brueche_der_handrechnung(a, b, eine, zwei):
    for tueren, erwartet in ((ONE, eine), (TWO, zwei)):
        nb = N.nachbarn(N.hand_netz(tueren))
        assert H.bruch_werte(nb, {a: 1, b: 0}) == F(erwartet)
        A = Z.adjazenz_aus_kanten(6, N.hand_netz(tueren).kanten)
        for verfahren in ("lu", "cg"):
            f = H.werte(A, [a, b], [1.0, 0.0], verfahren)
            assert f == pytest.approx([float(v) for v in F(erwartet)], abs=1e-10)


def test_naht_zur_pendelzeit():
    """Paar (0, 4), eine Tür: 1, 6/7, 5/7, 2/7, 0, 1/7 (damit beginnt die Demo „Pendelzeit“)."""
    assert H.bruch_werte(N.nachbarn(N.hand_netz(ONE)), {0: 1, 4: 0}) == F("1 6/7 5/7 2/7 0 1/7")


def test_drei_tueren_von_hand():
    f = H.bruch_werte(N.nachbarn(N.hand_netz(THREE)), {0: 1, 5: 0})
    assert [f[i] for i in (1, 2, 3, 4)] == [Fr(41, 49), Fr(45, 49), Fr(29, 49), Fr(26, 49)]
    mittel = sum(f[i] for i in (1, 2, 3, 4)) / 4
    assert mittel == Fr(141, 196)
    werte = np.array([float(v) for v in f])
    maske = np.array([False, True, True, True, True, False])
    halle = np.array([0, 0, 0, 1, 1, 1])
    assert H.anteil_richtig(H.vorhersage(werte, 0.5), halle, maske) == 0.5                      # zwei von vier falsch
    assert H.anteil_richtig(H.vorhersage(werte, float(mittel)), halle, maske) == 1.0
    assert H.einseitig(werte, maske) == (True, "A")                                            # alle vier über ½
    assert not H.einseitig(werte, maske, float(mittel))[0]


def test_spielerruin():
    for n in (4, 7, 10):
        f = H.bruch_werte(N.nachbarn(N.netz("Weg", n + 1, [(i, i + 1) for i in range(n)])), {n: 1, 0: 0})
        assert f == [Fr(k, n) for k in range(n + 1)]


def test_cmn_schwelle_und_regel():
    m = Fr(141, 196)
    q = Fr(3, 4)
    tau = (1 - q) * m / (q * (1 - m) + (1 - q) * m)
    assert tau == Fr(47, 102)
    assert H.schwelle_cmn(float(m), 0.75) == pytest.approx(47 / 102, rel=1e-12)
    assert H.schwelle_cmn(float(m), 0.5) == pytest.approx(float(m), rel=1e-12)
    f = H.bruch_werte(N.nachbarn(N.hand_netz(THREE)), {0: 1, 5: 0})
    maske = np.array([False, True, True, True, True, False])
    werte = np.array([float(v) for v in f])
    assert all(H.cmn_regel(werte, maske, 0.75)[maske] == 1)                                     # alle vier gehen an A
    for q2 in (0.2, 0.5, 0.75, 0.9):
        assert (H.cmn_regel(werte, maske, q2)[maske] == H.vorhersage(werte, H.schwelle_cmn(float(m), q2))[maske]).all()


@pytest.mark.parametrize("m", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("q", [0.25, 0.4, 0.6, 0.75])
def test_flache_werte_entscheiden_nur_die_anteile(m, q):
    werte = np.full(4, m)
    maske = np.ones(4, bool)
    assert (H.cmn_regel(werte, maske, q) == (1.0 if q > 0.5 else 0.0)).all()


def test_genau_auf_der_schwelle_zaehlt_halb():
    assert list(H.vorhersage([0.4, 0.5, 0.6], 0.5)) == [0.0, 0.5, 1.0]
    assert list(H.vorhersage([0.5 + 5e-13, 0.5 + 5e-12], 0.5)) == [0.5, 1.0]
    halle = np.array([0, 0, 1])
    assert H.anteil_richtig(np.array([0.5, 1.0, 0.0]), halle, np.ones(3, bool)) == pytest.approx((0.5 + 1 + 1) / 3)


def test_einseitig_genau_bei_90_prozent():
    maske = np.ones(10, bool)
    assert H.einseitig(np.array([0.9] * 9 + [0.1]), maske) == (True, "A")                      # genau 90 % zählt
    assert H.einseitig(np.array([0.9] * 8 + [0.1] * 2), maske) == (False, None)
    assert H.einseitig(np.array([0.1] * 9 + [0.5]), maske) == (True, "B")
    assert H.einseitig(np.array([0.1] * 8 + [0.5] * 2), maske) == (False, None)                # genau ½ zählt zu keiner Seite


def test_anteil_wahl_teilt_gleiche_werte():
    maske = np.ones(4, bool)
    assert list(H.anteil_wahl(np.array([0.9, 0.5, 0.5, 0.1]), maske, 0.5)) == [1.0, 0.5, 0.5, 0.0]
    assert list(H.anteil_wahl(np.array([0.1, 0.9, 0.8, 0.2]), maske, 0.5)) == [0.0, 1.0, 1.0, 0.0]
    assert list(H.anteil_wahl(np.array([0.3, 0.3, 0.3, 0.3]), maske, 0.25)) == [0.25] * 4
    assert list(H.anteil_wahl(np.array([1.0, 2.0]), np.ones(2, bool), 0.0)) == [0.0, 0.0]


def test_auc_von_hand():
    halle = np.array([0, 0, 1, 1])
    assert H.auc(np.array([0.9, 0.8, 0.2, 0.1]), halle, np.ones(4, bool)) == 1.0
    assert H.auc(np.array([0.9, 0.2, 0.2, 0.1]), halle, np.ones(4, bool)) == pytest.approx((2 + 1.5) / 4)
    assert H.auc(np.array([0.5] * 4), halle, np.ones(4, bool)) == 0.5


def test_spanne():
    assert H.spanne(np.arange(101) / 100, np.ones(101, bool)) == pytest.approx(0.9)
    assert H.spanne(np.full(7, 0.4), np.ones(7, bool)) == 0.0


def test_cg_gegen_lu_auf_groesseren_netzen():
    hn = Z.baue(SplitMix64(77), "streuend", 400, 400, 400)
    etiketten, y = [3, 500], [1.0, 0.0]
    lu = H.werte(hn.A, etiketten, y, "lu")
    cg = H.werte(hn.A, etiketten, y, "cg")
    assert np.max(np.abs(lu - cg)) < 1e-9
    assert np.max(np.abs(H.werte(hn.A, etiketten, y) - lu)) < 1e-9                            # auto
