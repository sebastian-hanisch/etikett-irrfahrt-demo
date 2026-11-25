"""Rechnungen von Hand: Ausbreiten und festhalten, der Klumpen und die Zählung aller Türwahlen."""

from fractions import Fraction as Fr

import pytest

import etk_hand as HA
import etk_harmonisch as H
import etk_netze as N


@pytest.mark.parametrize("tueren,runden", [(N.EINE_TUER, 13), (N.ZWEI_TUEREN, 16)])
def test_runden_bis_zum_fehler_ein_tausendstel(tueren, runden):
    g = N.hand_netz(tueren)
    assert HA.runden_bis(g, {1: 1, 4: 0}) == runden
    # zweiter Weg in Brüchen: beim Start 0 ist der Fehler nach r Runden Q^r mal die exakten Werte der freien Plätze (Q: Schritte zwischen freien Plätzen)
    nb = N.nachbarn(g)
    frei = [u for u in range(6) if u not in (1, 4)]
    exakt = H.bruch_werte(nb, {1: 1, 4: 0})
    fehler = [exakt[u] for u in frei]
    r = 0
    while max(abs(e) for e in fehler) > Fr(1, 1000):
        fehler = [sum((fehler[frei.index(w)] for w in nb[u] if w in frei), Fr(0)) / len(nb[u]) for u in frei]
        r += 1
    assert r == runden


def test_ausbreiten_erste_runden_von_hand():
    g = N.hand_netz(N.DREI_TUEREN)
    verlauf = HA.ausbreiten(g, {0: 1.0, 5: 0.0}, 2)
    assert list(verlauf[0]) == [1, 0, 0, 0, 0, 0]
    # Runde 1: Platz 1 (Nachbarn 0, 2, 3) = 1/3; Platz 2 (Nachbarn 0, 1) = 1/2; Platz 3 (0, 1, 4, 5) = 1/4; Platz 4 (0, 3, 5) = 1/3
    assert verlauf[1] == pytest.approx([1, 1 / 3, 1 / 2, 1 / 4, 1 / 3, 0])
    # Runde 2: Platz 1 = (1 + 1/2 + 1/4) / 3
    assert verlauf[2][1] == pytest.approx((1 + 0.5 + 0.25) / 3)


@pytest.mark.parametrize("m", [10, 100, 1000])
def test_klumpen_drei_zu_eins(m):
    w = HA.klumpen_werte(m, 3, 1)
    assert w["z"] == Fr(3, 4)
    assert w["x"] - w["y"] == Fr(1, m + 1)
    assert w["x"] == (1 + Fr(m * 3, 4)) / (m + 1)
    assert w["y"] > Fr(1, 2)                                                                    # mit ½ geht alles an A
    mittel = (3 * w["x"] + w["y"] + (m - 4) * w["z"]) / m
    assert mittel == Fr(3, 4) and w["x"] > mittel > w["y"] and w["z"] == mittel


def test_klumpen_m10_zahlen():
    w = HA.klumpen_werte(10, 3, 1)
    assert (w["x"], w["y"], w["z"]) == (Fr(17, 22), Fr(15, 22), Fr(3, 4))
    w = HA.klumpen_werte(10, 2, 2)
    assert (w["x"], w["y"], w["z"]) == (Fr(6, 11), Fr(5, 11), Fr(1, 2))
    assert w["x"] - w["y"] == Fr(1, 11)


@pytest.mark.parametrize("m,a,b", [(10, 3, 1), (10, 2, 2), (12, 5, 2)])
def test_klumpen_gegen_ausgeschriebenes_netz(m, a, b):
    g = HA.klumpen_netz(m, a, b)
    voll = H.bruch_werte(N.nachbarn(g), {m: 1, m + 1: 0})
    w = HA.klumpen_werte(m, a, b)
    assert voll[:a] == [w["x"]] * a and voll[a:a + b] == [w["y"]] * b and voll[a + b:m] == [w["z"]] * (m - a - b)


def test_klumpen_geschlossene_form_und_randfaelle():
    for m, a, b in [(12, 5, 2), (30, 1, 4), (57, 7, 7)]:
        w = HA.klumpen_werte(m, a, b)
        assert w["z"] == Fr(a, a + b) and w["x"] - w["y"] == Fr(1, m + 1) and w["x"] == (1 + Fr(m * a, a + b)) / (m + 1)
    assert HA.klumpen_werte(4, 2, 2)["uebrige"] == 0
    with pytest.raises(ValueError):
        HA.klumpen_werte(3, 2, 2)
    with pytest.raises(ValueError):
        HA.klumpen_werte(5, 0, 2)


def test_handnetze_ein_und_zwei_tueren_36_von_36():
    for tueren in (N.EINE_TUER, N.ZWEI_TUEREN):
        richtig_halb = richtig_mittel = 0
        for a in N.HAND_A:
            for b in N.HAND_B:
                f = HA.fall(tueren, a, b)
                richtig_halb += 4 - f["falsch_halb"] - f["offen_halb"]
                richtig_mittel += 4 - f["falsch_mittel"] - f["offen_mittel"]
        assert richtig_halb == 36 and richtig_mittel == 36


@pytest.mark.parametrize("k,faelle,falsch,falsch_oder_offen,mittel_offen", [(1, 81, 0, 0, 0), (2, 324, 72, 90, 0), (3, 756, 324, 414, 36)])
def test_zaehlung_aller_tuerwahlen(k, faelle, falsch, falsch_oder_offen, mittel_offen):
    z = HA.zaehlung(k)
    assert (z["faelle"], z["halb_falsch"], z["halb_falsch_oder_offen"], z["mittel_falsch"], z["mittel_offen"]) == (faelle, falsch, falsch_oder_offen, 0, mittel_offen)
