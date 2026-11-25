"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Zahl im Text und jede Schwelle der Art steht hier."""

from fractions import Fraction

import pytest

import etk_constants as C
import etk_daten as D
import etk_evaluation as E
import etk_netze as N


def ansicht(**kw):
    basis = dict(schwelle="halb", hand=False, einseitig=False, klasse=None, grad_a=9, grad_b=7, je_etikett=1, anteil_a=0.52, richtig=0.95, n_frei=798, falsch=0, offen=0)
    basis.update(kw)
    return E.verdict_ansicht(**basis)


def test_ansicht_hand_alle_richtig_falsch_offen():
    assert ansicht(hand=True, n_frei=4) == ("success", "Mit der Schwelle ½ liegen auf diesem Handnetz alle 4 freien Plätze auf der richtigen Seite.")
    art, text = ansicht(hand=True, n_frei=4, falsch=2)
    assert art == "warning" and "2 von 4 freien Plätzen auf der falschen Seite" in text and "genau auf" not in text
    art, text = ansicht(hand=True, n_frei=4, offen=1, schwelle="mittel")
    assert art == "warning" and "Schwelle am Mittel der Werte" in text and "1 genau auf der Schwelle" in text and "falschen" not in text
    art, text = ansicht(hand=True, n_frei=4, falsch=1, offen=2)
    assert "1 von 4" in text and "und 2 genau auf" in text


def test_ansicht_einseitig_nennt_klasse_anteil_und_nachbarn():
    art, text = ansicht(einseitig=True, klasse="A", anteil_a=0.997, grad_a=11, grad_b=7, richtig=0.503)
    assert art == "warning" and "99,7 %" in text and "Klasse A" in text and "mit mehr Nachbarn (11 gegen 7)" in text and "50,3 %" in text
    art, text = ansicht(einseitig=True, klasse="B", anteil_a=0.004, grad_a=11, grad_b=7)
    assert "99,6 %" in text and "mit weniger Nachbarn (7 gegen 11)" in text
    art, text = ansicht(einseitig=True, klasse="A", anteil_a=0.95, grad_a=9, grad_b=9)
    assert "mit gleich viele Nachbarn" not in text and "mit gleich vielen Nachbarn (9 gegen 9)" in text
    art, text = ansicht(einseitig=True, klasse="B", anteil_a=0.02, grad_a=20, grad_b=31, je_etikett=3)
    assert "deren Etikettplätze zusammen mehr Nachbarn haben (31 gegen 20)" in text


def test_ansicht_nicht_gekippt_grenze_90_prozent_richtig():
    assert ansicht(richtig=0.9)[0] == "success"
    art, text = ansicht(richtig=0.8999)
    assert art == "info" and "keine Klasse erreicht 90 %" in text and "52,0 %" in text and "90,0 %" in text


def test_nachbarn_wort_gleich():
    assert E.nachbarn_wort("A", 5, 5) == "die Klasse des Etiketts mit gleich vielen Nachbarn (5 gegen 5)"
    assert E.nachbarn_wort("B", 4, 9) == "die Klasse des Etiketts mit mehr Nachbarn (9 gegen 4)"


def test_e1_innerhalb_und_ausserhalb_von_drei_standardfehlern():
    wert = Fraction(29, 49)
    art, text = E.verdict_e1(3, wert, 0.5920, 2000, False, False)
    assert art == "success" and "29/49" in text and "2 000 Irrfahrten ergaben 59,2 %" in text and "innerhalb von drei Standardfehlern" in text
    se = (29 / 49 * 20 / 49 / 2000) ** 0.5
    assert E.verdict_e1(3, wert, 29 / 49 + 2.99 * se, 2000, False, False)[0] == "success"
    assert E.verdict_e1(3, wert, 29 / 49 + 3.01 * se, 2000, False, False)[0] == "warning"
    assert E.verdict_e1(0, Fraction(1), 1.0, 100, True, False)[1].startswith("Platz 0 ist selbst ein Etikettplatz")
    assert "(B)" in E.verdict_e1(5, Fraction(0), 0.0, 100, False, True)[1]


def test_e1_wert_null_und_eins_in_worten():
    art, text = E.verdict_e1(0, Fraction(1), 1.0, 2000, False, False)
    assert art == "success" and "in jedem Fall zuerst A" in text and "in 1 der Fälle" not in text and "2 000 Irrfahrten ergaben 100,0 %" in text
    assert "Standardfehler" not in text and "wie gerechnet" in text
    art, text = E.verdict_e1(4, Fraction(0), 0.0, 100, False, False)
    assert art == "success" and "in keinem Fall zuerst A" in text and "in 0 der Fälle" not in text and "100 Irrfahrten ergaben 0,0 %" in text
    assert E.verdict_e1(0, Fraction(1), 0.99, 100, False, False)[0] == "warning"
    assert E.verdict_e1(4, Fraction(0), 0.01, 100, False, False)[0] == "warning"


def test_e1_alle_handnetze_alle_etiketten_alle_starts():
    """Raster über alle Einstellungen des Experiments 1: Kein Verdikt schreibt „in 1 der Fälle“ oder „in 0 der Fälle“, und bei 0 oder 1 trifft die Simulation exakt."""
    gesehen = set()
    for tueren in C.E1_NETZE:
        for a in N.HAND_A:
            for b in N.HAND_B:
                for start in range(6):
                    e = E.e1_rechnung(tueren, a, b, start, C.E1_LAEUFE_MIN, 0, 7)
                    art, text = E.verdict_e1(start, e["brueche"][start], e["anteil"], C.E1_LAEUFE_MIN, start == a, start == b)
                    assert "in 1 der Fälle" not in text and "in 0 der Fälle" not in text
                    if start not in (a, b) and e["brueche"][start] in (0, 1):
                        gesehen.add(int(e["brueche"][start]))
                        assert art == "success" and e["anteil"] == float(e["brueche"][start])
    assert gesehen == {0, 1}


def test_e2_einzahl_querkante():
    assert "800 Plätze, 1 Querkante, ein Etikett je Halle" in E.verdict_e2(zelle(quer=1, einseitig=0, mehr=0), None, False)[1]
    for a in C.E2_A:
        for quer in C.QUER:
            streuend = D.kipp(D.laden(), "streuend", a, quer)
            for gezielt in (False, True):
                text = E.verdict_e2(streuend, D.kipp(D.laden(), "gleich", a, quer), gezielt)[1]
                assert " 1 Querkanten" not in text, text


def zelle(halle=400, quer=100, einseitig=300, mehr=290, weniger=0, ziehungen=400, gez=3):
    return {"plaetze_je_halle": halle, "querkanten": quer,
            "alle": {"einseitig": einseitig, "ziehungen": ziehungen, "zu_mehr_nachbarn": mehr, "zu_weniger_nachbarn": weniger},
            "gezielt": {"einseitig": gez, "ziehungen": ziehungen}}


def test_e2_mit_und_ohne_gleichen_grad():
    art, text = E.verdict_e2(zelle(), zelle(einseitig=0), False)
    assert art == "info" and "800 Plätze, 100 Querkanten" in text and "in 300 von 400" in text and "290-mal" in text and "0-mal" in text
    assert "Mit gleichem Grad: 0 von 400." in text and "schützt hier nicht" not in text
    art, text = E.verdict_e2(zelle(einseitig=0, mehr=0), zelle(einseitig=0), False)
    assert art == "success"
    art, text = E.verdict_e2(zelle(), zelle(einseitig=7), False)
    assert art == "warning" and "Mit gleichem Grad: 7 von 400." in text and "schützt gleicher Grad nicht sicher" in text
    art, text = E.verdict_e2(zelle(einseitig=0, mehr=0, quer=1), None, False)
    assert art == "success" and "nur einer Querkante nicht" in text
    assert E.verdict_e2(zelle(einseitig=5, mehr=5), None, False)[0] == "info"


def test_e2_gezielt_nennt_die_gezielten_ziehungen():
    art, text = E.verdict_e2(zelle(einseitig=300, gez=4), zelle(einseitig=0), True)
    assert "Nur Ziehungen, bei denen beide Etikettplätze gleich viele Nachbarn haben" in text and "in 4 von 400" in text and "290-mal" not in text


def gegner_zelle(cmn_anteil=1.0, n=400):
    werte = {"harm_halb": (0.496, 0.217), "harm_mittel": (0.962, 0.964), "harm_cmn_q": (0.801, 0.8), "harm_anteil_q": (0.993, 0.995)}
    v = {k: {"mittel": m, "median": md, "n": n, "ab09": 1, "je_klasse": 0.5, "anteil_a": cmn_anteil if k == "harm_cmn_q" else 0.8} for k, (m, md) in werte.items()}
    return {"je": {"1": {"verfahren": v}, "10": {"verfahren": v}}}


def test_e3_praktisch_alle_ab_99_prozent():
    art, text = E.verdict_e3(gegner_zelle(0.99), 1, "80/20")
    assert art == "warning" and "praktisch alle Plätze der großen Halle" in text and "400 Ziehungen" in text and "49,6 % (Median 21,7 %)" in text
    art, text = E.verdict_e3(gegner_zelle(0.98), 1, "80/20")
    assert art == "info" and "praktisch alle" not in text and "98 % der Plätze der großen Halle" in text
    assert "10 Etiketten" in E.verdict_e3(gegner_zelle(), 10, "80/20")[1] and "ein Etikett " in E.verdict_e3(gegner_zelle(), 1, "80/20")[1]


def test_e3_gleich_grosse_hallen():
    art, text = E.verdict_e3(gegner_zelle(), 1, "50/50")
    assert art == "info" and "Mit q = ½ ist CMN dasselbe wie die Schwelle am Mittel" in text and "96,2 %" in text and "99,3 %" in text


def test_e4_zaehlt_vorn_gleichauf_dahinter_und_rundet_auf():
    vergleich = [{"lage": "vorn", "abstand": 0.03}] * 8 + [{"lage": "gleichauf", "abstand": 0.0}] * 3 + [{"lage": "dahinter", "abstand": -0.0014}]
    art, text = E.verdict_e4(vergleich)
    assert "in 8 von 12 Zellen vorn, in 3 gleichauf (Abstand unter 0,001) und in 1 höchstens 0,002 dahinter" in text
    assert "dahinter" not in E.verdict_e4(vergleich[:11])[1]
    assert E.aufgerundet(0.001) == 0.001 and E.aufgerundet(0.00101) == 0.002


def test_e5_zaehlung_in_worten():
    z = [{"tueren": 1, "faelle": 81, "halb_falsch": 0, "mittel_falsch": 0, "mittel_offen": 0},
         {"tueren": 2, "faelle": 324, "halb_falsch": 72, "mittel_falsch": 0, "mittel_offen": 0},
         {"tueren": 3, "faelle": 756, "halb_falsch": 324, "mittel_falsch": 0, "mittel_offen": 36}]
    art, text = E.verdict_e5(z)
    assert "0 von 81 (1 Tür), 72 von 324 (2 Türen), 324 von 756 (3 Türen)" in text and "keinem der 1 161 Fälle" in text and "36 Fällen" in text
    z[1]["mittel_falsch"] = 2
    assert "stellt in 2 Fällen" in E.verdict_e5(z)[1]


def test_vorbehalt_nennt_beide_groessen():
    a = {"plaetze_je_halle": 1600, "alle": {"einseitig": 7, "ziehungen": 400, "halb_mittel": 0.839, "mittel_mittel": 0.904, "spektral_mittel": 1.0}}
    b = {"plaetze_je_halle": 3136, "alle": {"einseitig": 36, "ziehungen": 400, "halb_mittel": 0.85, "mittel_mittel": 0.915, "spektral_mittel": 1.0}}
    text = E.verdict_vorbehalt(a, b, [(800, 400, 83, 400)])
    for stueck in ("3 200 Plätzen 7 von 400", "6 272 Plätzen 36 von 400", "83,9 % bzw. 85,0 %", "90,4 % bzw. 91,5 %", "800 Plätze mit 400 Querkanten 83 von 400"):
        assert stueck in text, stueck


@pytest.mark.parametrize("zahl,stellen,text", [(0.5, 3, "0,500"), (1234567.0, 0, "1 234 567"), (0.12344, 4, "0,1234")])
def test_zahlenformat(zahl, stellen, text):
    assert E.de(zahl, stellen) == text


def test_bruch_und_prozent():
    assert E.bruch(Fraction(29, 49)) == "29/49" and E.bruch(Fraction(1)) == "1" and E.prozent(0.12345) == "12,3 %"


def test_faelle_filtern():
    faelle = [{"falsch_halb": 0, "offen_mittel": 0, "falsch_mittel": 0, "offen_halb": 0}, {"falsch_halb": 2, "offen_mittel": 1, "falsch_mittel": 0, "offen_halb": 0}]
    assert E.faelle_gefiltert(faelle, "falsch") == faelle[1:] == E.faelle_gefiltert(faelle, "offen")
    assert E.faelle_gefiltert(faelle, "alle") == faelle
    text = E.fall_text({"tueren": ((0, 3), (0, 4), (1, 3)), "a": 0, "b": 5, "falsch_halb": 2, "offen_halb": 0, "falsch_mittel": 0, "offen_mittel": 0})
    assert text == "Türen 0–3, 0–4, 1–3; A = 0, B = 5: bei ½ 2 falsch, 0 genau darauf; am Mittel 0 falsch, 0 genau darauf"
