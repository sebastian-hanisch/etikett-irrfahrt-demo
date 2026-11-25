"""Zahlen der README und der App: gegen `daten/vorgerechnet.json` geprüft, exakte Teile neu gerechnet, ein Teil der Messreihen mit Band neu gerechnet.

Das Neu-Rechnen ist ein Band (Zählungen ±3, Anteile ±0,005): die Netze sind ganzzahlig erzeugt, nur die Rechnungen in Gleitkomma können an der letzten Stelle
abweichen."""

import json
import re
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np
import pytest

import etk_constants as C
import etk_daten as D
import etk_evaluation as E
import etk_hand as HA
import etk_harmonisch as H
import etk_messung as M
import etk_netze as N
from etk_rng import SplitMix64

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
FLACH = re.sub(r"\s+", " ", README)
DATEN = D.laden()


def steht(text: str):
    assert re.sub(r"\s+", " ", text) in FLACH, text


def z3(x):
    return E.de(x, 3)


def zeile_im_readme(*zellen):
    muster = "| " + " | ".join(str(z) for z in zellen) + " |"
    assert muster in README, muster


# --- A: Handnetze (exakt neu) -----------------------------------------------------------------------------------------------------------------

def test_handnetze_zahlen():
    for tueren in (N.EINE_TUER, N.ZWEI_TUEREN):
        assert sum(4 - f["falsch_halb"] - f["offen_halb"] for f in (HA.fall(tueren, a, b) for a in N.HAND_A for b in N.HAND_B)) == 36
    steht("36 von 36 Zuordnungen richtig")
    drei = HA.fall(N.DREI_TUEREN, 0, 5)
    assert [drei["f"][i] for i in (1, 2, 3, 4)] == [Fr(41, 49), Fr(45, 49), Fr(29, 49), Fr(26, 49)] and drei["mittel"] == Fr(141, 196)
    assert drei["falsch_halb"] == 2 and drei["falsch_mittel"] == 0
    steht("41/49, 45/49, 29/49, 26/49")
    steht("2 von 4 falsch, mit der Schwelle am Mittel 141/196 alle 4 richtig")
    tau = Fr(1, 4) * drei["mittel"] / (Fr(3, 4) * (1 - drei["mittel"]) + Fr(1, 4) * drei["mittel"])
    assert tau == Fr(47, 102) and all(drei["f"][i] > tau for i in (1, 2, 3, 4))
    steht("liegt die Schwelle bei 47/102 und alle vier Plätze gehen an A")
    z = [HA.zaehlung(k) for k in (1, 2, 3)]
    assert [x["halb_falsch"] for x in z] == [0, 72, 324] and [x["halb_falsch_oder_offen"] for x in z] == [0, 90, 414]
    assert sum(x["faelle"] for x in z) == 1161 and sum(x["mittel_falsch"] for x in z) == 0 and [x["mittel_offen"] for x in z] == [0, 0, 36]
    steht("0 von 81 (eine Tür), 72 von 324 (zwei), 324 von 756 (drei); zählt man Werte genau ½ mit, 90 und 414")
    steht("in keinem der 1 161 Fälle einen Platz auf die falsche Seite; bei drei Türen liegt in 36 Fällen ein Platz genau auf ihr")


def test_runden_und_klumpen_zahlen():
    assert HA.runden_bis(N.hand_netz(N.EINE_TUER), {1: 1, 4: 0}) == 13 and HA.runden_bis(N.hand_netz(N.ZWEI_TUEREN), {1: 1, 4: 0}) == 16
    steht("höchstens 0,001 nach 13 Runden (eine Tür) bzw. 16 Runden (zwei Türen)")
    w = HA.klumpen_werte(10, 3, 1)
    assert (w["x"], w["y"], w["z"]) == (Fr(17, 22), Fr(15, 22), Fr(3, 4))
    w = HA.klumpen_werte(10, 2, 2)
    assert (w["x"], w["y"], w["z"]) == (Fr(6, 11), Fr(5, 11), Fr(1, 2))
    steht("(m = 10: 17/22, 15/22, 3/4)")
    steht("bei 2 : 2 (6/11, 5/11, ½) kippt nichts")


# --- B: die Tabelle der Messreihe --------------------------------------------------------------------------------------------------------------

ZEILEN_B = [("200, 10", 10, "a"), ("200, 24", 10, "viertel"), ("200, 100", 10, "N"), ("800, 20", 20, "a"), ("800, 100", 20, "viertel"), ("800, 400", 20, "N"),
            ("3 200, 40", 40, "a"), ("3 200, 400", 40, "viertel"), ("3 200, 1 600", 40, "N")]


@pytest.mark.parametrize("beschriftung,a,stufe", ZEILEN_B)
def test_tabelle_b_zeilen(beschriftung, a, stufe):
    s, g = D.kipp(DATEN, "streuend", a, stufe), D.kipp(DATEN, "gleich", a, stufe)
    assert s["plaetze_je_halle"] == a * a and (s["querkanten"], g["querkanten"]) == (g["querkanten"],) * 2
    al, v = s["alle"], s["verschiedene"]
    zeile_im_readme(beschriftung, al["einseitig"], f"{v['einseitig']} von {v['ziehungen']}", s["gezielt"]["einseitig"],
                    f"{z3(al['halb_mittel'])} / {z3(al['halb_median'])} / {al['halb_ab09']}", z3(al["mittel_mittel"]), g["alle"]["einseitig"],
                    f"{z3(g['alle']['halb_mittel'])} / {z3(g['alle']['mittel_mittel'])}")
    assert al["ziehungen"] == 400 and s["gezielt"]["ziehungen"] == 400 and g["alle"]["ziehungen"] == 400 and s["neu_gezogen"] == 0 and g["neu_gezogen"] == 0


@pytest.mark.parametrize("beschriftung,stufe", [("6 272, 56", "a"), ("6 272, 784", "viertel"), ("6 272, 3 136", "N")])
def test_tabelle_b_gross(beschriftung, stufe):
    g = D.kipp(DATEN, "gleich", 56, stufe)["alle"]
    zeile_im_readme(beschriftung, "nicht gemessen", "–", "–", "–", "–", g["einseitig"], f"{z3(g['halb_mittel'])} / {z3(g['mittel_mittel'])}")


def test_eine_querkante_und_richtung():
    for a in (10, 20, 40):
        z = D.kipp(DATEN, "streuend", a, "1")
        assert z["alle"]["einseitig"] == 0 and z["alle"]["halb_mittel"] > 0.9995 and z["neu_gezogen"] == 0
    mehr, weniger = D.richtung_summe(DATEN)
    assert weniger == 0 and mehr == sum(D.kipp(DATEN, "streuend", a, s)["alle"]["zu_mehr_nachbarn"] for a in (10, 20, 40) for s in ("1", "a", "viertel", "N"))
    steht(f"{E.ganz(mehr)}-mal an den Platz mit mehr Nachbarn und 0-mal an den anderen")
    steht("richtig mit ½ 1,000")


def test_alle_gleichen_grade_bis_viertel_null_und_flach():
    """Der Satz der Einleitung: bei gleichem Grad mit höchstens etwa einer Querkante je vier Plätze kippte keine Ziehung (alle gemessenen Zellen)."""
    zellen = [z for z in DATEN["kipp"].values() if z["bauart"] == "gleich" and z["stufe"] in ("a", "viertel")]
    assert len(zellen) == 8 and all(z["alle"]["einseitig"] == 0 and z["alle"]["ziehungen"] == 400 for z in zellen)
    assert all(z["querkanten"] <= (z["plaetze_je_halle"] + 3) // 4 + 1 for z in zellen)
    s, g = D.kipp(DATEN, "streuend", 40, "viertel")["alle"], D.kipp(DATEN, "gleich", 40, "viertel")["alle"]
    steht(f"Spanne (95 %- minus 5 %-Quantil) im Median {E.de(g['spanne_median'], 4)}, bei streuenden Graden {E.de(s['spanne_median'], 4)}; mit gleichem Grad 0 von 400 einseitig")


def test_vorbehalt_zahlen():
    for a, erwartet in ((10, 0), (20, 0)):
        assert D.kipp(DATEN, "gleich", a, "N")["alle"]["einseitig"] == erwartet
    g40, g56 = D.kipp(DATEN, "gleich", 40, "N")["alle"], D.kipp(DATEN, "gleich", 56, "N")["alle"]
    assert g40["einseitig"] > 0 and g56["einseitig"] > g40["einseitig"]                                # beginnt zu kippen und wird mit der Größe mehr
    steht(f"waren bei 200 und 800 Plätzen 0 Ziehungen einseitig, bei 3 200 Plätzen {g40['einseitig']} von 400, bei 6 272 Plätzen {g56['einseitig']} von 400")
    steht(f"½ nur zu {z3(g40['halb_mittel'])} bzw. {z3(g56['halb_mittel'])} richtig, die Schwelle am Mittel zu {z3(g40['mittel_mittel'])} bzw. {z3(g56['mittel_mittel'])}, "
          f"der Spektralschnitt zu {z3(g40['spektral_mittel'])}")
    assert z3(g56["spektral_mittel"]) == z3(g40["spektral_mittel"]) == "1,000"
    gez = [D.kipp(DATEN, "streuend", a, s)["gezielt"]["einseitig"] for a, s in ((20, "N"), (40, "viertel"), (40, "N"))]
    steht(f"800 Plätze und 400 Querkanten {gez[0]} von 400, 3 200 / 400: {gez[1]}, 3 200 / 1 600: {gez[2]}")


def test_rangfolge_und_mittelschwelle_band():
    z = D.kipp(DATEN, "streuend", 40, "N")["alle"]
    steht(f"AUC) im Mittel {z3(z['auc_mittel'])} bei einer Spanne von {E.de(z['spanne_median'], 4)}")
    werte = [z["alle"]["mittel_mittel"] for z in DATEN["kipp"].values() if z["bauart"] == "streuend"]
    steht(f"im Mittel {z3(min(werte))} bis {z3(max(werte))}")


def test_mittlere_grade_der_bauarten():
    abstand = max(abs(D.kipp(DATEN, "streuend", a, s)["grad_mittel"] - D.kipp(DATEN, "gleich", a, s)["grad_mittel"]) for a in (10, 20, 40) for s in ("a", "viertel", "N"))
    assert abstand <= 0.26                                                                   # App: „um höchstens 0,26“


def test_gitterzahlen():
    mit_a = [D.gitter(DATEN, a, a)["alle"] for a in (10, 20, 40, 56)]
    assert max(z["einseitig"] for z in mit_a) == 4 and all(z["ziehungen"] == 200 for z in mit_a)
    halb = [z["halb_mittel"] for z in mit_a]
    steht(f"höchstens 4 von 200 einseitig, richtig mit ½ im Mittel {z3(min(halb))} bis {z3(max(halb))}")
    spannen = [z["spanne_median"] for z in mit_a]
    assert spannen == sorted(spannen, reverse=True)
    steht(f"Die Spanne sinkt von {z3(spannen[0])} auf {z3(spannen[-1])}")
    assert all(D.gitter(DATEN, a, 1)["alle"]["einseitig"] == 0 for a in (10, 20, 40, 56))


# --- C und D: Gegner --------------------------------------------------------------------------------------------------------------------------

def _v(netz, je, name):
    return DATEN["gegner"][netz]["je"][str(je)]["verfahren"][name]


@pytest.mark.parametrize("text,name", [("½ (keines)", "harm_halb"), ("am Mittel (nimmt gleiche Anteile an, hier falsch)", "harm_mittel"),
                                       ("CMN mit dem wahren Anteil q = 0,8", "harm_cmn_q"), ("Anteilsschwelle (kennt q)", "harm_anteil_q")])
def test_tabelle_c(text, name):
    zellen = [f"{z3(w['mittel'])} / {z3(w['je_klasse'])} / {E.de(w['anteil_a'], 2)}" for w in (_v("ungleich", 1, name), _v("ungleich", 10, name))]
    zeile_im_readme(text, *zellen)


def test_c_saetze():
    w = _v("ungleich", 1, "harm_halb")
    steht(f"Median {z3(w['median'])} bei einem Mittel von {z3(w['mittel'])}")
    ls = [_v("ungleich", je, "ls_cmn_q")["mittel"] for je in (1, 3, 10)]
    steht(f"({z3(min(ls))} bis {z3(max(ls))} bei 1 bis 10 Etiketten)")
    assert all(_v("ungleich", je, "harm_cmn_q")["anteil_a"] >= 0.99 for je in (1, 3, 10))
    steht(f"richtig {z3(_v('gleich_gross', 1, 'harm_mittel')['mittel'])} bei einem Etikett")
    assert _v("gleich_gross", 1, "harm_cmn_q")["mittel"] == pytest.approx(_v("gleich_gross", 1, "harm_mittel")["mittel"], abs=1e-12)


ZEILEN_D = [("harmonisch, ½", "harm_halb"), ("harmonisch, Mittel", "harm_mittel"), ("label spreading roh", "ls_roh"), ("label spreading massennormiert", "ls_norm"),
            ("nächstes Etikett", "naechstes"), ("Spektralschnitt", "spektral")]


@pytest.mark.parametrize("text,name", ZEILEN_D)
def test_tabelle_d(text, name):
    zellen = [" / ".join(z3(_v(netz, je, name)["mittel"]) for je in (1, 3, 10)) for netz in M.GEGNER_VIER]
    zeile_im_readme(text, *zellen)


def test_tabelle_d_anteilsschwelle():
    zelle = " / ".join(z3(_v("ungleich", je, "harm_anteil_q")["mittel"]) for je in (1, 3, 10))
    zeile_im_readme("Anteilsschwelle (wahres q), harmonisch", "–", "–", "–", zelle)
    for je in (1, 3, 10):
        assert _v("ungleich", je, "harm_anteil_q")["mittel"] > _v("ungleich", je, "spektral")["mittel"]


def test_spektralschnitt_zaehlung():
    vergleich = M.spektral_vergleich(DATEN["gegner"])
    assert [sum(z["lage"] == lage for z in vergleich) for lage in ("vorn", "gleichauf", "dahinter")] == [8, 3, 1]
    hinten = next(z for z in vergleich if z["lage"] == "dahinter")
    assert (hinten["netz"], hinten["je"], hinten["bestes"]) == ("ungleich", 10, "harm_halb") and -0.002 < hinten["abstand"] < -0.001
    steht("in 8 von 12 Zellen vorn, in 3 gleichauf (Abstand unter 0,001) und in 1 höchstens 0,002 dahinter")
    steht(f"(80/20, 10 Etiketten: {z3(hinten['spektral'])} gegen {z3(hinten['bestes_wert'])} mit Schwelle ½)")
    assert "8 von 12 Zellen vorn" in E.verdict_e4(vergleich)[1]


def test_label_spreading_normiert_gegen_mittel_und_saettigung():
    for netz in ("streuend_viel", "streuend_wenig", "ungleich"):
        for je in (1, 3, 10):
            assert abs(_v(netz, je, "ls_norm")["mittel"] - _v(netz, je, "harm_mittel")["mittel"]) < 0.004          # „etwa gleichauf“
    assert all(_v("gitter", je, "ls_norm")["mittel"] > _v("gitter", je, "harm_mittel")["mittel"] + 0.005 for je in (3, 10))
    assert all(_v("gitter", je, "ls_norm")["alpha"] == 0.999999 for je in (1, 3, 10))
    for je in (1, 3, 10):
        a, b = DATEN["gegner"]["gitter"]["je"][str(je)]["saettigung_ls_norm"]
        assert abs(a - b) <= 0.0002
    steht("mit α = 0,99999 ist das Ergebnis bis auf 0,0002 gleich")


# --- Neu rechnen (Band) -----------------------------------------------------------------------------------------------------------------------

def _band(neu, alt, pfad=""):
    if isinstance(alt, dict):
        assert set(neu) == set(alt), pfad
        for k in alt:
            _band(neu[k], alt[k], f"{pfad}.{k}")
    elif isinstance(alt, (bool, str)) or alt is None:
        assert neu == alt, pfad
    elif isinstance(alt, int):
        assert abs(neu - alt) <= 3, (pfad, neu, alt)
    elif isinstance(alt, float):
        assert neu == pytest.approx(alt, abs=0.005), (pfad, neu, alt)
    else:
        assert neu == alt, pfad


@pytest.mark.parametrize("bauart,a,stufe", [("streuend", 10, "1"), ("streuend", 10, "a"), ("streuend", 10, "viertel"), ("streuend", 10, "N"), ("gleich", 10, "a"),
                                            ("gleich", 10, "viertel"), ("gleich", 10, "N"), ("streuend", 20, "viertel"), ("streuend", 20, "N"),
                                            ("streuend", 40, "viertel"), ("gleich", 40, "N"), ("gleich", 56, "N")])
def test_messzelle_neu_im_band(bauart, a, stufe):
    neu = json.loads(json.dumps(M.kipp_zelle(bauart, a, stufe)))
    _band(neu, D.kipp(DATEN, bauart, a, stufe))


@pytest.mark.parametrize("a", [20, 56])
def test_gitterzelle_neu_im_band(a):
    _band(json.loads(json.dumps(M.gitter_zelle(a, a))), D.gitter(DATEN, a, a))


def test_gegnerzelle_ungleich_neu_im_band():
    alphas = M.abstimmen("ungleich")
    gespeichert = DATEN["gegner"]["ungleich"]
    for je in ("1", "3", "10"):
        for name, w in gespeichert["je"][je]["verfahren"].items():
            if w["alpha"] is not None:
                assert alphas[je][name] == w["alpha"], (je, name)
    _band(json.loads(json.dumps(M.gegner_zelle("ungleich", alphas))), gespeichert)


# --- Was die README über Messplan, Grenzen, Preset-Namen und Tests sagt -------------------------------------------------------------------------

def test_gitter_abstimmung_und_test_laufen_auf_einem_netz_mit_getrennten_ziehungen():
    """Zufallshallen: eigene Netze für Abstimmung und Test. Gitterhallen: ein einziges Netz, getrennt sind nur die Zufalls-Seeds der Ziehungen."""
    for schluessel, (code, art, *_) in M.GEGNER_NETZE.items():
        plan = M.plan_netze(schluessel)
        abstimm = [M.gegner_netz(schluessel, M.SEED_ABSTIMM_NETZ + 1000 * code + i)[0] for i in range(plan["abstimm_netze"])]
        test = [M.gegner_netz(schluessel, M.SEED_TEST_NETZ + 1000 * code + i)[0] for i in range(plan["test_netze"])]
        gleich = [a.shape == t.shape and (a != t).nnz == 0 for a in abstimm for t in test]
        assert all(gleich) if art == "gitter" else not any(gleich), schluessel
    code = M.GEGNER_NETZE["gitter"][0]
    _, halle = M.gegner_netz("gitter", 0)
    for je in M.ETIKETTEN:
        mengen = []
        for basis, anzahl in ((M.SEED_ABSTIMM_ZIEHUNG, 100), (M.SEED_TEST_ZIEHUNG, 400)):
            rng = SplitMix64(basis + 100_000 * code + 100 * je)
            ziehungen = [M.ziehe_etiketten(rng, halle, je) for _ in range(anzahl)]
            mengen.append({(frozenset(e[y == 1].tolist()), frozenset(e[y == 0].tolist())) for e, y in ziehungen})
        assert not mengen[0] & mengen[1], je
    steht("auf **eigenen** Ziehungen gewählt (10 × 10; Gitter 100 Ziehungen), Test mit anderen Zufalls-Seeds (40 × 10; Gitter 400 Ziehungen)")
    steht("Bei den Zufallshallen sind auch die Netze für Abstimmung und Test verschieden; die Gitterhallen sind ein einziges Netz, dort sind nur die Ziehungen getrennt.")
    assert "auf **eigenen** Netzen und Ziehungen" not in README


def _einzelzellen():
    zellen = [(("kipp", k), z["alle"]) for k, z in DATEN["kipp"].items()] + [(("gitter", k), z["alle"]) for k, z in DATEN["gitter"].items()]
    return dict(zellen)


def test_schwelle_am_mittel_ist_nicht_nur_auf_dem_handnetz_fehlerfrei():
    zellen = _einzelzellen()
    ganz_richtig = [k for k, z in zellen.items() if z["mittel_mittel"] == 1.0]
    assert len(zellen) == 32 and len(ganz_richtig) == 7
    z = D.kipp(DATEN, "streuend", 20, "N")
    assert 2 * z["plaetze_je_halle"] == 800 and z["querkanten"] == 400
    # derselbe Befund an einer Ziehung nachgerechnet: Es gibt Plätze strikt auf der falschen Seite, nicht nur Gleichstände
    hn = M.zell_netz("streuend", 20, "N", 0)
    etiketten, y = M.ziehe_etiketten(SplitMix64(M.SEED_ZIEHUNG + 1000 * M.zell_nummer("streuend", 20, "N")), hn.halle, 1)
    zug = M.eine_ziehung(hn.A, hn.halle, M.grade_von(hn.A), etiketten, y)
    vorhersage = H.vorhersage(zug["f"], zug["mittel_wert"])
    richtig = np.where(hn.halle == 0, vorhersage, 1.0 - vorhersage)
    assert int(np.sum((richtig == 0.0) & zug["maske"])) > 0
    steht("Dass die Schwelle am Mittel keinen Platz auf die falsche Seite stellt, ist für das Handnetz mit sechs Plätzen über alle Türwahlen und Etikettpaare gezählt "
          "und gilt nicht allgemein")
    steht(f"auf Zufallshallen mit streuenden Graden, 800 Plätzen und 400 Querkanten war sie im Mittel nur zu {z3(z['alle']['mittel_mittel'])} richtig")
    steht(f"In {len(ganz_richtig)} der {len(zellen)} Messzellen mit einem Etikett je Halle (Zufalls- und Gitterhallen) war sie in jeder Ziehung ganz richtig.")
    assert "nur am Handnetz mit sechs Plätzen nie" not in FLACH


def test_gitter_preset_name_sagt_nur_dass_selten_gekippt_wird():
    assert "Gitterhallen: ½ kippt selten" in C.PRESETS and not any("reicht" in name for name in C.PRESETS)
    assert all(z["alle"]["einseitig"] <= 4 and z["alle"]["ziehungen"] == 200 for z in DATEN["gitter"].values())


def test_readme_nennt_die_neu_gerechneten_zellen_richtig():
    faelle = test_messzelle_neu_im_band.pytestmark[0].args[1]
    gespeichert = {(z["bauart"], z["a"], z["stufe"]) for z in DATEN["kipp"].values()}
    for a, neu, alle in ((10, 7, 7), (20, 2, 7)):
        assert sum(f[1] == a for f in faelle) == neu and sum(f[1] == a for f in gespeichert) == alle
    assert sum(f[1] >= 40 for f in faelle) == 3 and len(test_gitterzelle_neu_im_band.pytestmark[0].args[1]) == 2
    steht("alle sieben Zellen der Zufallshallen mit 200 Plätzen, zwei der sieben mit 800 Plätzen, drei große Zellen, zwei Gitterhallen, eine Gegnerzelle samt α-Wahl")


# --- Texte ------------------------------------------------------------------------------------------------------------------------------------

def test_readme_ohne_planbegriffe():
    for wort in ("Stück ", "Phase 0", "Pilot", "Korrekturrunde", "trägt", "läuft lokal", "Saatwert", "Vorab-Messung"):
        assert wort not in README, wort


def test_readme_dateistruktur_nennt_jede_datei():
    wurzel = Path(__file__).resolve().parent.parent
    for datei in list(wurzel.glob("etk_*.py")) + [wurzel / "app.py"]:
        assert f"`{datei.name}`" in README, datei.name
