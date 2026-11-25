"""AppTest: Standard, jeder Button, jeder Regler an den Rändern, jedes Preset mit Verdikt-Zeile, Permalink, alle fünf Experimente.

(Rauchtest aus tools/templates/test_app_smoke.py, erweitert.)"""

import os

import pytest
from streamlit.testing.v1 import AppTest

import etk_constants as C
import etk_messung as M

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _fresh_app(**query) -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    for k, v in query.items():
        at.query_params[k] = v
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _verdikte(at) -> list:
    return [e.value for art in ("success", "info", "warning", "error") for e in getattr(at, art)]


def _ok(at):
    assert not at.exception, [str(e) for e in at.exception]


def test_app_loads_without_exception_and_shows_five_experiments():
    at = _fresh_app()
    koepfe = [h.value for h in at.subheader]
    assert [k for k in koepfe if k.startswith("🔬 Experiment")] == [
        "🔬 Experiment 1: Drei Wege, eine Zahl", "🔬 Experiment 2: Flach ist noch nicht gekippt", "🔬 Experiment 3: Die zweite Schwelle und ihr Preis",
        "🔬 Experiment 4: Gegen die Gegner", "🔬 Experiment 5: Zählen am Handnetz"]
    assert not at.error


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        at = _fresh_app()
        at.button[index].click().run()
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run()
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


ERWARTET = {
    "Von Hand: eine Tür": ("success", "alle 4 freien Plätze auf der richtigen Seite"),
    "Von Hand: drei Türen": ("warning", "2 von 4 freien Plätzen auf der falschen Seite"),
    "Gitterhallen: ½ kippt selten": ("success", "keine Klasse erreicht 90 %"),
    "Streuende Grade: meistens gekippt": ("warning", "die Klasse des Etiketts mit mehr Nachbarn (11 gegen 7)"),
    "Gleicher Grad: flach, nicht gekippt": ("success", "keine Klasse erreicht 90 %"),
    "Ungleiche Hallen 80/20": ("warning", "Klasse B"),
}


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_preset_hat_sein_verdikt(name):
    at = _fresh_app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    _ok(at)
    art, stueck = ERWARTET[name]
    erste = [e for e in getattr(at, art) if stueck in e.value]
    assert erste, (name, _verdikte(at))
    assert not at.error


def test_verdikt_wechselt_mit_der_schwelle():
    at = _fresh_app()
    at.sidebar.button(key="preset_Von Hand: drei Türen").click().run()
    at.sidebar.radio(key="schwelle").set_value("mittel").run()
    assert any("Schwelle am Mittel der Werte liegen auf diesem Handnetz alle 4 freien Plätze" in s.value for s in at.success)


def test_permalink_setzt_alle_regler():
    at = _fresh_app(netz="gleich", a="10", eti="3", quer="N", schwelle="mittel", seed="11")
    assert at.sidebar.selectbox(key="netz").value == "gleich"
    assert at.sidebar.slider(key="a").value == 10
    assert at.sidebar.radio(key="etiketten").value == 3
    assert at.sidebar.radio(key="quer").value == "N"
    assert at.sidebar.radio(key="schwelle").value == "mittel"
    assert at.sidebar.number_input(key="seed").value == 11
    assert any("200 Plätze" in c.value for c in at.caption)


def test_permalink_begrenzt_und_verwirft():
    at = _fresh_app(netz="gitter", a="99", eti="7", gt="x", seed="-5")
    assert at.sidebar.slider(key="a").value == C.A_MAX
    assert at.sidebar.radio(key="etiketten").value == 1
    assert at.sidebar.radio(key="gtueren").value == "a"
    assert at.sidebar.number_input(key="seed").value == 0
    at = _fresh_app(netz="gibtsnicht", a="7")
    assert at.sidebar.selectbox(key="netz").value == "hand"
    at = _fresh_app(netz="gitter", a="7")                                                  # ungerade: eingerastet
    assert at.sidebar.slider(key="a").value in (6, 8)


def test_permalink_gleich_mit_einer_querkante_wird_ersetzt():
    at = _fresh_app(netz="gleich", quer="1")
    assert at.sidebar.radio(key="quer").value == "a"


def test_netzwechsel_behaelt_werte_der_ausgeblendeten_regler():
    at = _fresh_app(netz="streuend", a="12", quer="N")
    at.sidebar.selectbox(key="netz").set_value("hand").run()
    _ok(at)
    at.sidebar.selectbox(key="netz").set_value("streuend").run()
    assert at.sidebar.slider(key="a").value == 12 and at.sidebar.radio(key="quer").value == "N"
    at.sidebar.selectbox(key="netz").set_value("gleich").run()
    _ok(at)
    assert at.sidebar.radio(key="quer").value == "N"


@pytest.mark.parametrize("netz", list(C.NETZE))
def test_jedes_netz_an_den_raendern_der_regler(netz):
    at = _fresh_app(netz=netz)
    if netz == "hand":
        for schluessel in ("05-23", "05-14-23"):
            at.sidebar.selectbox(key="tueren").set_value(schluessel).run()
            _ok(at)
        return
    for a in (C.A_MIN, C.A_MAX):
        for je in (1, 10):
            at.sidebar.slider(key="a").set_value(a).run()
            at.sidebar.radio(key="etiketten").set_value(je).run()
            _ok(at)
    quer = {"streuend": "quer", "gleich": "quer", "ungleich": "quer_ung"}.get(netz)
    if quer:
        for wert in {"quer": (C.QUER if netz == "streuend" else C.QUER_GLEICH), "quer_ung": C.QUER_UNGLEICH}[quer]:
            at.sidebar.radio(key=quer).set_value(wert).run()
            _ok(at)
    else:
        at.sidebar.radio(key="gtueren").set_value("1").run()
        _ok(at)


def test_experiment_1_ab_platz_drei_mit_verdikt():
    at = _fresh_app()
    assert at.main.radio(key="e1_netz").value == "03-04-13"                                 # Start: Drei-Türen-Netz
    at.sidebar.button(key="preset_Von Hand: eine Tür").click().run()                          # ein Handpreset stellt auch Experiment 1 um
    assert at.main.radio(key="e1_netz").value == "23" and at.main.selectbox(key="e1_b").value == 4
    at.sidebar.button(key="preset_Von Hand: drei Türen").click().run()
    assert at.main.radio(key="e1_netz").value == "03-04-13"
    assert at.main.selectbox(key="e1_start").value == 3
    assert any("Ab Platz 3 trifft die Irrfahrt auf diesem Netz in 29/49 der Fälle zuerst A" in v for v in _verdikte(at))
    at.main.selectbox(key="e1_start").set_value(0).run()
    assert any("selbst ein Etikettplatz" in v for v in _verdikte(at))
    at.main.slider(key="e1_laeufe").set_value(C.E1_LAEUFE_MAX).run()
    at.main.slider(key="e1_runden").set_value(0).run()
    _ok(at)


@pytest.mark.parametrize("a", [10, 20, 40])
@pytest.mark.parametrize("quer", list(C.QUER))
def test_experiment_2_jede_zelle(a, quer):
    at = _fresh_app()
    at.main.radio(key="e2_a").set_value(a).run()
    at.main.radio(key="e2_quer").set_value(quer).run()
    _ok(at)
    texte = _verdikte(at)
    assert any("Querkanten, ein Etikett je Halle" in v for v in texte)
    vorbehalt_sichtbar = any(v.startswith("**Wo gleicher Grad nicht mehr schützt**") for v in (w.value for w in at.warning))
    assert vorbehalt_sichtbar == (quer == "N")
    at.main.toggle(key="e2_gezielt").set_value(True).run()
    _ok(at)
    assert any("Nur Ziehungen, bei denen beide Etikettplätze" in v for v in _verdikte(at))


@pytest.mark.parametrize("anteil", ["50/50", "80/20"])
@pytest.mark.parametrize("je", [1, 3, 10])
def test_experiment_3_jede_zelle(anteil, je):
    at = _fresh_app()
    at.main.radio(key="e3_anteil").set_value(anteil).run()
    at.main.radio(key="e3_je").set_value(je).run()
    _ok(at)
    assert any(v.startswith(anteil) for v in _verdikte(at))


@pytest.mark.parametrize("netz", ["streuend_viel", "streuend_wenig", "gitter", "ungleich"])
def test_experiment_4_jedes_netz(netz):
    at = _fresh_app()
    at.main.selectbox(key="e4_netz").set_value(netz).run()
    at.main.radio(key="e4_je").set_value(10).run()
    _ok(at)
    assert any("Zellen vorn" in v for v in _verdikte(at))


@pytest.mark.parametrize("netz", list(M.GEGNER_VIER))
def test_experiment_4_caption_sagt_welche_netze_und_ziehungen(netz):
    at = _fresh_app()
    at.selectbox(key="e4_netz").set_value(netz).run()
    _ok(at)
    caption = next(c.value for c in at.caption if "wird je Zelle auf" in c.value)
    assert "Netz(e)" not in caption
    if netz == "gitter":
        assert caption.startswith("Ein Netz mit 400 Ziehungen.") and "auf **eigenen** Ziehungen" in caption and "eigenen** Netzen" not in caption
        assert "Die Gitterhallen sind ein einziges Netz: Abstimmung und Test laufen darauf" in caption
    else:
        assert caption.startswith("40 Netze mit je 10 Ziehungen.") and "auf **eigenen** Netzen und Ziehungen" in caption and "einziges Netz" not in caption


@pytest.mark.parametrize("a,b,start,stueck", [(2, 3, 0, "in jedem Fall zuerst A"), (0, 3, 4, "in keinem Fall zuerst A")])
def test_experiment_1_wert_eins_und_null(a, b, start, stueck):
    at = _fresh_app()
    at.radio(key="e1_netz").set_value(C.E1_NETZE[0]).run()
    at.selectbox(key="e1_a").set_value(a).run()
    at.selectbox(key="e1_b").set_value(b).run()
    at.selectbox(key="e1_start").set_value(start).run()
    _ok(at)
    texte = " ".join(s.value for s in at.success)
    assert stueck in texte and "in 1 der Fälle" not in texte and "in 0 der Fälle" not in texte


def test_experiment_5_fall_laden():
    at = _fresh_app()
    assert any("72 von 324 (2 Türen), 324 von 756 (3 Türen)" in v for v in _verdikte(at))
    at.main.selectbox(key="e5_fall").set_value(5).run()
    at.main.button(key="e5_laden").click().run()
    _ok(at)
    assert at.sidebar.selectbox(key="netz").value == "hand"
    tueren = at.sidebar.selectbox(key="tueren").value
    assert len(tueren.split("-")) == 3
    assert any("auf der falschen Seite" in v.value for v in at.warning)


def test_experiment_5_ohne_treffer():
    at = _fresh_app()
    at.main.radio(key="e5_tueren").set_value(1).run()                                       # mit einer Tür stellt ½ keinen Platz falsch
    assert any("Keinen solchen Fall" in i.value for i in at.info)


def test_kasten_drei_verfahren_stimmt_auf_dem_handnetz():
    at = _fresh_app()
    at.sidebar.button(key="preset_Von Hand: drei Türen").click().run()
    texte = " ".join(m.value for m in at.markdown)
    assert "Poisson-Klasse = Klasse am gradgewichteten Mittel an 4 von 4 Plätzen" in texte
    assert "PageRank-Klasse (p_A > p_B) = Poisson-Klasse an 4 von 4" in texte


def test_kasten_bei_mehreren_etiketten_rechnet_nicht():
    at = _fresh_app(netz="gitter", eti="3")
    assert any("nur bei je einem Etikett" in i.value for i in at.info)


def test_worst_case_am_reglermaximum():
    """Nur ein Netz mit großzügigem Zeitlimit, keine Zeit-Zusicherung: größte Netze jeder Art."""
    for netz, extra in (("gitter", {}), ("streuend", {"quer": "N"}), ("gleich", {"quer": "N"}), ("ungleich", {"qu": "klein"})):
        at = _fresh_app(netz=netz, a=str(C.A_MAX), eti="10", **extra)
        assert not at.error


def test_keine_stueck_nummern_und_planbegriffe_in_den_texten():
    at = _fresh_app()
    texte = " ".join([m.value for m in at.markdown] + [c.value for c in at.caption] + _verdikte(at))
    for wort in ("Stück ", "Phase 0", "Pilot", "Korrekturrunde", "trägt", "läuft lokal"):
        assert wort not in texte, wort
