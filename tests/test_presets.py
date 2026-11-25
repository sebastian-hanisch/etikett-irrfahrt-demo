"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, ausblendbare Regler."""

import pytest

import etk_constants as C
import etk_evaluation as E
import etk_netze as N
import etk_presets as P
import etk_szenario as S


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_valid():
    for name, preset in C.PRESETS.items():
        for key, wert in preset.items():
            spec = P.SETTING_SPECS[key]
            if spec.options is not None:
                assert wert in spec.options, (name, key)
            else:
                assert spec.lo <= wert <= spec.hi and (wert - spec.lo) % spec.step == 0, (name, key)


def test_default_preset_equals_the_default_settings():
    assert S.Settings(**C.PRESETS[next(iter(C.PRESETS))]) == S.Settings()
    assert S.Settings() == S.Settings(**{k: s.default for k, s in P.SETTING_SPECS.items()})


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_jeder_ausblendbare_regler_hat_kept_und_ist_bei_einem_netz_sichtbar():
    assert set(P.KEPT) == {k for sicht in P.SICHTBAR.values() for k in sicht}
    assert not set(P.KEPT) & set(P.IMMER)
    assert set(P.SICHTBAR) == set(C.NETZE)


def test_tuerschluessel_sind_gueltige_netze():
    for schluessel in C.TUER_SCHLUESSEL:
        assert N.hand_netz(N.tueren_aus_schluessel(schluessel)).n == 6
    assert "Drei-Türen-Variante: 0–3, 0–4, 1–3" == C.tuer_auswahl_text("03-04-13")
    assert C.tuer_auswahl_text("14") == "1 Tür: 1–4"


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_preset_zeigt_was_seine_hilfe_sagt(name):
    an = E.analysiere(S.Settings(**C.PRESETS[name]))
    if name == "Von Hand: eine Tür":
        assert an.falsch == 0 and an.offen == 0 and an.richtig_halb == 1
    elif name == "Von Hand: drei Türen":
        assert an.falsch == 2 and an.richtig_halb == 0.5 and an.richtig_mittel == 1 and (an.grad_a, an.grad_b) == (4, 2)
    elif name == "Gitterhallen: ½ kippt selten":
        assert not an.einseitig and an.richtig_halb >= 0.85 and (an.grad_a, an.grad_b) == (3, 4)
    elif name == "Streuende Grade: meistens gekippt":
        assert an.einseitig and an.klasse == "B" and (an.grad_a, an.grad_b) == (7, 11) and an.richtig_halb < 0.6
    elif name == "Gleicher Grad: flach, nicht gekippt":
        assert not an.einseitig and an.spanne < 0.1 and an.richtig_halb >= 0.99 and (an.grad_a, an.grad_b) == (9, 9)
    elif name == "Ungleiche Hallen 80/20":
        assert an.richtig_halb < 0.5


def test_preset_hilfe_nennt_die_nachbarzahlen_der_ziehung():
    an = E.analysiere(S.Settings(**C.PRESETS["Gitterhallen: ½ kippt selten"]))
    assert f"{an.grad_a} gegen {an.grad_b} Nachbarn" in C.PRESET_HELP["Gitterhallen: ½ kippt selten"]
