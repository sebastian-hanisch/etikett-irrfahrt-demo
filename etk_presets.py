"""Permalink (Begrenzen, Einrasten), Presets, ausblendbare Regler und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio).

Jeder Regler der Seitenleiste hat einen Eintrag in SETTING_SPECS. Regler, die je nach Netz ausgeblendet sind (KEPT), behalten ihren Wert unter einem zweiten
Schlüssel: Permalink und Preset legen ihn nur dort ab, und erst `seed_widget` setzt ihn unmittelbar vor dem Zeichnen (sonst zeigt der Regler später den
Mindestwert, während die App mit dem gesetzten Wert rechnet)."""

import random
from dataclasses import dataclass

import streamlit as st

import etk_constants as C
import etk_netze as N


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    options: tuple | None = None
    step: int = 1


_STANDARD = C.PRESETS[next(iter(C.PRESETS))]

SETTING_SPECS = {
    "netz": SettingSpec("netz", str, _STANDARD["netz"], options=C.NETZE),
    "tueren": SettingSpec("tueren", str, _STANDARD["tueren"], options=C.TUER_SCHLUESSEL),
    "la": SettingSpec("la", int, _STANDARD["la"], options=N.HAND_A),
    "lb": SettingSpec("lb", int, _STANDARD["lb"], options=N.HAND_B),
    "a": SettingSpec("a", int, _STANDARD["a"], C.A_MIN, C.A_MAX, step=C.A_STEP),
    "etiketten": SettingSpec("eti", int, _STANDARD["etiketten"], options=C.ETIKETTEN),
    "gtueren": SettingSpec("gt", str, _STANDARD["gtueren"], options=C.GTUEREN),
    "quer": SettingSpec("quer", str, _STANDARD["quer"], options=C.QUER),
    "quer_ung": SettingSpec("qu", str, _STANDARD["quer_ung"], options=C.QUER_UNGLEICH),
    "schwelle": SettingSpec("schwelle", str, _STANDARD["schwelle"], options=C.SCHWELLEN),
    "seed": SettingSpec("seed", int, _STANDARD["seed"], 0, C.SEED_MAX),
}
PRESET_KEYS = {key: key for key in SETTING_SPECS}
KEPT = {key: f"_kept_{key}" for key in ("tueren", "la", "lb", "a", "etiketten", "gtueren", "quer", "quer_ung")}
IMMER = ("netz", "schwelle", "seed")
SICHTBAR = {
    C.NETZ_HAND: ("tueren", "la", "lb"),
    C.NETZ_GITTER: ("a", "etiketten", "gtueren"),
    C.NETZ_STREUEND: ("a", "etiketten", "quer"),
    C.NETZ_GLEICH: ("a", "etiketten", "quer"),
    C.NETZ_UNGLEICH: ("a", "etiketten", "quer_ung"),
}


def relevante_schluessel(netz: str) -> tuple:
    return IMMER + SICHTBAR[netz]


def init_session_state_defaults():
    """Standardwerte für die Regler, die in jedem Lauf gezeichnet werden; ausblendbare Regler setzen ihren Wert erst beim Zeichnen (`seed_widget`)."""
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in KEPT and state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def aktueller_wert(state_key):
    """Wert eines Reglers, ob er gerade gezeichnet wird oder nicht."""
    spec = SETTING_SPECS[state_key]
    if state_key in st.session_state:
        return st.session_state[state_key]
    if state_key in KEPT:
        return st.session_state.get(KEPT[state_key], spec.default)
    return spec.default


def seed_widget(state_key, erlaubt: tuple | None = None, ersatz=None):
    """Vor dem Zeichnen eines ausblendbaren Reglers: fehlt sein Zustand, kommt der zuletzt gewählte (oder der Standard-) Wert; Werte, die es bei diesem Netz
    nicht gibt, werden durch `ersatz` ersetzt."""
    if state_key not in st.session_state:
        st.session_state[state_key] = st.session_state.get(KEPT[state_key], SETTING_SPECS[state_key].default)
    if erlaubt is not None and st.session_state[state_key] not in erlaubt:
        st.session_state[state_key] = ersatz


def merke(state_key):
    """Nach dem Zeichnen: den Wert unter KEPT sichern."""
    st.session_state[KEPT[state_key]] = st.session_state[state_key]


def setze(state_key, wert):
    """Einen Regler von außen setzen (Preset, Fall laden): ausblendbare Regler nur über KEPT."""
    if state_key in KEPT:
        st.session_state[KEPT[state_key]] = wert
        st.session_state.pop(state_key, None)
    else:
        st.session_state[state_key] = wert


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def _eingerastet(spec: SettingSpec, wert):
    """Wert auf Grenzen begrenzt und auf die Schrittweite eingerastet; unbekannte Auswahl gibt None."""
    if spec.options is not None:
        return wert if wert in spec.options else None
    if spec.step > 1:
        wert = spec.lo + round((wert - spec.lo) / spec.step) * spec.step
    if spec.lo is not None:
        wert = max(spec.lo, wert)
    if spec.hi is not None:
        wert = min(spec.hi, wert)
    return wert


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen (begrenzt bzw. verworfen)."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                wert = _eingerastet(spec, spec.caster(qp[spec.url_param]))
            except (ValueError, TypeError, OverflowError):
                continue
            if wert is not None:
                setze(state_key, wert)
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def e1_aus_hand(tueren: str, la: int, lb: int):
    """Experiment 1 auf den Fall eines Handpresets stellen (nur wenn das Netz dort angeboten wird)."""
    if tueren in C.E1_NETZE:
        frei = [x for x in range(6) if x not in (la, lb)]
        st.session_state.update({"e1_netz": tueren, "e1_a": la, "e1_b": lb, "e1_start": 3 if 3 in frei else frei[0]})


def apply_preset(name):
    preset = C.PRESETS[name]
    for key, state_key in PRESET_KEYS.items():
        if key in preset:
            setze(state_key, preset[key])
    if preset["netz"] == C.NETZ_HAND:
        e1_aus_hand(preset["tueren"], preset["la"], preset["lb"])


def aktives_preset():
    """Name des Presets, dessen Werte den aktuellen Einstellungen entsprechen, sonst None. Verglichen werden die Regler, die beim Netz des Presets sichtbar
    sind (ausgeblendete haben dort keine Wirkung)."""
    for name, preset in C.PRESETS.items():
        if all(aktueller_wert(k) == preset.get(k, SETTING_SPECS[k].default) for k in relevante_schluessel(preset["netz"])):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed"] = random.randint(0, C.SEED_MAX)


def lade_fall(tueren: str, la: int, lb: int):
    """Experiment 5: einen Handfall in die Hauptansicht laden."""
    setze("netz", C.NETZ_HAND)
    setze("tueren", tueren)
    setze("la", la)
    setze("lb", lb)
    e1_aus_hand(tueren, la, lb)
