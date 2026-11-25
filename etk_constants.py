"""Konstanten: Regler-Grenzen, Netze, Texte der Auswahl, Farben und Presets."""

import etk_netze as N

NETZ_HAND = "hand"
NETZ_GITTER = "gitter"
NETZ_STREUEND = "streuend"
NETZ_GLEICH = "gleich"
NETZ_UNGLEICH = "ungleich"
NETZE = (NETZ_HAND, NETZ_GITTER, NETZ_STREUEND, NETZ_GLEICH, NETZ_UNGLEICH)
NETZ_TEXT = {
    NETZ_HAND: "Zwei Hallen von Hand (6 Plätze)",
    NETZ_GITTER: "Gitterhallen",
    NETZ_STREUEND: "Zufallshallen, streuende Grade",
    NETZ_GLEICH: "Zufallshallen, gleicher Grad",
    NETZ_UNGLEICH: "Ungleiche Zufallshallen 80/20",
}

# Hallenseite a: a² Plätze je Halle (gerade Werte, damit bei gleichem Grad die Gradsumme jeder Halle gerade ist). Am Maximum 2·28² = 1 568 Plätze.
A_MIN, A_MAX, A_STEP, DEFAULT_A = 6, 28, 2, 20
ETIKETTEN = (1, 3, 10)
GTUEREN = ("1", "a")
GTUEREN_TEXT = {"1": "eine Tür (Zeile a // 2)", "a": "a Türen, gleichmäßig verteilt"}
QUER = ("1", "a", "viertel", "N")
QUER_GLEICH = ("a", "viertel", "N")
QUER_UNGLEICH = ("a", "klein")
QUER_TEXT = {"1": "eine", "a": "a", "viertel": "etwa ein Viertel der Plätze je Halle", "N": "so viele wie Plätze je Halle", "klein": "so viele wie die kleine Halle Plätze hat"}
SCHWELLEN = ("halb", "mittel")
SCHWELLE_TEXT = {"halb": "½", "mittel": "am Mittel der Werte"}

TUER_SCHLUESSEL = N.alle_schluessel()


def tuer_auswahl_text(schluessel: str) -> str:
    tueren = N.tueren_aus_schluessel(schluessel)
    vorn = {N.tuer_schluessel(N.EINE_TUER): "eine Tür: ", N.tuer_schluessel(N.ZWEI_TUEREN): "zwei Türen: ", N.tuer_schluessel(N.DREI_TUEREN): "Drei-Türen-Variante: "}
    wort = "Tür" if len(tueren) == 1 else "Türen"
    return vorn.get(schluessel, f"{len(tueren)} {wort}: ") + N.tuer_text(tueren)


SEED_MAX, DEFAULT_SEED = 999999, 7          # kleinster Seed ab 1, bei dem jedes erzeugte Preset den häufigsten Fall seiner Messzelle zeigt (tools/PRESET_SWEEP.md)

# Experiment 1
E1_NETZE = (N.tuer_schluessel(N.EINE_TUER), N.tuer_schluessel(N.ZWEI_TUEREN), N.tuer_schluessel(N.DREI_TUEREN))
E1_LAEUFE_MIN, E1_LAEUFE_MAX, E1_LAEUFE_STEP, E1_LAEUFE_DEFAULT = 100, 20000, 100, 2000
E1_RUNDEN_MAX, E1_RUNDEN_DEFAULT = 60, 5
E1_DEFAULT = {"e1_netz": N.tuer_schluessel(N.DREI_TUEREN), "e1_a": 0, "e1_b": 5, "e1_start": 3}

# Experiment 2
E2_A = (10, 20, 40)

COLOR_A = "#2166ac"        # Klasse A (linke Halle)
COLOR_B = "#b2182b"        # Klasse B (rechte Halle)
COLOR_FALSCH = "#000000"
COLOR_OFFEN = "#e69f00"
COLOR_HALB = "#444444"
COLOR_MITTEL = "#2F6B65"

_BASIS = {"netz": NETZ_HAND, "tueren": "23", "la": 0, "lb": 4, "a": DEFAULT_A, "etiketten": 1, "gtueren": "a", "quer": "viertel", "quer_ung": "klein",
          "schwelle": "halb", "seed": DEFAULT_SEED}


def _preset(**kw) -> dict:
    return {**_BASIS, **kw}


PRESETS = {
    "Von Hand: eine Tür": _preset(),
    "Von Hand: drei Türen": _preset(tueren="03-04-13", la=0, lb=5),
    "Gitterhallen: ½ kippt selten": _preset(netz=NETZ_GITTER),
    "Streuende Grade: meistens gekippt": _preset(netz=NETZ_STREUEND),
    "Gleicher Grad: flach, nicht gekippt": _preset(netz=NETZ_GLEICH),
    "Ungleiche Hallen 80/20": _preset(netz=NETZ_UNGLEICH),
}
PRESET_HELP = {
    "Von Hand: eine Tür": "Zwei Dreiecke mit der Tür 2–3, Etikett A auf Platz 0, B auf Platz 4: die Werte lassen sich nachrechnen, mit Schwelle ½ ist jeder Platz richtig.",
    "Von Hand: drei Türen": "Türen 0–3, 0–4 und 1–3: A hat vier, B zwei Nachbarn. Mit Schwelle ½ sind zwei von vier freien Plätzen falsch, mit der Schwelle am Mittel keiner.",
    "Gitterhallen: ½ kippt selten": "Zwei Gitter 20×20 mit 20 gleichmäßig verteilten Türen, ein Etikett je Halle: in dieser Ziehung 3 gegen 4 Nachbarn, trotzdem nicht gekippt.",
    "Streuende Grade: meistens gekippt": "Zufallshallen mit 800 Plätzen und 100 Querkanten: mit Schwelle ½ bekommen in dieser Ziehung fast alle die Klasse des Etiketts mit mehr Nachbarn.",
    "Gleicher Grad: flach, nicht gekippt": "Wie oben, aber jeder Platz hat genau 9 Nachbarn: die Werte sind ebenso flach, in dieser Ziehung kippt nichts.",
    "Ungleiche Hallen 80/20": "640 gegen 160 Plätze mit 160 Querkanten, ein Etikett je Halle: die Schwelle ½ trifft in dieser Ziehung schlecht.",
}
