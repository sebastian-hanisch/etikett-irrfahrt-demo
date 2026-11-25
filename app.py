"""Welches Etikett trifft die Irrfahrt zuerst? - Lernen mit wenigen Etiketten auf Netzen - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Auf einem Netz haben wenige Plätze ein Etikett (Klasse A oder B). Jeder andere Platz bekommt den Wert f: die Wahrscheinlichkeit, dass die Irrfahrt von dort zuerst
ein Etikett A trifft. Die Demo zeigt, wann die Einteilung mit der Schwelle ½ kippt, welche anderen Schwellen und Verfahren es gibt und was man dafür wissen muss.
Aufbau und Regeln stehen im DEMO-PLAYBOOK.md (§2).

Lauffähig mit: streamlit run app.py
"""

import numpy as np
import streamlit as st

import etk_constants as C
import etk_daten as D
import etk_evaluation as E
import etk_hand as HA
import etk_messung as M
import etk_netze as N
import etk_szenario as S
import etk_visualization as VIS
import etk_zufallshallen as Z
from etk_layout import dunkles_design, kopf_css
from etk_presets import (
    aktueller_wert,
    bounds,
    init_session_state_defaults,
    lade_fall,
    load_permalink_settings,
    merke,
    randomize_seed,
    seed_widget,
    sidebar_presets,
    sync_query_params,
)

st.set_page_config(page_title="Welches Etikett zuerst? – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _ansicht(einst):
    return E.analysiere(einst)


@st.cache_data(show_spinner=False)
def _e1(tueren, ea, eb, start, laeufe, runden, seed):
    return E.e1_rechnung(tueren, ea, eb, start, laeufe, runden, seed)


@st.cache_data(show_spinner=False)
def _e2(bauart, a, stufe, seed, gezielt):
    return E.e2_live(bauart, a, stufe, seed, gezielt)


@st.cache_data(show_spinner=False)
def _zaehlungen():
    return [HA.zaehlung(k) for k in (1, 2, 3)]


@st.cache_data(show_spinner=False)
def _faelle(anzahl):
    return HA.alle_faelle(anzahl)


@st.cache_data(show_spinner=False)
def _drei(einst):
    return E.drei_verfahren(E.analysiere(einst))


@st.cache_data(show_spinner=False)
def _daten():
    return D.laden()


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in etk_layout.py).
st.html(kopf_css(dunkles_design()))
st.html('<style>[data-testid="stMarkdownContainer"] table { display: block; overflow-x: auto; max-width: 100%; }</style>')   # breite Tabellen scrollen auf dem Telefon
with st.container(key="kopf"):
    st.title("🏷️ Welches Etikett trifft die Irrfahrt zuerst? – Lernen mit wenigen Etiketten auf Netzen")
st.markdown(
    """
Die Demo „Trefferzeit“ fragt, wie viele Schritte die Irrfahrt im Mittel bis zu einem Ziel braucht. Diese Demo setzt auf dem Netz **zwei Ziele mit verschiedenen
Etiketten** und fragt, **welches die Irrfahrt zuerst trifft**. Die Wahrscheinlichkeit, von einem Platz aus zuerst Etikett A zu treffen, ist der Wert **f** des Platzes
(die **harmonische Lösung**); aus ihr wird mit einer **Schwelle** eine Einteilung in zwei Klassen. **Flach ist noch nicht gekippt:** Werden die Werte flach und haben
die zwei Etikettplätze verschieden viele Nachbarn, landen mit der Schwelle ½ oft fast alle bei dem mit mehr Nachbarn (gemessen auf zufällig verdrahteten Hallen).
Bei sehr vielen Querkanten schützt auch gleicher Grad nicht sicher.

Weiter unten: **❓ Kernfragen**, fünf **🔬 Experimente**, **🚧 Wo die Annahmen enden** und die Expander **⚠️ Annahmen, Grenzen und bekannte Probleme** und
**📐 Mathematische Formulierung**.
"""
)

with st.expander("So funktioniert die Ausbreitung der Etiketten", expanded=True):
    st.markdown(
        """
1. **Etiketten.** Wenige Plätze eines Netzes sind beschriftet, mit A (Wert 1) oder B (Wert 0). Gesucht ist die Klasse aller übrigen Plätze.
2. **Mittelwert der Nachbarn.** Jeder unbeschriftete Platz bekommt als Wert f den Durchschnitt der Werte seiner Nachbarn; die Etiketten bleiben fest. Dafür gibt es
   genau eine Lösung, wenn jeder Teil des Netzes ein Etikett enthält.
3. **Irrfahrt.** f(x) ist die Wahrscheinlichkeit, dass die Irrfahrt ab x (jeder Nachbar gleich wahrscheinlich) zuerst ein Etikett A trifft.
4. **Schwelle.** Mit der Schwelle ½ bekommt ein Platz die Klasse A, wenn f über ½ liegt. **Gekippt** heißt hier: mindestens 90 % der unbeschrifteten Plätze bekommen
   dieselbe Klasse.
5. **Netze.** Zwei Hallen (die Klasse ist die Halle): **von Hand** (zwei Dreiecke mit ein bis drei Türen), **Gitterhallen** und zwei Sorten **Zufallshallen**, mit
   streuenden Graden oder mit gleich vielen Nachbarn für jeden Platz. Die Hallen sind eine Kulisse; ein Einsatz in der Praxis ist nicht belegt.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("🧩 Netz")
    netz = st.selectbox("Netz", C.NETZE, key="netz", format_func=C.NETZ_TEXT.get,
                        help="Zwei Hallen zum Nachrechnen, zwei Gitter mit Türen oder zwei zufällig verdrahtete Hallen. Die linke Halle ist Klasse A, die rechte Klasse B.")
    if netz == C.NETZ_HAND:
        seed_widget("tueren")
        st.selectbox("Türen zwischen den Dreiecken", C.TUER_SCHLUESSEL, key="tueren", format_func=C.tuer_auswahl_text,
                     help="Ein bis drei der neun möglichen Kanten zwischen den Dreiecken {0, 1, 2} und {3, 4, 5}.")
        merke("tueren")
        seed_widget("la")
        st.selectbox("Etikettplatz A (linke Halle)", N.HAND_A, key="la", help="Dieser Platz bekommt den Wert 1.")
        merke("la")
        seed_widget("lb")
        st.selectbox("Etikettplatz B (rechte Halle)", N.HAND_B, key="lb", help="Dieser Platz bekommt den Wert 0.")
        merke("lb")
    else:
        seed_widget("a")
        st.slider("Hallenseite a", *bounds("a"), step=C.A_STEP, key="a",
                  help="a² Plätze je Halle (bei den ungleichen Hallen zusammen 2a², davon 80 % in der großen Halle). Gerade Werte, damit bei gleichem Grad die Zahl der Anschlüsse je Halle aufgeht.")
        merke("a")
        seed_widget("etiketten")
        st.radio("Etiketten je Halle", C.ETIKETTEN, key="etiketten", horizontal=True, help="So viele Plätze je Halle sind beschriftet; sie werden gleichverteilt gezogen.")
        merke("etiketten")
        if netz == C.NETZ_GITTER:
            seed_widget("gtueren")
            st.radio("Türen", C.GTUEREN, key="gtueren", format_func=C.GTUEREN_TEXT.get,
                     help="a Türen heißt: in den Zeilen floor((i + 0,5)·a / k) für i = 0 … k−1 (Netzfamilie „k gleichmäßig verteilte Türen“). Mit a Türen bilden die zwei Hallen ein einziges Rechteck a × 2a.")
            merke("gtueren")
        elif netz == C.NETZ_UNGLEICH:
            seed_widget("quer_ung")
            st.radio("Querkanten", C.QUER_UNGLEICH, key="quer_ung", format_func=C.QUER_TEXT.get,
                     help="Zahl der Kanten zwischen den beiden Hallen: a oder so viele, wie die kleine Halle Plätze hat (bei a = 20 sind das 160).")
            merke("quer_ung")
        else:
            optionen = C.QUER if netz == C.NETZ_STREUEND else C.QUER_GLEICH
            seed_widget("quer", erlaubt=optionen, ersatz="a")
            st.radio("Querkanten", optionen, key="quer", format_func=C.QUER_TEXT.get,
                     help="Zahl der Kanten zwischen den beiden Hallen; „etwa ein Viertel“ ist die gerade Zahl nächst a²/4. Eine einzelne Querkante gibt es nur bei streuenden Graden (bei gleichem Grad ginge die Gradsumme je Halle nicht auf).")
            merke("quer")
    st.header("⚖️ Schwelle")
    st.radio("Schwelle für die Karte und das Verdikt", C.SCHWELLEN, key="schwelle", format_func=C.SCHWELLE_TEXT.get,
             help="Mit ½ weiß die Regel nichts über die Anteile; die Schwelle am Mittel der Werte nimmt an, dass beide Klassen gleich groß sind. Unten stehen beide Trefferquoten.")
    st.number_input("Zufalls-Seed", *bounds("seed"), key="seed", step=1,
                    help="Steuert bei Zufallshallen die Verdrahtung, bei allen erzeugten Netzen die Etikettziehung, in den Experimenten 1 und 2 die gezeigten Zufallsläufe.")
    st.button("🎲 Neuen Zufalls-Seed ziehen", width="stretch", on_click=randomize_seed)

werte_jetzt = {key: aktueller_wert(key) for key in ("netz", "tueren", "la", "lb", "a", "etiketten", "gtueren", "quer", "quer_ung", "schwelle", "seed")}
sync_query_params(werte_jetzt)
einst = S.Settings(netz=werte_jetzt["netz"], tueren=werte_jetzt["tueren"], la=int(werte_jetzt["la"]), lb=int(werte_jetzt["lb"]), a=int(werte_jetzt["a"]),
                   etiketten=int(werte_jetzt["etiketten"]), gtueren=werte_jetzt["gtueren"], quer=werte_jetzt["quer"], quer_ung=werte_jetzt["quer_ung"],
                   schwelle=werte_jetzt["schwelle"], seed=int(werte_jetzt["seed"]))

daten = _daten()

# --- Ergebnis: eine Instanz --------------------------------------------------------------------------------------------------------------------

with st.spinner("Rechne die Werte f …"):
    an = _ansicht(einst)
sz = an.szene
g = sz.g
st.markdown("## 🎯 Werte und Schwellen auf dem Netz")
n_frei = int(an.maske.sum())
st.caption(f"{g.name}: {E.ganz(g.n)} Plätze, {E.ganz(sz.A.nnz // 2)} Verbindungen, davon {E.ganz(sz.m_quer)} zwischen den Hallen; {len(sz.etiketten)} beschriftet, "
           f"{E.ganz(n_frei)} unbeschriftet.")
m1, m2, m3, m4 = st.columns(4)
m1.metric("richtig mit ½", E.prozent(an.richtig_halb), help="Anteil der unbeschrifteten Plätze, die die Klasse ihrer Halle bekommen; genau auf der Schwelle zählt halb.")
m2.metric("richtig am Mittel",E.prozent(an.richtig_mittel), help="Schwelle am Mittel der Werte aller unbeschrifteten Plätze.")
m3.metric("Spanne der Werte", E.de(an.spanne), help="95-%-Quantil minus 5-%-Quantil von f an den unbeschrifteten Plätzen. Kleine Spanne: die Werte sind flach.")
m4.metric(f"an A (Schwelle {E.schwellen_wort(an.schwelle)})", E.prozent(an.anteil_a), help="Anteil der unbeschrifteten Plätze, die Klasse A bekommen.")
art, text = E.verdict_ansicht(an.schwelle, einst.netz == C.NETZ_HAND, an.einseitig, an.klasse, an.grad_a, an.grad_b, len(sz.etiketten) // 2, an.anteil_a,
                              an.richtig_halb if an.schwelle == "halb" else an.richtig_mittel, n_frei, an.falsch, an.offen)
getattr(st, art)(text)
richtig_je = np.where(sz.halle == 0, an.p, 1.0 - an.p)
falsch = np.flatnonzero((richtig_je == 0.0) & an.maske)
offen = np.flatnonzero((an.p == 0.5) & an.maske)
if an.brueche is not None:
    knotentext = [E.bruch(x) for x in an.brueche]
    hover = [f"Platz {i}: f = {E.bruch(an.brueche[i])}, {int(an.grad[i])} Nachbarn" for i in range(g.n)]
else:
    knotentext = None
    hover = [f"{g.knoten[i]}: f = {E.de(an.f[i], 4)}, {int(an.grad[i])} Nachbarn" for i in range(g.n)]
karte_art = st.radio("Karte zeigt", ("f", "klasse"), key="karte_art", horizontal=True,
                     format_func={"f": "die Werte f", "klasse": "die Klasse mit der gewählten Schwelle"}.get)
st.plotly_chart(VIS.karte(g, sz.halle, an.f if karte_art == "f" else an.p, sz.etiketten, sz.y, an.grad, kanten=sz.kanten_zeigen, falsch=falsch, offen=offen,
                          knotentext=knotentext, hover=hover, farbtitel="f" if karte_art == "f" else "Klasse: 1 = A, 0 = B"),
                width="stretch", key="hauptkarte")
st.caption(("Farbe: Wert f (blau nahe 1, also eher A; rot nahe 0, eher B)." if karte_art == "f"
            else f"Farbe: Klasse mit der Schwelle {E.schwellen_wort(an.schwelle)} (blau A, rot B; genau auf der Schwelle hell). Falsch ist ein Platz, dessen Farbe nicht zu seiner Halle passt.")
           + " Gestrichelte Rahmen: die wahren Hallen. Kräftige Ringe: Etikettplätze."
           + (" Schwarze Ringe: mit der gewählten Schwelle falsch eingeteilt, orange Ringe: genau auf der Schwelle." if g.n <= VIS.RINGE_BIS else "")
           + (" Bei den Zufallshallen sind nur die Kanten zwischen den Hallen gezeichnet; die Lage der Plätze innerhalb einer Halle hat keine Bedeutung." if sz.nur_quer else ""))
st.plotly_chart(VIS.histogramm(an.f[an.maske], an.mittel), width="stretch", key="hauptfigur")
st.caption(f"Histogramm von f; gestrichelt die Schwelle ½, durchgezogen die Schwelle am Mittel ({E.de(an.mittel)}).")

# --- Kernfragen --------------------------------------------------------------------------------------------------------------------------------

st.markdown("---")
st.markdown("## ❓ Kernfragen")
st.markdown("**1. Wen trifft die Irrfahrt ab hier zuerst?**")
st.markdown(E.kurz_wen(an))
st.markdown("**2. Warum bekommen manchmal fast alle dieselbe Klasse?**")
st.markdown(E.kurz_warum(an, daten))
st.markdown("**3. Was hilft, und was muss man dafür wissen?**")
st.markdown(E.kurz_hilft())
st.caption("Die Antworten 1 und 2 beziehen sich auf die Instanz oben, die Messreihen auf die in den Experimenten genannten Netze.")
st.markdown("---")

# --- Experiment 1 --------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1: Drei Wege, eine Zahl")
st.markdown("Denselben Wert f kann man auf drei Wegen bekommen: **lösen** (Gleichungssystem, hier in Brüchen), **Irrfahrten zählen** und **ausbreiten und festhalten** "
            "(jeder freie Platz nimmt wiederholt das Mittel seiner Nachbarn, die Etiketten bleiben fest, Start 0).")
for key, wert in C.E1_DEFAULT.items():
    st.session_state.setdefault(key, wert)
st.radio("Handnetz", C.E1_NETZE, key="e1_netz", format_func=C.tuer_auswahl_text, horizontal=True)
c1, c2, c3 = st.columns(3)
c1.selectbox("Etikett A", N.HAND_A, key="e1_a")
c2.selectbox("Etikett B", N.HAND_B, key="e1_b")
c3.selectbox("Startplatz", range(6), key="e1_start")
st.session_state.setdefault("e1_laeufe", C.E1_LAEUFE_DEFAULT)
st.session_state.setdefault("e1_runden", C.E1_RUNDEN_DEFAULT)
s1, s2 = st.columns(2)
s1.slider("Zahl der Irrfahrten", C.E1_LAEUFE_MIN, C.E1_LAEUFE_MAX, step=C.E1_LAEUFE_STEP, key="e1_laeufe")
s2.slider("Runden r beim Ausbreiten", 0, C.E1_RUNDEN_MAX, key="e1_runden")
ea, eb, start = int(st.session_state["e1_a"]), int(st.session_state["e1_b"]), int(st.session_state["e1_start"])
laeufe, runden = int(st.session_state["e1_laeufe"]), int(st.session_state["e1_runden"])
e1 = _e1(st.session_state["e1_netz"], ea, eb, start, laeufe, runden, einst.seed)
wert = e1["brueche"][start]
r1, r2, r3 = st.columns(3)
r1.metric("1. Gleichungssystem", E.bruch(wert), help="Exakt, in Brüchen.")
r2.metric(f"2. Anteil bei {E.ganz(laeufe)} Irrfahrten", E.prozent(e1["anteil"]),
          help=f"Anteil der Läufe, die zuerst A treffen. Streubreite ±1,96 Standardfehler: ±{E.prozent(1.96 * e1['se_gemessen'])}.")
r3.metric(f"3. nach {runden} Runden", E.de(float(e1["verlauf"][runden][start]), 4), help="Ausbreiten und festhalten, Start 0 an den freien Plätzen.")
art, text = E.verdict_e1(start, wert, e1["anteil"], laeufe, start == ea, start == eb)
getattr(st, art)(text)
if e1["offen"]:
    st.warning(f"{E.ganz(e1['offen'])} Läufe hatten nach der Höchstschrittzahl noch kein Etikett getroffen.")
e1_grad = N.grade(e1["g"])
st.plotly_chart(VIS.karte(e1["g"], np.array([0, 0, 0, 1, 1, 1]), [float(x) for x in e1["brueche"]], [ea, eb], [1.0, 0.0], e1_grad,
                          knotentext=[E.bruch(x) for x in e1["brueche"]], farbtitel="Spannung", hover=[f"Platz {i}: {E.bruch(x)}" for i, x in enumerate(e1["brueche"])]),
                width="stretch", key="e1_karte")
st.caption("Die Farbe heißt hier „Spannung“: Liegt A auf 1 und B auf 0 und hat jede Kante denselben Widerstand, so ist die Spannung an jedem Platz genau f (Zhu u. a. 2003, "
           "§3.1). Das ist **dasselbe Gleichungssystem** und kein eigener vierter Weg.")
st.plotly_chart(VIS.verlauf_ausbreiten(e1["verlauf"], float(wert), start), width="stretch", key="e1_verlauf")
st.dataframe([{"Platz": i, "exakt": E.bruch(e1["brueche"][i]), "exakt (Dezimal)": E.de(float(e1["brueche"][i]), 4),
               f"nach {runden} Runden": E.de(float(e1["verlauf"][runden][i]), 4)} for i in range(6)], hide_index=True, width="stretch")
fest = {ea: 1, eb: 0}
st.caption(f"Bis der größte Fehler des Ausbreitens höchstens 0,001 ist, braucht dieser Fall **{HA.runden_bis(e1['g'], fest)} Runden**. Die Irrfahrten hängen am "
           "Zufalls-Seed der Seitenleiste.")

st.markdown("---")

# --- Experiment 2 --------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Flach ist noch nicht gekippt")
st.markdown("Zwei Bauarten von **Zufallshallen** mit gleich vielen Querkanten und fast gleich vielen Kanten (der mittlere Grad unterscheidet sich in den Messreihen um höchstens 0,26); "
            "verschieden ist die Gradverteilung, und bei gleichem Grad verbinden die Querkanten je verschiedene Plätze paarweise. Ein Etikett je Halle.")
st.session_state.setdefault("e2_a", 20)
st.session_state.setdefault("e2_quer", "viertel")
c1, c2 = st.columns(2)
c1.radio("Plätze zusammen", C.E2_A, key="e2_a", horizontal=True, format_func=lambda a: E.ganz(2 * a * a))
quer_texte = {s: f"{C.QUER_TEXT[s]} ({E.ganz(Z.querkanten_zahl(s, int(st.session_state['e2_a'])))})" for s in C.QUER}
c2.radio("Querkanten", C.QUER, key="e2_quer", horizontal=True, format_func=quer_texte.get)
gezielt = st.toggle("Nur Ziehungen mit gleich vielen Nachbarn an beiden Etikettplätzen", key="e2_gezielt",
                    help="Bei streuenden Graden werden Etikettpaare verworfen, bis beide Plätze gleich viele Nachbarn haben. Bei gleichem Grad gilt das ohnehin.")
a2, q2 = int(st.session_state["e2_a"]), st.session_state["e2_quer"]
zs = D.kipp(daten, "streuend", a2, q2)
zg = D.kipp(daten, "gleich", a2, q2)
spalten = st.columns(2)
for spalte, bauart, zelle, titel in ((spalten[0], "streuend", zs, "Streuende Grade"), (spalten[1], "gleich", zg, "Gleicher Grad")):
    with spalte:
        st.markdown(f"**{titel}**")
        if zelle is None:
            st.info("Mit nur einer Querkante gibt es diese Bauart nicht (die Gradsumme je Halle wäre ungerade).")
            continue
        with st.spinner("Rechne eine Ziehung …"):
            lauf = _e2(bauart, a2, q2, einst.seed, gezielt and bauart == "streuend")
        if lauf is None:
            st.info("In diesem Netz haben keine zwei Plätze aus verschiedenen Hallen gleich viele Nachbarn.")
        else:
            st.markdown(f"Diese Ziehung: Etikettplätze mit **{lauf['grad_a']}** (A) und **{lauf['grad_b']}** (B) Nachbarn; Spanne **{E.de(lauf['spanne'], 4)}**; "
                        f"{'**gekippt** zu Klasse ' + lauf['klasse'] if lauf['einseitig'] else 'nicht gekippt'}; richtig mit ½ {E.prozent(lauf['halb'])}.")
            st.plotly_chart(VIS.histogramm(lauf["f"][lauf["maske"]], lauf["mittel_wert"], 220, beschriften=False), width="stretch", key=f"e2_hist_{bauart}")
        teil = zelle["gezielt"] if (gezielt and bauart == "streuend") else zelle["alle"]
        st.markdown(
            f"""
| Messreihe ({E.ganz(teil['ziehungen'])} Ziehungen) | Wert |
|---|---|
| gekippt | {teil['einseitig']} von {teil['ziehungen']} |
| richtig mit ½: Mittel / Median | {E.de(teil['halb_mittel'])} / {E.de(teil['halb_median'])} |
| richtig mit der Schwelle am Mittel | {E.de(teil['mittel_mittel'])} |
| Spektralschnitt | {E.de(teil['spektral_mittel'])} |
| Spanne der Werte (Median) | {E.de(teil['spanne_median'], 4)} |
| AUC von f (Mittel) | {E.de(teil['auc_mittel'])} |
"""
        )
st.caption(f"Je Zelle {M.NETZE_JE_ZELLE} Netze mit je {M.ZIEHUNGEN_JE_NETZ} Ziehungen, vorgerechnet; die gezielten Ziehungen sind eine eigene Reihe. AUC (Fläche unter "
           "der ROC-Kurve): Anteil der Paare aus je einem Platz beider Hallen, die f richtig ordnet. Die einzelne Ziehung darüber hängt am Zufalls-Seed der Seitenleiste.")
art, text = E.verdict_e2(zs, zg, gezielt)
getattr(st, art)(text)
vorbehalt_gezielt = [(2 * a * a, Z.querkanten_zahl(s, a), D.kipp(daten, "streuend", a, s)["gezielt"]["einseitig"], D.kipp(daten, "streuend", a, s)["gezielt"]["ziehungen"])
                     for a, s in ((20, "N"), (40, "viertel"), (40, "N"))]
vorbehalt = E.verdict_vorbehalt(D.kipp(daten, "gleich", 40, "N"), D.kipp(daten, "gleich", 56, "N"), vorbehalt_gezielt)
if q2 == "N":
    st.warning("**Wo gleicher Grad nicht mehr schützt**\n\n" + vorbehalt)
else:
    with st.expander("Wo gleicher Grad nicht mehr schützt"):
        st.markdown(vorbehalt)
gz = D.gitter(daten, a2, a2)["alle"]
st.markdown(f"**Zum Vergleich Gitterhallen** ({E.ganz(2 * a2 * a2)} Plätze, {a2} gleichmäßig verteilte Türen, die Etikettplätze haben 2 bis 4 Nachbarn): "
            f"{gz['einseitig']} von {gz['ziehungen']} Ziehungen gekippt, richtig mit ½ im Mittel {E.de(gz['halb_mittel'])}, Spanne im Median {E.de(gz['spanne_median'], 2)}. "
            "Dort bleiben die Werte bis zu dieser Größe weit gestreut. Über 6 272 Plätze hinaus ist nicht gemessen.")
with st.expander("Der Klumpen von Hand: flach, aber nicht immer gekippt"):
    st.markdown("Ein Netz zum Nachrechnen: m unbeschriftete Plätze, **alle paarweise verbunden**; Etikett A hängt an a davon, Etikett B an b anderen. Hier sind a und b "
                "zugleich die Nachbarzahlen der Etiketten. Aus den drei Symmetriegleichungen folgt für a, b ≥ 1 und m ≥ a + b: Die übrigen Plätze haben genau a/(a+b), "
                "und die Nachbarn von A und B liegen genau 1/(m+1) auseinander.")
    zeilen = []
    for a_k, b_k in ((3, 1), (2, 2)):
        for m in (10, 100, 1000):
            w = HA.klumpen_werte(m, a_k, b_k)
            zeilen.append({"Anschlüsse A : B": f"{a_k} : {b_k}", "m": m, "Nachbarn von A": E.bruch(w["x"]), "Nachbarn von B": E.bruch(w["y"]),
                           "übrige": E.bruch(w["z"]), "Abstand": E.bruch(w["x"] - w["y"])})
    st.dataframe(zeilen, hide_index=True, width="stretch")
    st.markdown("Bei **3 : 1** liegen alle Werte über ½: mit der Schwelle ½ bekommen alle Klasse A, obwohl B sein Etikett hat. Die Schwelle am Mittel liegt dann bei 3/4: "
                "sie trennt die Nachbarn von A und B, die übrigen liegen genau auf ihr. Bei **2 : 2** sind die Werte ebenso flach, aber die übrigen Plätze liegen genau "
                "auf ½ und die Nachbarn von A und B auf verschiedenen Seiten: nichts kippt.")

st.markdown("---")

# --- Experiment 3 --------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Die zweite Schwelle und ihr Preis")
st.markdown("Die Schwelle am Mittel nimmt an, dass beide Klassen gleich groß sind. Wer den wahren Anteil kennt, kann ihn einsetzen: in die Formel **CMN** (class mass "
            "normalization, Zhu u. a. 2003, §4) oder in eine **Anteilsschwelle** (die obersten q der Werte bekommen Klasse A). Gemessen auf Zufallshallen mit streuenden Graden "
            "und 160 Querkanten.")
st.session_state.setdefault("e3_anteil", "80/20")
st.session_state.setdefault("e3_je", 1)
c1, c2 = st.columns(2)
c1.radio("Hallengrößen", ("50/50", "80/20"), key="e3_anteil", horizontal=True, help="50/50: 400 + 400 Plätze. 80/20: 640 + 160 Plätze; die große Halle ist Klasse A.")
c2.radio("Etiketten je Halle ", C.ETIKETTEN, key="e3_je", horizontal=True)
anteil, je3 = st.session_state["e3_anteil"], int(st.session_state["e3_je"])
z3 = D.gegner(daten, "ungleich" if anteil == "80/20" else "gleich_gross")
st.dataframe(E.e3_zeilen(z3, je3), hide_index=True, width="stretch")
st.caption(f"{z3['netze']} Netze mit je {z3['ziehungen_je_netz']} Ziehungen. „Mittel der Trefferanteile je Klasse“ wiegt beide Klassen gleich. Die Zeile „label spreading, CMN“ ist "
           "dieselbe Formel auf label spreading (α auf eigenen Netzen abgestimmt).")
art, text = E.verdict_e3(z3, je3, anteil)
getattr(st, art)(text)
with st.expander("Warum CMN hier kippen kann: ein Rechenbeispiel"):
    drei = HA.fall(N.DREI_TUEREN, 0, 5)
    tau34 = (1 - 0.75) * float(drei["mittel"]) / (0.75 * (1 - float(drei["mittel"])) + 0.25 * float(drei["mittel"]))
    st.markdown(f"Drei-Türen-Netz, Etiketten auf 0 und 5: Das Mittel der vier freien Werte ist {E.bruch(drei['mittel'])}. Wählt man in CMN den Anteil q = ¾, so liegt die "
                f"zugehörige Schwelle bei **47/102** ({E.de(tau34, 4)}), und alle vier freien Plätze gehen an A. Allgemein gilt: Sind alle unbeschrifteten Werte gleich m, "
                "vergibt CMN die Klasse A **genau dann an alle, wenn q > ½**, gleich wie groß m zwischen 0 und 1 ist. Dieses Beispiel ist Rechnung, nicht die Erklärung jeder Zeile der Tabelle.")

st.markdown("---")

# --- Experiment 4 --------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4: Gegen die Gegner")
st.markdown("**label spreading** (Zhou u. a. 2003) breitet die Etiketten mit einem Dämpfungsfaktor α aus, einmal **roh** (die größere Spalte gewinnt) und einmal mit "
            "**derselben Massennormierung** wie CMN bei q = ½. **Nächstes Etikett**: die Klasse des Etiketts mit den wenigsten Schritten. **Spektralschnitt**: zwei Gruppen nach "
            "dem Vorzeichen des zweiten Eigenvektors der normierten Laplace-Matrix, die Etiketten benennen die Gruppen nur (dazu die Demos „Spektrale Schnitte“ und "
            "„Spectral Clustering“ des Portfolios).")
st.session_state.setdefault("e4_netz", "streuend_viel")
st.session_state.setdefault("e4_je", 1)
st.selectbox("Netz der Messreihe", M.GEGNER_VIER, key="e4_netz", format_func=M.GEGNER_TEXT.get)
st.radio("Etiketten je Halle  ", C.ETIKETTEN, key="e4_je", horizontal=True)
n4, je4 = st.session_state["e4_netz"], int(st.session_state["e4_je"])
z4 = D.gegner(daten, n4)
st.dataframe(E.e4_zeilen(z4, je4), hide_index=True, width="stretch")
sat = z4["je"][str(je4)]["saettigung_ls_norm"]
if M.GEGNER_NETZE[n4][1] == "gitter":
    messplan = f"Ein Netz mit {z4['ziehungen_je_netz']} Ziehungen."
    abstimmung = ("auf **eigenen** Ziehungen (eigener Zufalls-Seed)",
                  " Die Gitterhallen sind ein einziges Netz: Abstimmung und Test laufen darauf, getrennt sind nur die Ziehungen.")
else:
    messplan = f"{z4['netze']} Netze mit je {z4['ziehungen_je_netz']} Ziehungen."
    abstimmung = ("auf **eigenen** Netzen und Ziehungen", "")
st.caption(f"{messplan} α wird je Zelle {abstimmung[0]} aus {{0,5; 0,9; 0,99; 0,999; 0,9999; 0,99999; 0,999999}} gewählt.{abstimmung[1]} "
           f"Mit α = 0,99999 bzw. 0,999999 kommt label spreading massennormiert hier auf {E.de(sat[0], 4)} bzw. {E.de(sat[1], 4)}: "
           "der letzte Schritt bis zum oberen Rand dieser Auswahl ändert kaum etwas; größere α sind nicht gemessen. Abstände von wenigen Tausendsteln sind als Band zu lesen.")
art, text = E.verdict_e4(M.spektral_vergleich(daten["gegner"]))
getattr(st, art)(text)

st.markdown("---")

# --- Experiment 5 --------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 5: Zählen am Handnetz")
st.markdown("Alle Wahlen von ein, zwei oder drei Türen zwischen den Dreiecken, dazu alle neun Etikettpaare (eins links, eins rechts). Alles in Brüchen gerechnet.")
zaehl = _zaehlungen()
st.dataframe([{"Türen": z["tueren"], "Fälle": E.ganz(z["faelle"]), "½: mindestens ein Platz strikt falsch": z["halb_falsch"],
               "½: falsch oder genau auf ½": z["halb_falsch_oder_offen"], "Mittel: mindestens ein Platz strikt falsch": z["mittel_falsch"],
               "Mittel: ein Platz genau auf der Schwelle": z["mittel_offen"]} for z in zaehl], hide_index=True, width="stretch")
art, text = E.verdict_e5(zaehl)
getattr(st, art)(text)
st.caption("Diese Zählung gilt nur für das Handnetz mit sechs Plätzen. Dort stellt die Schwelle am Mittel in keinem Fall einen Platz auf die falsche Seite; auf anderen Netzen "
           "ist das nicht gezeigt.")
st.session_state.setdefault("e5_tueren", 3)
st.session_state.setdefault("e5_filter", "falsch")
c1, c2 = st.columns(2)
c1.radio("Zahl der Türen", (1, 2, 3), key="e5_tueren", horizontal=True)
c2.selectbox("Welche Fälle zeigen?", E.FILTER, key="e5_filter", format_func=E.FILTER_TEXT.get)
auswahl = E.faelle_gefiltert(_faelle(int(st.session_state["e5_tueren"])), st.session_state["e5_filter"])
if not auswahl:
    st.info("Keinen solchen Fall gibt es bei dieser Zahl von Türen.")
else:
    optionen = list(range(len(auswahl)))
    if st.session_state.get("e5_fall", 0) not in optionen:
        st.session_state["e5_fall"] = 0
    st.selectbox(f"Fall ({E.ganz(len(auswahl))} zur Wahl)", optionen, key="e5_fall", format_func=lambda i: E.fall_text(auswahl[i]))
    f5 = auswahl[st.session_state["e5_fall"]]
    st.button("In die Hauptansicht laden", on_click=lade_fall, args=(N.tuer_schluessel(f5["tueren"]), f5["a"], f5["b"]), key="e5_laden")

with st.expander("Drei Verfahren, eine Rangfolge (nur bei je einem Etikett)"):
    st.markdown("Bei **je einem Etikett** je Klasse ordnen drei Verfahren die Plätze gleich: die harmonischen Werte f, **Poisson learning** (Calder u. a. 2020; hier nicht als "
                "eigenes Verfahren gebaut) und **personalisiertes PageRank je Etikett** (eine Irrfahrt mit zufälligem Neustart: in jedem Schritt springt sie mit der "
                "Sprungwahrscheinlichkeit zum Etikett zurück; die Demo „Lokaler Schnitt“ benutzt einen solchen Neustart). Beim Poisson learning ist die Lösung u eine Fassung "
                "von f, die um das **gradgewichtete Mittel** von f verschoben und mit einem positiven Faktor gestreckt ist. Seine Klasse (u > 0) ist deshalb dieselbe wie die "
                "mit einer Schwelle am gradgewichteten Mittel von f. Bei PageRank mit sehr kleiner Sprungwahrscheinlichkeit ordnet (p_A − p_B) geteilt durch die Nachbarzahl die "
                "Plätze ebenso (in den Tests der Demo geprüft). Für mehr als ein Etikett je Klasse ist das hier nicht nachgerechnet.")
    drei_live = _drei(einst)
    if drei_live is None:
        st.info(f"Die Gegenprobe rechnet nur bei je einem Etikett und höchstens {E.ganz(E.POISSON_BIS)} Plätzen.")
    else:
        st.markdown(f"**Auf der Instanz oben** (Sprungwahrscheinlichkeit 10⁻⁷, gradgewichtetes Mittel {E.de(drei_live['mittel_grad'], 4)}): Poisson-Klasse = Klasse am "
                    f"gradgewichteten Mittel an {E.ganz(drei_live['poisson_f'])} von {E.ganz(drei_live['plaetze'])} Plätzen, PageRank-Klasse (p_A > p_B) = Poisson-Klasse an "
                    f"{E.ganz(drei_live['pagerank_poisson'])} von {E.ganz(drei_live['plaetze'])}; richtig mit dieser Schwelle {E.prozent(drei_live['richtig'])}. "
                    f"{E.ganz(drei_live['offen'])} Plätze liegen näher als 10⁻⁶ an der Schwelle und werden nicht verglichen.")

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Grenze dieser Demo | Was das bedeutet |
|---|---|
| **Zwei Klassen.** | Mehr als zwei Klassen sind nicht gemessen. |
| **Das Netz passt zu den Klassen.** | In allen Messreihen ist die Klasse die Halle; der Spektralschnitt sucht gerade eine solche Zweiteilung des Netzes (so ist sein gutes Abschneiden zu lesen). Netze, in denen die Klassen nicht dieser Struktur folgen, sind nicht gemessen. |
| **Die Klassenanteile sind unbekannt.** | Die Schwelle am Mittel nimmt gleiche Anteile an, die Anteilsschwelle braucht den wahren Anteil. Wie gut ein geschätzter Anteil reicht, ist nicht gemessen. |
| **Keine Merkmale.** | Nur die Etiketten werden ausgebreitet. Netze mit Merkmalen je Platz und gelernten Gewichten zeigt die Demo „GCN“ des Portfolios (andere Netze, deshalb kein Vergleich der Rangfolge). |
| **Gefragt ist nur „welches zuerst?“.** | Fragt man statt „welches zuerst?“, wie viel Strom dabei fließt, erhält man einen Widerstand, und mit ihm die Dauer des Wegs hin und zurück: Demo „Pendelzeit“. |
"""
)
st.markdown(
    """
* **Verwandte Demos:** Dieselbe Gleichung mit fest gehaltenen Meinungen an zwei Plätzen ist das Gleichgewicht von Friedkin–Johnsen aus der Demo „Meinungsbildung“ (mit
  Empfänglichkeit 0 an den Etiketten und 1 an allen übrigen Plätzen). Die Demo „Quadratische Platzierung“ löst ein verwandtes Gleichungssystem mit **weichen** Ankern in zwei
  Koordinaten. Die Demo „Voter-Modell“ fragt nach der Gewinnchance einer anderen Dynamik; hier läuft **ein** Läufer. Auf einem Weg von 0 bis n mit den Etiketten an den Enden
  ist f(k) = k/n (Spielerruin; dazu die Demo „Splitting“).
* **Einsatz in der Praxis:** Die Netze sind erfunden; dass ein Netz aus ähnlichen Fällen mit wenigen geprüften Fällen so aussieht, ist nicht belegt.
"""
)

st.markdown("---")

with st.expander("⚠️ Annahmen, Grenzen und bekannte Probleme"):
    st.markdown(
        """
**Annahmen.**
- Einfache, ungerichtete Netze; die Irrfahrt geht zu jedem Nachbarn mit gleicher Wahrscheinlichkeit. Zwei Klassen, Etiketten ohne Fehler, in den Messreihen je Halle gleichverteilt gezogen.
- Bei den Zufallshallen wird auf der größten Zusammenhangskomponente gerechnet; liegt eine Halle nicht zu mindestens 90 % darin (das kann bei sehr wenigen Querkanten vorkommen), wird neu gezogen.
- Die Bauart mit gleichem Grad entsteht durch Paaren von Anschlüssen und Tauschen von Kanten; sie zieht nicht exakt gleichverteilt aus allen solchen Netzen.

**Grenzen.**
- Alle Zählungen und Trefferquoten gelten für die genannten Netze, Größen, Querkanten, Etikettzahlen und Zufalls-Seeds, nicht für Netze allgemein.
- Nicht gemessen sind: streuende Grade über 3 200 Plätze, gleicher Grad über 6 272 Plätze und mit mehr als einer Querkante je Platz, andere mittlere Grade, Gitterhallen über 6 272 Plätze oder mit zufällig gelegten Querkanten, Punktwolken und Bilddaten, mehr als zwei Klassen, ungleich gezogene Etiketten, Etikettfehler.
- Der Gegner label spreading ist nur über α abgestimmt; andere Regularisierungen und Verfahren (p-Laplace, iterierter Laplace, Poisson learning bei vielen Etiketten) sind nicht gebaut.

**Bekannte Probleme und Unsicherheiten.**
- Die Karte zeigt bei den Zufallshallen nur die Kanten zwischen den Hallen. Ringe um falsch eingeteilte Plätze gibt es nur bis 100 Plätze.
- Abstände von wenigen Tausendsteln zwischen zwei Verfahren können auf anderen Plattformen anders ausfallen (Eigenlöser, Iterationsverfahren).
- Warum gleicher Grad bei sehr vielen Querkanten nicht mehr sicher schützt, ist hier nicht untersucht.
- Nicht alle genannten Sätze der Literatur sind im Original nachgeprüft; ihre Fundstellen stehen im Expander darunter.
        """
    )

# --- Formeln -------------------------------------------------------------------------------------------------------------------------------------

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Lesehilfe.** Gegeben ist ein zusammenhängendes, einfaches, ungerichtetes Netz mit n Plätzen und einigen beschrifteten Plätzen (A hat den Wert 1, B den Wert 0).
Gesucht sind für alle übrigen Plätze ein Wert f und daraus eine Klasse. Das Modell ist damit vollständig beschrieben; die Klasse entsteht erst durch die Schwelle.

| Symbol | Bedeutung |
|---|---|
| $E$, $U$ | beschriftete und unbeschriftete Plätze |
| $d_x$, $w \sim x$ | Nachbarzahl von $x$, $w$ ist Nachbar von $x$ |
| $y_e$ | Wert des Etiketts, 1 für A, 0 für B |
| $A$, $D$, $L = D - A$ | Adjazenzmatrix, Gradmatrix, Laplace-Matrix |
| $f(x)$ | harmonischer Wert von $x$ |
| $m$ | Mittel von $f$ über $U$ |
| $q$ | angenommener Anteil der Klasse A |

**Harmonische Lösung:** an den Etikettplätzen $f = y$, an jedem anderen Platz der Durchschnitt der Nachbarn. Das ist ein lineares Gleichungssystem.

$$
f(x) = \frac{1}{d_x} \sum_{w \sim x} f(w)
$$

$$
L_{UU} \, f_U = - L_{UE} \, y_E
$$

$f(x)$ ist die Wahrscheinlichkeit, dass die Irrfahrt ab $x$ zuerst ein Etikett A trifft. Mit je einem Etikett $u$ (A) und $v$ (B) lässt sich $f$ auch aus Trefferzeiten
schreiben (die Demo „Trefferzeit“ führt $H$ ein):

$$
f(x) = \frac{H(x,v) + H(v,u) - H(x,u)}{H(u,v) + H(v,u)}
$$

**Zwei Fassungen mit dem effektiven Widerstand** $R$ (die Demo „Pendelzeit“ führt ihn ein; hier definiert durch $R_{ab} = G_{aa} + G_{bb} - 2 G_{ab}$ mit
$G = (L + J/n)^{-1} - J/n$, $J$ die Matrix aus Einsen):

$$
f(x) = \frac12 + \frac{R_{xv} - R_{xu}}{2 R_{uv}}
$$

$$
\begin{aligned} f(x) - \tfrac12 ={} & \frac{G_{vv} - G_{uu}}{2 R_{uv}} \\ & + \frac{G_{xu} - G_{xv}}{R_{uv}} \end{aligned}
$$

Der erste Summand verschiebt alle Plätze gleich weit, der zweite trennt sie. *Deutung, nicht gemessen:* Gibt es in den Hallen und zwischen ihnen viel mehr Wege als an den
Anschlüssen der Etikettplätze, hat die Irrfahrt ihren Start meist vergessen, bevor sie ein Etikett trifft; die Werte werden flach. Gekippt ist die Einteilung, wenn die
Verschiebung die Trennung überwiegt.

**Schwellen.** Schwelle ½ oder Schwelle am Mittel $m$. Die class mass normalization (CMN) gibt Klasse A, wenn

$$
\frac{q \, f(x)}{\sum_{U} f} > \frac{(1-q)\,(1 - f(x))}{\sum_{U} (1 - f)}
$$

das ist die Schwelle

$$
\tau = \frac{(1-q)\, m}{q\,(1-m) + (1-q)\, m}
$$

und für $q = \tfrac12$ ist $\tau = m$. Die Anteilsschwelle gibt den obersten $\mathrm{round}(q \, |U|)$ Werten die Klasse A (gleiche Werte an der Grenze teilen sich die
restlichen Plätze anteilig).

**label spreading** mit $S = D^{-1/2} A D^{-1/2}$ und $Y$ (eine Spalte je Klasse, 1 an den Etikettplätzen):

$$
F = (I - \alpha S)^{-1} Y
$$

Roh: die größere Spalte; massennormiert: Klasse A, wenn $q F_A / \sum_U F_A > (1-q) F_B / \sum_U F_B$.

**Spektralschnitt:** $D^{-1/2} \varphi_2$ mit dem Eigenvektor $\varphi_2$ zum zweitgrößten Eigenwert von $S$; die Vorzeichen geben zwei Gruppen.

**Poisson learning** bei je einem Etikett löst $L u = \tfrac12 (e_u - e_v)$ mit $\sum_x d_x u_x = 0$; dann ist

$$
u = \frac{R_{uv}}{2} \left( f - \frac{\sum_x d_x f(x)}{\sum_x d_x} \mathbf{1} \right)
$$

**Literatur** (gelesen wurden die genannten Abschnitte): Zhu, Ghahramani, Lafferty, *Semi-Supervised Learning Using Gaussian Fields and Harmonic Functions*, ICML 2003
(harmonische Lösung, Irrfahrt und Spannung §3.1, CMN §4, Schieflage mit fester Schwelle §7). Zhou, Bousquet, Lal, Weston, Schölkopf, *Learning with Local and Global
Consistency*, NIPS 2003 (label spreading, §2 bis §4). Nadler, Srebro, Zhou, NIPS 2009: ein Satz über den **Grenzwert** sehr vieler unbeschrifteter Punkte bei festen
Etiketten (Punktwolken in Dimension 2 und höher, bei fester Bandbreite auch Dimension 1); er sagt nichts über ein einzelnes endliches Netz oder über Gitter mit festem Grad.
Alamgir, von Luxburg, NIPS 2011 (§5): die Vorzeichenform der Identität mit $R$ und der Zusammenhang mit der Entartung des Widerstands. Holtz u. a., NeurIPS 2024 (§4):
Abzug des Mittelwerts. Calder u. a., ICML 2020 (§1 und §2, Algorithmus 1): Poisson learning. Dass Teile der Rechnungen hier bekannt sind, ist wahrscheinlich;
nichts auf dieser Seite ist als neu gemeint.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Irrfahrten auf Netzen: Trefferzeit bis Schnitt](https://sebastianhanisch.net/konzepte-irrfahrten.html)."
)
