"""Auswertung der gezeigten Instanz, Zahlenformate, Verdikte (reine Funktionen, die App ruft `getattr(st, Art)(Text)`) und die Antworten auf die Kernfragen."""

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

import etk_constants as C
import etk_daten as D
import etk_hand as HA
import etk_harmonisch as H
import etk_irrfahrt_sim as SIM
import etk_messung as M
import etk_netze as N
import etk_szenario as S
import etk_verfahren as V

POISSON_BIS = 900          # bis zu dieser Knotenzahl prüft der Kasten Poisson learning und PageRank live
SPRUNG_KASTEN = 1e-7


# ----------------------------------------------------------------------------------------------------------------------------------
# Zahlen
# ----------------------------------------------------------------------------------------------------------------------------------

def de(x: float, stellen: int = 3) -> str:
    """Zahl mit Dezimalkomma, Tausender mit Leerzeichen."""
    return f"{x:,.{stellen}f}".replace(",", " ").replace(".", ",")


def ganz(x: int) -> str:
    return f"{int(x):,}".replace(",", " ")


def prozent(x: float, stellen: int = 1) -> str:
    return f"{de(100 * x, stellen)} %"


def bruch(x: Fraction) -> str:
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def aufgerundet(x: float, stellen: int = 3) -> float:
    """Auf `stellen` Nachkommastellen aufgerundet (für Aussagen „höchstens“)."""
    faktor = 10 ** stellen
    return math.ceil(x * faktor - 1e-9) / faktor


# ----------------------------------------------------------------------------------------------------------------------------------
# Die gezeigte Instanz
# ----------------------------------------------------------------------------------------------------------------------------------

@dataclass
class Ansicht:
    szene: S.Szene
    f: np.ndarray
    maske: np.ndarray
    grad: np.ndarray
    schwelle: str
    mittel: float
    tau: float
    p: np.ndarray            # Vorhersage (Anteil für A) mit der gewählten Schwelle
    richtig_halb: float
    richtig_mittel: float
    spanne: float
    anteil_a: float
    einseitig: bool
    klasse: str | None
    grad_a: int              # Summe der Nachbarzahlen der Etikettplätze von A
    grad_b: int
    falsch: int              # unbeschriftete Plätze strikt auf der falschen Seite der gewählten Schwelle
    offen: int               # genau auf der Schwelle
    brueche: list | None     # nur Handnetz


def analysiere(s: S.Settings) -> Ansicht:
    sz = S.baue_szene(s)
    n = sz.g.n
    grad = M.grade_von(sz.A)
    maske = np.ones(n, dtype=bool)
    maske[sz.etiketten] = False
    brueche = None
    if s.netz == C.NETZ_HAND:
        brueche = H.bruch_werte(N.nachbarn(sz.g), {s.la: 1, s.lb: 0})
        f = np.array([float(x) for x in brueche])
    else:
        f = H.werte(sz.A, sz.etiketten, sz.y)
    mittel = H.schwelle_mittel(f, maske)
    tau = 0.5 if s.schwelle == "halb" else mittel
    p = H.vorhersage(f, tau)
    kippt, klasse = H.einseitig(f, maske, tau)
    richtig_je = np.where(sz.halle == 0, p, 1.0 - p)
    return Ansicht(
        szene=sz, f=f, maske=maske, grad=grad, schwelle=s.schwelle, mittel=mittel, tau=tau, p=p,
        richtig_halb=H.anteil_richtig(H.vorhersage(f, 0.5), sz.halle, maske),
        richtig_mittel=H.anteil_richtig(H.vorhersage(f, mittel), sz.halle, maske),
        spanne=H.spanne(f, maske), anteil_a=H.anteil_an_a(p, maske), einseitig=kippt, klasse=klasse,
        grad_a=int(grad[sz.etiketten[sz.y == 1]].sum()), grad_b=int(grad[sz.etiketten[sz.y == 0]].sum()),
        falsch=int(np.sum((richtig_je == 0.0) & maske)), offen=int(np.sum((p == 0.5) & maske)), brueche=brueche,
    )


def schwellen_wort(schwelle: str) -> str:
    return "½" if schwelle == "halb" else "am Mittel der Werte"


def nachbarn_wort(klasse: str, grad_a: int, grad_b: int, je_etikett: int = 1) -> str:
    """„mit mehr“, „mit weniger“ oder „mit gleich vielen“ Nachbarn, aus Sicht der Klasse, die fast alle bekommt."""
    eigen, andere = (grad_a, grad_b) if klasse == "A" else (grad_b, grad_a)
    if eigen == andere:
        wort = "gleich vielen"
    elif eigen > andere:
        wort = "mehr"
    else:
        wort = "weniger"
    if je_etikett == 1:
        return f"die Klasse des Etiketts mit {wort} Nachbarn ({eigen} gegen {andere})"
    wort = "gleich viele" if wort == "gleich vielen" else wort
    return f"die Klasse, deren Etikettplätze zusammen {wort} Nachbarn haben ({eigen} gegen {andere})"


def verdict_ansicht(schwelle: str, hand: bool, einseitig: bool, klasse, grad_a: int, grad_b: int, je_etikett: int, anteil_a: float, richtig: float,
                    n_frei: int, falsch: int, offen: int) -> tuple:
    """Verdikt der gezeigten Instanz mit der gewählten Schwelle."""
    wort = schwellen_wort(schwelle)
    if hand:
        if falsch == 0 and offen == 0:
            return "success", f"Mit der Schwelle {wort} liegen auf diesem Handnetz alle {n_frei} freien Plätze auf der richtigen Seite."
        teile = []
        if falsch:
            teile.append(f"{falsch} von {n_frei} freien Plätzen auf der falschen Seite")
        if offen:
            teile.append(f"{offen} genau auf der Schwelle (zählt halb)")
        return "warning", f"Mit der Schwelle {wort} liegen auf diesem Handnetz {' und '.join(teile)}."
    if einseitig:
        anteil = anteil_a if klasse == "A" else 1 - anteil_a
        art = "warning"
        return art, (f"Mit der Schwelle {wort} bekommen in dieser Ziehung {prozent(anteil)} der unbeschrifteten Plätze Klasse {klasse}, also "
                     f"{nachbarn_wort(klasse, grad_a, grad_b, je_etikett)}. Richtig sind {prozent(richtig)}.")
    art = "success" if richtig >= 0.9 else "info"
    return art, (f"Mit der Schwelle {wort} bekommen in dieser Ziehung {prozent(anteil_a)} der unbeschrifteten Plätze Klasse A; keine Klasse erreicht 90 %. "
                 f"Richtig sind {prozent(richtig)}.")


# ----------------------------------------------------------------------------------------------------------------------------------
# Experiment 1
# ----------------------------------------------------------------------------------------------------------------------------------

def e1_rechnung(tueren: str, ea: int, eb: int, start: int, laeufe: int, runden: int, seed: int) -> dict:
    g = N.hand_netz(N.tueren_aus_schluessel(tueren))
    brueche = H.bruch_werte(N.nachbarn(g), {ea: 1, eb: 0})
    ankunft = SIM.simuliere_erste_ankunft(g, start, ea, eb, laeufe, seed)
    fertig = ankunft[ankunft >= 0]
    anteil = float(fertig.mean()) if len(fertig) else float("nan")
    verlauf = HA.ausbreiten(g, {ea: 1.0, eb: 0.0}, runden)
    exakt = float(brueche[start])
    se = math.sqrt(exakt * (1 - exakt) / laeufe)
    return {"g": g, "brueche": brueche, "anteil": anteil, "laeufe": laeufe, "treffer_a": int(fertig.sum()), "offen": int(np.sum(ankunft < 0)),
            "verlauf": verlauf, "se": se, "se_gemessen": math.sqrt(max(anteil * (1 - anteil), 0) / laeufe)}


def verdict_e1(start: int, wert: Fraction, anteil: float, laeufe: int, ist_a: bool, ist_b: bool) -> tuple:
    if ist_a or ist_b:
        return "info", f"Platz {start} ist selbst ein Etikettplatz: dort ist das Ziel sofort getroffen ({'A' if ist_a else 'B'})."
    exakt = float(wert)
    se = math.sqrt(exakt * (1 - exakt) / laeufe)
    wie_oft = "in jedem Fall" if wert == 1 else "in keinem Fall" if wert == 0 else f"in {bruch(wert)} der Fälle"
    text = (f"Ab Platz {start} trifft die Irrfahrt auf diesem Netz {wie_oft} zuerst A (einfache Irrfahrt, ungerichtetes Netz); "
            f"{ganz(laeufe)} Irrfahrten ergaben {prozent(anteil)}.")
    if wert in (0, 1) and anteil == exakt:               # kein Zufall mehr: jede Irrfahrt endet an derselben Klasse
        return "success", text + " Jede dieser Irrfahrten endete wie gerechnet."
    if abs(anteil - exakt) <= 3 * se:
        return "success", text + " Der Unterschied liegt innerhalb von drei Standardfehlern."
    return "warning", text + " Der Unterschied ist größer als drei Standardfehler; mit einem anderen Zufalls-Seed oder mehr Irrfahrten nachsehen."


# ----------------------------------------------------------------------------------------------------------------------------------
# Experiment 2
# ----------------------------------------------------------------------------------------------------------------------------------

def e2_live(bauart: str, a: int, stufe: str, seed: int, gezielt: bool):
    inst = S.e2_instanz(bauart, a, stufe, seed, gezielt)
    if inst is None:
        return None
    A, halle, etiketten, y = inst
    z = M.eine_ziehung(A, halle, M.grade_von(A), etiketten, y)
    z["plaetze"] = len(halle)
    return z


def verdict_e2(streuend: dict, gleich: dict | None, gezielt: bool) -> tuple:
    """Verdikt aus den vorgerechneten Zellen. `gezielt`: nur Ziehungen mit gleich vielen Nachbarn an beiden Etikettplätzen (nur bei streuenden Graden
    eine eigene Auswahl; bei gleichem Grad haben alle Plätze gleich viele Nachbarn)."""
    n = 2 * streuend["plaetze_je_halle"]
    m_x = streuend["querkanten"]
    kopf = f"Zufallshallen, {ganz(n)} Plätze, {ganz(m_x)} {'Querkante' if m_x == 1 else 'Querkanten'}, ein Etikett je Halle: "
    quelle = streuend["gezielt"] if gezielt else streuend["alle"]
    k, r = quelle["einseitig"], quelle["ziehungen"]
    if gezielt:
        text = kopf + (f"Nur Ziehungen, bei denen beide Etikettplätze gleich viele Nachbarn haben: bei streuenden Graden bekamen mit Schwelle ½ in {k} von {r} "
                       f"Ziehungen mindestens 90 % dieselbe Klasse.")
    else:
        h, l_ = streuend["alle"]["zu_mehr_nachbarn"], streuend["alle"]["zu_weniger_nachbarn"]
        text = kopf + (f"Bei streuenden Graden bekamen mit Schwelle ½ in {k} von {r} Ziehungen mindestens 90 % dieselbe Klasse; bei verschieden vielen "
                       f"Nachbarn ging die Mehrheit dabei {h}-mal an den Platz mit mehr und {l_}-mal an den mit weniger.")
    if gleich is None:
        return ("info" if k else "success"), text + " Die Bauart mit gleichem Grad gibt es bei nur einer Querkante nicht (die Gradsumme je Halle wäre ungerade)."
    g, rg = gleich["alle"]["einseitig"], gleich["alle"]["ziehungen"]
    text += f" Mit gleichem Grad: {g} von {rg}."
    if g > 0:
        return "warning", text + " Hier schützt gleicher Grad nicht sicher."
    if k == 0:
        return "success", text
    return "info", text


def verdict_vorbehalt(gleich_3200: dict, gleich_6272: dict, gezielt: list) -> str:
    """Text des Kastens „Wo gleicher Grad nicht mehr schützt“. gezielt: Zellen streuend (Plätze, Querkanten, einseitig, Ziehungen)."""
    a, b = gleich_3200["alle"], gleich_6272["alle"]
    zeilen = [
        f"* **Alle Plätze gleich viele Nachbarn, eine Querkante je Platz** (jeder Platz 10 Nachbarn): bei {ganz(2 * gleich_3200['plaetze_je_halle'])} Plätzen "
        f"{a['einseitig']} von {a['ziehungen']} Ziehungen einseitig, bei {ganz(2 * gleich_6272['plaetze_je_halle'])} Plätzen {b['einseitig']} von {b['ziehungen']}. "
        f"Dort war die Schwelle ½ im Mittel nur zu {prozent(a['halb_mittel'])} bzw. {prozent(b['halb_mittel'])} richtig, die Schwelle am Mittel zu "
        f"{prozent(a['mittel_mittel'])} bzw. {prozent(b['mittel_mittel'])}, der Spektralschnitt zu {prozent(a['spektral_mittel'])} bzw. "
        f"{prozent(b['spektral_mittel'])}.",
        "* **Streuende Grade, aber gezielt gleiche Grade an den zwei Etikettplätzen:** "
        + "; ".join(f"{ganz(p)} Plätze mit {ganz(q)} Querkanten {k} von {r} einseitig" for p, q, k, r in gezielt) + ".",
    ]
    return "\n".join(zeilen)


# ----------------------------------------------------------------------------------------------------------------------------------
# Experimente 3 und 4
# ----------------------------------------------------------------------------------------------------------------------------------

VERFAHREN_TEXT = {
    "harm_halb": "harmonisch, Schwelle ½",
    "harm_mittel": "harmonisch, Schwelle am Mittel",
    "ls_roh": "label spreading, roh",
    "ls_norm": "label spreading, massennormiert",
    "naechstes": "nächstes Etikett (wenigste Schritte)",
    "spektral": "Spektralschnitt",
    "harm_cmn_q": "harmonisch, CMN mit wahrem Anteil",
    "harm_anteil_q": "harmonisch, Anteilsschwelle (wahrer Anteil)",
    "ls_cmn_q": "label spreading, CMN mit wahrem Anteil",
    "ls_anteil_q": "label spreading, Anteilsschwelle (wahrer Anteil)",
}
VERFAHREN_WISSEN = {
    "harm_halb": "nichts über die Anteile",
    "harm_mittel": "nimmt gleich große Klassen an",
    "ls_roh": "nichts über die Anteile; ein Parameter α",
    "ls_norm": "nimmt gleich große Klassen an; ein Parameter α",
    "naechstes": "nichts; kein Parameter",
    "spektral": "nur, dass es zwei Klassen gibt; Etiketten nur zum Benennen",
    "harm_cmn_q": "kennt den wahren Anteil",
    "harm_anteil_q": "kennt den wahren Anteil",
    "ls_cmn_q": "kennt den wahren Anteil; ein Parameter α",
    "ls_anteil_q": "kennt den wahren Anteil; ein Parameter α",
}
E4_REIHENFOLGE = ("harm_halb", "harm_mittel", "ls_roh", "ls_norm", "naechstes", "spektral", "harm_anteil_q", "ls_anteil_q")
E3_REIHENFOLGE = ("harm_halb", "harm_mittel", "harm_cmn_q", "harm_anteil_q", "ls_cmn_q")


def e3_zeilen(zelle: dict, je: int) -> list:
    v = zelle["je"][str(je)]["verfahren"]
    return [{"Schwelle": VERFAHREN_TEXT[n], "Was sie weiß": VERFAHREN_WISSEN[n], "richtig, Mittel": prozent(v[n]["mittel"]),
             "richtig, Median": prozent(v[n]["median"]), "Ziehungen ab 90 %": f"{v[n]['ab09']} von {v[n]['n']}",
             "Mittel der Trefferanteile je Klasse": prozent(v[n]["je_klasse"]), "Anteil der Plätze an Klasse A": prozent(v[n]["anteil_a"], 0)}
            for n in E3_REIHENFOLGE if n in v]


def verdict_e3(zelle: dict, je: int, anteil: str) -> tuple:
    v = zelle["je"][str(je)]["verfahren"]
    r = v["harm_halb"]["n"]
    etiketten = "ein Etikett" if je == 1 else f"{je} Etiketten"
    if anteil == "50/50":
        return "info", (f"50/50, {etiketten} je Halle: Mit q = ½ ist CMN dasselbe wie die Schwelle am Mittel; sie war im Mittel zu {prozent(v['harm_mittel']['mittel'])} "
                        f"richtig, die Schwelle ½ zu {prozent(v['harm_halb']['mittel'])} (Median {prozent(v['harm_halb']['median'])}), die Anteilsschwelle zu "
                        f"{prozent(v['harm_anteil_q']['mittel'])} ({r} Ziehungen).")
    cmn = v["harm_cmn_q"]
    if cmn["anteil_a"] >= 0.99:
        anfang = f"80/20, 160 Querkanten, {etiketten} je Halle: CMN mit dem wahren Anteil gab auf den harmonischen Werten in diesen {r} Ziehungen praktisch alle Plätze der großen Halle"
        art = "warning"
    else:
        anfang = (f"80/20, 160 Querkanten, {etiketten} je Halle: CMN mit dem wahren Anteil gab auf den harmonischen Werten im Mittel {prozent(cmn['anteil_a'], 0)} "
                  "der Plätze der großen Halle")
        art = "info"
    return art, (anfang + f" (richtig {prozent(cmn['mittel'])}, je Klasse gemittelt {prozent(cmn['je_klasse'])}). Die Schwelle ½ kam im Mittel auf "
                 f"{prozent(v['harm_halb']['mittel'])} (Median {prozent(v['harm_halb']['median'])}), die Schwelle am Mittel auf {prozent(v['harm_mittel']['mittel'])}, "
                 f"die Anteilsschwelle, die den Anteil kennt, auf {prozent(v['harm_anteil_q']['mittel'])}.")


def e4_zeilen(zelle: dict, je: int) -> list:
    v = zelle["je"][str(je)]["verfahren"]
    zeilen = []
    for n in E4_REIHENFOLGE:
        if n not in v:
            continue
        w = v[n]
        zeilen.append({"Verfahren": VERFAHREN_TEXT[n], "Was weiß das Verfahren?": VERFAHREN_WISSEN[n], "richtig, Mittel": de(w["mittel"]),
                       "richtig, Median": de(w["median"]), "Ziehungen ab 0,9": f"{w['ab09']} von {w['n']}",
                       "α (abgestimmt)": "–" if w["alpha"] is None else f"{w['alpha']:.7g}".replace(".", ",")})
    return zeilen


def verdict_e4(vergleich: list) -> tuple:
    """Zählt über alle Zellen, in wie vielen der Spektralschnitt vor, gleichauf (Abstand unter 0,001) oder hinter dem besten Verfahren ohne wahre Anteile liegt."""
    vorn = sum(z["lage"] == "vorn" for z in vergleich)
    gleich = sum(z["lage"] == "gleichauf" for z in vergleich)
    dahinter = [z for z in vergleich if z["lage"] == "dahinter"]
    n = len(vergleich)
    text = (f"Auf diesen vier Netzen liegt der Spektralschnitt, verglichen mit den Verfahren ohne wahre Anteile, in {vorn} von {n} Zellen vorn, in {gleich} gleichauf "
            f"(Abstand unter {de(M.GLEICHAUF)})")
    if dahinter:
        delta = aufgerundet(max(-z["abstand"] for z in dahinter))
        text += f" und in {len(dahinter)} höchstens {de(delta)} dahinter"
    text += "; die Klasse ist hier die Halle, also die Struktur, die der Spektralschnitt sucht."
    return "info", text


# ----------------------------------------------------------------------------------------------------------------------------------
# Experiment 5
# ----------------------------------------------------------------------------------------------------------------------------------

def verdict_e5(zaehlungen: list) -> tuple:
    teile = ", ".join(f"{z['halb_falsch']} von {z['faelle']} ({z['tueren']} {'Tür' if z['tueren'] == 1 else 'Türen'})" for z in zaehlungen)
    gesamt = sum(z["faelle"] for z in zaehlungen)
    mittel = sum(z["mittel_falsch"] for z in zaehlungen)
    offen = sum(z["mittel_offen"] for z in zaehlungen)
    if mittel:
        schluss = f"die Schwelle am Mittel stellt in {mittel} Fällen mindestens einen Platz auf die falsche Seite."
    else:
        schluss = (f"die Schwelle am Mittel stellt in keinem der {ganz(gesamt)} Fälle einen Platz auf die falsche Seite; in {offen} Fällen liegt ein Platz genau auf ihr.")
    return "info", f"Mit Schwelle ½ liegt mindestens ein Platz strikt falsch in {teile}; {schluss}"


# ----------------------------------------------------------------------------------------------------------------------------------
# Kasten „Drei Verfahren, eine Rangfolge“
# ----------------------------------------------------------------------------------------------------------------------------------

def drei_verfahren(an: Ansicht) -> dict | None:
    """Nur bei je einem Etikett und höchstens POISSON_BIS Plätzen: Klassen von Poisson learning und PageRank je Etikett im Vergleich zur Schwelle am
    gradgewichteten Mittel von f."""
    sz = an.szene
    if len(sz.etiketten) != 2 or sz.g.n > POISSON_BIS:
        return None
    ea, eb = int(sz.etiketten[0]), int(sz.etiketten[1])
    u = V.poisson_u(sz.A, ea, eb)
    pa, pb = V.pagerank(sz.A, ea, SPRUNG_KASTEN), V.pagerank(sz.A, eb, SPRUNG_KASTEN)
    mittel_grad = float(an.grad @ an.f / an.grad.sum())
    frei = an.maske & (np.abs(an.f - mittel_grad) > 1e-6)
    return {
        "plaetze": int(frei.sum()),
        "offen": int(an.maske.sum() - frei.sum()),
        "poisson_f": int(np.sum((u[frei] > 0) == (an.f[frei] > mittel_grad))),
        "pagerank_poisson": int(np.sum(((pa - pb)[frei] > 0) == (u[frei] > 0))),
        "mittel_grad": mittel_grad,
        "richtig": H.anteil_richtig(H.vorhersage(an.f, mittel_grad, 1e-9), sz.halle, an.maske),
    }


# ----------------------------------------------------------------------------------------------------------------------------------
# Kernfragen
# ----------------------------------------------------------------------------------------------------------------------------------

def kurz_wen(an: Ansicht) -> str:
    fu = an.f[an.maske]
    if an.brueche is not None:
        frei = [i for i in range(6) if an.maske[i]]
        werte = ", ".join(f"Platz {i}: **{bruch(an.brueche[i])}**" for i in frei)
        return ("Der Wert f eines Platzes ist die Wahrscheinlichkeit, dass die Irrfahrt von dort zuerst das Etikett A trifft. Auf diesem Netz: " + werte + ".")
    return (f"Der Wert f eines Platzes ist die Wahrscheinlichkeit, dass die Irrfahrt von dort zuerst ein Etikett der Klasse A trifft. Über die {ganz(len(fu))} "
            f"unbeschrifteten Plätze liegt der Median von f bei **{de(float(np.median(fu)))}**, 5-%- und 95-%-Quantil bei {de(float(np.quantile(fu, 0.05)))} "
            f"und {de(float(np.quantile(fu, 0.95)))}.")


def kurz_warum(an: Ansicht, daten: dict) -> str:
    mehr, weniger = D.richtung_summe(daten)
    einleitung = (f"Hier haben die Etikettplätze von A zusammen {an.grad_a} Nachbarn, die von B {an.grad_b}; die Werte haben eine Spanne (95 % minus 5 %) von "
                  f"{de(an.spanne)}. ")
    return einleitung + (f"Eine Einteilung kippt mit der Schwelle ½, wenn die Werte auf einer Seite von ½ zusammenrücken. In den Messreihen mit streuenden Graden "
                         f"ging eine einseitige Einteilung bei verschieden vielen Nachbarn {ganz(mehr)}-mal an den Platz mit mehr Nachbarn und {weniger}-mal an den "
                         "mit weniger. Flach allein genügt nicht: bei gleichem Grad und höchstens etwa einer Querkante je vier Plätze einer Halle kippte in den "
                         "gemessenen Zellen keine Ziehung (Experiment 2).")


def kurz_hilft() -> str:
    return ("Die **Schwelle am Mittel** der Werte nimmt an, dass beide Klassen gleich groß sind. Die **Anteilsschwelle** braucht den wahren Anteil. Der "
            "**Spektralschnitt** braucht keine Annahme über die Anteile; er sucht eine Zweiteilung allein aus dem Netz, die Etiketten benennen nur die zwei Gruppen. "
            "In den Messreihen ist die Klasse die Halle; für Klassen, die einer solchen Zweiteilung nicht folgen, ist er nicht gemessen. Was in den Messreihen wie "
            "abschnitt, steht in den Experimenten 3 und 4.")


# ----------------------------------------------------------------------------------------------------------------------------------
# Hand-Fälle für die Auswahlliste in Experiment 5
# ----------------------------------------------------------------------------------------------------------------------------------

FILTER = ("falsch", "offen", "alle")
FILTER_TEXT = {"falsch": "Schwelle ½ stellt mindestens einen Platz falsch", "offen": "Ein Platz liegt genau auf der Schwelle am Mittel", "alle": "alle Fälle"}


def faelle_gefiltert(faelle: list, wahl: str) -> list:
    if wahl == "falsch":
        return [f for f in faelle if f["falsch_halb"] > 0]
    if wahl == "offen":
        return [f for f in faelle if f["offen_mittel"] > 0]
    return list(faelle)


def fall_text(f: dict) -> str:
    return (f"Türen {N.tuer_text(f['tueren'])}; A = {f['a']}, B = {f['b']}: bei ½ {f['falsch_halb']} falsch, {f['offen_halb']} genau darauf; "
            f"am Mittel {f['falsch_mittel']} falsch, {f['offen_mittel']} genau darauf")
