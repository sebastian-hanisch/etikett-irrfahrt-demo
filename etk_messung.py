"""Messreihen auf den Hallennetzen (ohne Streamlit): Netz bauen, Etiketten ziehen, eine Ziehung auswerten, Zellen zusammenfassen, Gegner abstimmen und testen.

Die gleichen Funktionen benutzt `tools/vorrechnen.py` (schreibt `daten/vorgerechnet.json`), die App und die Tests. Alle Netze und Etikettziehungen hängen nur an
SplitMix64 mit den unten festgelegten Zufalls-Seeds."""

import numpy as np

import etk_harmonisch as H
import etk_netze as N
import etk_verfahren as V
import etk_zufallshallen as Z
from etk_rng import SplitMix64

# Messreihe „kippt“ (Experiment 2)
SEED_NETZ = 31_000_000
SEED_ZIEHUNG = 32_000_000
SEED_GEZIELT = 33_000_000
NETZE_JE_ZELLE = 40
ZIEHUNGEN_JE_NETZ = 10
BAUART_NR = {"streuend": 0, "gleich": 1}
STUFE_NR = {"1": 0, "a": 1, "viertel": 2, "N": 3}

# Gitterhallen
SEED_GITTER = 34_000_000
ZIEHUNGEN_GITTER = 200

# Gegner (Experimente 3 und 4): Abstimmung und Test auf verschiedenen Zufalls-Seeds
SEED_ABSTIMM_NETZ = 35_000_000
SEED_ABSTIMM_ZIEHUNG = 36_000_000
SEED_TEST_NETZ = 37_000_000
SEED_TEST_ZIEHUNG = 38_000_000
ETIKETTEN = (1, 3, 10)

GEGNER_NETZE = {
    # Schlüssel: (Code für den Zufalls-Seed, Art, Hallen, Querkanten, Anteil der großen Halle oder None)
    "streuend_viel": (0, "streuend", (400, 400), 400, None),
    "streuend_wenig": (1, "streuend", (400, 400), 20, None),
    "gitter": (2, "gitter", (400, 400), 20, None),
    "ungleich": (3, "streuend", (640, 160), 160, 0.8),
    "gleich_gross": (4, "streuend", (400, 400), 160, 0.5),
}
GEGNER_TEXT = {
    "streuend_viel": "Zufallshallen mit streuenden Graden, 400 + 400 Plätze, 400 Querkanten",
    "streuend_wenig": "Zufallshallen mit streuenden Graden, 400 + 400 Plätze, 20 Querkanten",
    "gitter": "Gitterhallen a = 20, 20 gleichmäßig verteilte Türen",
    "ungleich": "ungleiche Hallen 80/20 (streuende Grade, 640 + 160 Plätze, 160 Querkanten)",
    "gleich_gross": "gleich große Hallen 50/50 (streuende Grade, 400 + 400 Plätze, 160 Querkanten)",
}
GEGNER_VIER = ("streuend_viel", "streuend_wenig", "gitter", "ungleich")       # Experiment 4
SCHWELLEN_ZWEI = ("gleich_gross", "ungleich")                                 # Experiment 3

OHNE_WAHRE_ANTEILE = ("harm_halb", "harm_mittel", "ls_roh", "ls_norm", "naechstes")
GLEICHAUF = 0.001          # Abstand in der Anzeige „richtig“ (0 bis 1), unter dem zwei Verfahren als gleichauf gelten


def ziehe_etiketten(rng, halle, je_halle: int) -> tuple:
    """je_halle Etiketten je Halle, ohne Zurücklegen, gleichverteilt: (Plätze, Werte); Halle 0 bekommt den Wert 1 (Klasse A)."""
    plaetze = []
    for h in (0, 1):
        vorrat = np.flatnonzero(np.asarray(halle) == h).tolist()
        if je_halle > len(vorrat):
            raise ValueError("mehr Etiketten als Plätze in der Halle")
        for _ in range(je_halle):
            plaetze.append(int(vorrat.pop(rng.below(len(vorrat)))))
    y = [1.0] * je_halle + [0.0] * je_halle
    return np.array(plaetze), np.array(y)


def ziehe_gleiche_grade(rng, halle, grad, grenze: int = 100_000):
    """Ein Etikett je Halle, wobei beide Plätze gleich viele Nachbarn haben (Verwerfen); None, wenn es das nicht gibt."""
    h0, h1 = np.flatnonzero(np.asarray(halle) == 0), np.flatnonzero(np.asarray(halle) == 1)
    if not set(grad[h0].tolist()) & set(grad[h1].tolist()):
        return None
    for _ in range(grenze):
        s, t = int(h0[rng.below(len(h0))]), int(h1[rng.below(len(h1))])
        if grad[s] == grad[t]:
            return np.array([s, t]), np.array([1.0, 0.0])
    return None


def grade_von(A) -> np.ndarray:
    return np.asarray(A.sum(axis=1)).ravel().astype(np.int64)


def eine_ziehung(A, halle, grad, etiketten, y, vektor=None) -> dict:
    """Auswertung einer Ziehung (ein oder mehrere Etiketten je Halle)."""
    f = H.werte(A, etiketten, y)
    maske = np.ones(len(halle), dtype=bool)
    maske[etiketten] = False
    kippt, klasse = H.einseitig(f, maske)
    mittel = H.schwelle_mittel(f, maske)
    da = int(grad[etiketten[y == 1]].sum())
    db = int(grad[etiketten[y == 0]].sum())
    richtung = 0                                    # 1: zur Klasse des Etiketts mit mehr Nachbarn, −1: zu der mit weniger
    if kippt and da != db:
        richtung = 1 if (klasse == "A") == (da > db) else -1
    ergebnis = {
        "f": f, "maske": maske, "einseitig": kippt, "klasse": klasse, "gleich": da == db, "richtung": richtung, "grad_a": da, "grad_b": db,
        "halb": H.anteil_richtig(H.vorhersage(f, 0.5), halle, maske),
        "mittel_wert": mittel,
        "mittel": H.anteil_richtig(H.vorhersage(f, mittel), halle, maske),
        "spanne": H.spanne(f, maske),
        "auc": H.auc(f, halle, maske),
    }
    if vektor is not None:
        ergebnis["spektral"] = H.anteil_richtig(V.spektralschnitt(vektor, etiketten, y), halle, maske)
    return ergebnis


def zusammenfassen(zeilen: list) -> dict:
    """Aggregat über viele Ziehungen: Zählungen exakt, Anteile als Mittel und Median."""
    if not zeilen:
        return {"ziehungen": 0}
    aus = {
        "ziehungen": len(zeilen),
        "einseitig": int(sum(z["einseitig"] for z in zeilen)),
        "ungleiche_grade": int(sum(not z["gleich"] for z in zeilen)),
        "einseitig_ungleich": int(sum(z["einseitig"] and not z["gleich"] for z in zeilen)),
        "zu_mehr_nachbarn": int(sum(z["richtung"] == 1 for z in zeilen)),
        "zu_weniger_nachbarn": int(sum(z["richtung"] == -1 for z in zeilen)),
    }
    for name in ("halb", "mittel", "spektral"):
        if name in zeilen[0]:
            w = np.array([z[name] for z in zeilen])
            aus[f"{name}_mittel"] = float(w.mean())
            aus[f"{name}_median"] = float(np.median(w))
            aus[f"{name}_ab09"] = int(np.sum(w >= 0.9))
    aus["spanne_median"] = float(np.median([z["spanne"] for z in zeilen]))
    aus["auc_mittel"] = float(np.mean([z["auc"] for z in zeilen]))
    aus["auc_median"] = float(np.median([z["auc"] for z in zeilen]))
    return aus


def zell_nummer(bauart: str, a: int, stufe: str) -> int:
    return BAUART_NR[bauart] * 10_000 + a * 10 + STUFE_NR[stufe]


def zell_netz(bauart: str, a: int, stufe: str, i: int) -> Z.Hallennetz:
    n_halle = a * a
    m_x = Z.querkanten_zahl(stufe, a)
    return Z.baue(SplitMix64(SEED_NETZ + 1000 * zell_nummer(bauart, a, stufe) + i), bauart, n_halle, n_halle, m_x)


def kipp_zelle(bauart: str, a: int, stufe: str, netze: int = NETZE_JE_ZELLE, ziehungen: int = ZIEHUNGEN_JE_NETZ, gezielt: bool = True) -> dict:
    """Eine Zelle der Messreihe „kippt“: `netze` Netze, je `ziehungen` natürliche Ziehungen (ein Etikett je Halle) und bei streuenden Graden dazu ebenso viele
    gezielte Ziehungen mit gleich vielen Nachbarn an beiden Etikettplätzen. Teilzusammenfassungen: alle, nur verschiedene Grade, nur gleiche (natürlich), gezielt."""
    nummer = zell_nummer(bauart, a, stufe)
    natuerlich, gezielte, plaetze, neu_gezogen, grad_min, grad_max, grad_mittel = [], [], [], 0, [], [], []
    for i in range(netze):
        hn = zell_netz(bauart, a, stufe, i)
        grad = grade_von(hn.A)
        neu_gezogen += hn.neu_gezogen
        plaetze.append(len(hn.halle))
        grad_min.append(int(grad.min()))
        grad_max.append(int(grad.max()))
        grad_mittel.append(float(grad.mean()))
        vektor = V.zweiter_vektor(hn.A)
        rng = SplitMix64(SEED_ZIEHUNG + 1000 * nummer + i)
        for _ in range(ziehungen):
            etiketten, y = ziehe_etiketten(rng, hn.halle, 1)
            z = eine_ziehung(hn.A, hn.halle, grad, etiketten, y, vektor)
            del z["f"], z["maske"]
            natuerlich.append(z)
        if gezielt and bauart == "streuend":
            rng = SplitMix64(SEED_GEZIELT + 1000 * nummer + i)
            for _ in range(ziehungen):
                wahl = ziehe_gleiche_grade(rng, hn.halle, grad)
                if wahl is None:
                    break
                z = eine_ziehung(hn.A, hn.halle, grad, wahl[0], wahl[1], vektor)
                del z["f"], z["maske"]
                gezielte.append(z)
    return {
        "bauart": bauart, "a": a, "stufe": stufe, "plaetze_je_halle": a * a, "querkanten": Z.querkanten_zahl(stufe, a), "netze": netze,
        "plaetze_min": min(plaetze), "plaetze_max": max(plaetze), "neu_gezogen": neu_gezogen,
        "grad_min": min(grad_min), "grad_max": max(grad_max), "grad_mittel": float(np.mean(grad_mittel)),
        "alle": zusammenfassen(natuerlich),
        "verschiedene": zusammenfassen([z for z in natuerlich if not z["gleich"]]),
        "gleiche": zusammenfassen([z for z in natuerlich if z["gleich"]]),
        "gezielt": zusammenfassen(gezielte),
    }


def gitter_matrix(a: int, k: int):
    kanten = N.gitter_kanten(a, N.tuerzeilen(a, k))
    A = Z.adjazenz_aus_kanten(2 * a * a, kanten)
    halle = np.repeat([0, 1], a * a)
    return A, halle


def gitter_zelle(a: int, k: int, ziehungen: int = ZIEHUNGEN_GITTER) -> dict:
    """Gitterhallen mit k gleichmäßig verteilten Türen: ein Netz, `ziehungen` Etikettziehungen (ein Etikett je Halle)."""
    A, halle = gitter_matrix(a, k)
    grad = grade_von(A)
    vektor = V.zweiter_vektor(A)
    rng = SplitMix64(SEED_GITTER + 1000 * a + k)
    zeilen = []
    for _ in range(ziehungen):
        etiketten, y = ziehe_etiketten(rng, halle, 1)
        z = eine_ziehung(A, halle, grad, etiketten, y, vektor)
        del z["f"], z["maske"]
        zeilen.append(z)
    return {"a": a, "tueren": k, "plaetze": 2 * a * a, "alle": zusammenfassen(zeilen)}


# ----------------------------------------------------------------------------------------------------------------------------------
# Gegner
# ----------------------------------------------------------------------------------------------------------------------------------

def gegner_netz(schluessel: str, seed: int):
    """Netz einer Gegnerzelle. Die Gitterhallen sind ein einziges Netz: `seed` wirkt dort nicht, Abstimmung und Test laufen auf demselben Netz."""
    code, art, (n0, n1), m_x, _ = GEGNER_NETZE[schluessel]
    if art == "gitter":
        return gitter_matrix(20, 20)
    hn = Z.baue(SplitMix64(seed), art, n0, n1, m_x)
    return hn.A, hn.halle


def plan_netze(schluessel: str) -> dict:
    """Zahl der Netze und Ziehungen je Netz für Abstimmung und Test (die Gitterhallen sind ein einziges Netz)."""
    if GEGNER_NETZE[schluessel][1] == "gitter":
        return {"abstimm_netze": 1, "abstimm_ziehungen": 100, "test_netze": 1, "test_ziehungen": 400}
    return {"abstimm_netze": 10, "abstimm_ziehungen": 10, "test_netze": 40, "test_ziehungen": 10}


def spreading_verfahren(F, maske, q_wahr) -> dict:
    aus = {"ls_roh": V.spreading_roh(F), "ls_norm": V.spreading_normiert(F, maske)}
    if q_wahr is not None:
        aus["ls_cmn_q"] = V.spreading_normiert(F, maske, q_wahr)
        aus["ls_anteil_q"] = V.spreading_anteilsschwelle(F, maske, q_wahr)
    return aus


def harmonische_verfahren(A, halle, vektor, etiketten, y, maske, q_wahr) -> tuple:
    """Alle Verfahren ohne α (harmonisch mit den Schwellen, nächstes Etikett, Spektralschnitt) als Vorhersagen."""
    f = H.werte(A, etiketten, y)
    mittel = H.schwelle_mittel(f, maske)
    aus = {
        "harm_halb": H.vorhersage(f, 0.5),
        "harm_mittel": H.vorhersage(f, mittel),
        "naechstes": V.naechstes_etikett(A, etiketten, y),
        "spektral": V.spektralschnitt(vektor, etiketten, y),
    }
    if q_wahr is not None:
        aus["harm_cmn_q"] = H.vorhersage(f, H.schwelle_cmn(mittel, q_wahr))
        aus["harm_anteil_q"] = H.anteil_wahl(f, maske, q_wahr)
    return f, aus


def abstimmen(schluessel: str, netze: int = None, ziehungen: int = None) -> dict:
    """α für jedes label-spreading-Verfahren und jede Etikettzahl: größtes mittleres „richtig“ auf eigenen Ziehungen, bei den Zufallshallen auch auf eigenen
    Netzen; die Gitterhallen sind ein einziges Netz (Gleichstand: kleineres α)."""
    code, *_, q_wahr = GEGNER_NETZE[schluessel]
    plan = plan_netze(schluessel)
    netze = plan["abstimm_netze"] if netze is None else netze
    ziehungen = plan["abstimm_ziehungen"] if ziehungen is None else ziehungen
    summen = {}
    for i in range(netze):
        A, halle = gegner_netz(schluessel, SEED_ABSTIMM_NETZ + 1000 * code + i)
        zerlegungen = {al: V.spreading_zerlegung(A, al) for al in V.ALPHAS}
        for je in ETIKETTEN:
            rng = SplitMix64(SEED_ABSTIMM_ZIEHUNG + 100_000 * code + 100 * je + i)
            for _ in range(ziehungen):
                etiketten, y = ziehe_etiketten(rng, halle, je)
                maske = np.ones(len(halle), dtype=bool)
                maske[etiketten] = False
                for al in V.ALPHAS:
                    F = V.spreading_werte(zerlegungen[al], len(halle), etiketten, y)
                    for name, p in spreading_verfahren(F, maske, q_wahr).items():
                        summen.setdefault((je, name, al), []).append(H.anteil_richtig(p, halle, maske))
    gewaehlt = {}
    for je in ETIKETTEN:
        namen = sorted({n for j, n, _ in summen if j == je})
        gewaehlt[str(je)] = {n: max(V.ALPHAS, key=lambda al: (round(float(np.mean(summen[(je, n, al)])), 12), -al)) for n in namen}
    return gewaehlt


def gegner_zelle(schluessel: str, alphas: dict, netze: int = None, ziehungen: int = None, saettigung: bool = True) -> dict:
    """Test aller Verfahren auf eigenen Ziehungen (bei den Zufallshallen auch auf eigenen Netzen, die Gitterhallen sind ein einziges Netz); je Etikettzahl
    Mittel, Median und Zahl der Ziehungen ab 0,9, dazu je Klasse und Anteil an A."""
    code, art, (n0, n1), m_x, q_wahr = GEGNER_NETZE[schluessel]
    plan = plan_netze(schluessel)
    netze = plan["test_netze"] if netze is None else netze
    ziehungen = plan["test_ziehungen"] if ziehungen is None else ziehungen
    roh = {je: {} for je in ETIKETTEN}
    klassen = {je: {} for je in ETIKETTEN}
    anteil_a = {je: {} for je in ETIKETTEN}
    satt = {je: [] for je in ETIKETTEN}
    for i in range(netze):
        A, halle = gegner_netz(schluessel, SEED_TEST_NETZ + 1000 * code + i)
        vektor = V.zweiter_vektor(A)
        benoetigt = sorted({al for je in ETIKETTEN for al in alphas[str(je)].values()} | ({V.ALPHAS[-2], V.ALPHAS[-1]} if saettigung else set()))
        zerlegungen = {al: V.spreading_zerlegung(A, al) for al in benoetigt}
        for je in ETIKETTEN:
            rng = SplitMix64(SEED_TEST_ZIEHUNG + 100_000 * code + 100 * je + i)
            for _ in range(ziehungen):
                etiketten, y = ziehe_etiketten(rng, halle, je)
                maske = np.ones(len(halle), dtype=bool)
                maske[etiketten] = False
                _, vorhersagen = harmonische_verfahren(A, halle, vektor, etiketten, y, maske, q_wahr)
                F_zwischen = {al: V.spreading_werte(zerlegungen[al], len(halle), etiketten, y) for al in benoetigt}
                for name, al in alphas[str(je)].items():
                    vorhersagen[name] = spreading_verfahren(F_zwischen[al], maske, q_wahr)[name]
                if saettigung:
                    satt[je].append([H.anteil_richtig(V.spreading_normiert(F_zwischen[al], maske), halle, maske) for al in (V.ALPHAS[-2], V.ALPHAS[-1])])
                for name, p in vorhersagen.items():
                    roh[je].setdefault(name, []).append(H.anteil_richtig(p, halle, maske))
                    ka, kb = H.je_klasse_richtig(p, halle, maske)
                    klassen[je].setdefault(name, []).append((ka + kb) / 2)
                    anteil_a[je].setdefault(name, []).append(H.anteil_an_a(p, maske))
    ergebnis = {"schluessel": schluessel, "netze": netze, "ziehungen_je_netz": ziehungen, "anteil_a_wahr": q_wahr, "je": {}}
    for je in ETIKETTEN:
        zeilen = {}
        for name, w in roh[je].items():
            w = np.array(w)
            zeilen[name] = {
                "mittel": float(w.mean()), "median": float(np.median(w)), "ab09": int(np.sum(w >= 0.9)), "n": int(len(w)),
                "je_klasse": float(np.mean(klassen[je][name])), "anteil_a": float(np.mean(anteil_a[je][name])),
                "alpha": alphas[str(je)].get(name),
            }
        eintrag = {"verfahren": zeilen}
        if saettigung:
            s = np.array(satt[je]).mean(axis=0)
            eintrag["saettigung_ls_norm"] = [float(s[0]), float(s[1])]
        ergebnis["je"][str(je)] = eintrag
    return ergebnis


def spektral_vergleich(zellen: dict, netze=GEGNER_VIER) -> list:
    """Je Netz und Etikettzahl: Spektralschnitt gegen das beste Verfahren ohne wahre Anteile; Lage „vorn“, „gleichauf“ (Abstand unter 0,001) oder „dahinter“."""
    aus = []
    for schluessel in netze:
        for je in ETIKETTEN:
            v = zellen[schluessel]["je"][str(je)]["verfahren"]
            bestes = max(OHNE_WAHRE_ANTEILE, key=lambda n: v[n]["mittel"])
            abstand = v["spektral"]["mittel"] - v[bestes]["mittel"]
            lage = "gleichauf" if abs(abstand) < GLEICHAUF else ("vorn" if abstand > 0 else "dahinter")
            aus.append({"netz": schluessel, "je": je, "spektral": v["spektral"]["mittel"], "bestes": bestes, "bestes_wert": v[bestes]["mittel"],
                        "abstand": abstand, "lage": lage})
    return aus
