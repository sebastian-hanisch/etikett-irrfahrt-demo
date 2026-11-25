"""Rechnet die Messreihen der Seite vor und schreibt `daten/vorgerechnet.json`.

Aufruf (aus dem Demo-Ordner), ein Teil je Lauf, damit kein Lauf lange dauert:
    python tools/vorrechnen.py kipp_streuend
    python tools/vorrechnen.py kipp_gleich_klein
    python tools/vorrechnen.py kipp_gleich_gross
    python tools/vorrechnen.py gitter
    python tools/vorrechnen.py gegner <Netzschlüssel> [<Netzschlüssel> …]

Jeder Teil ersetzt nur seine eigenen Einträge in der Datei. Die Zufalls-Seeds stehen in `etk_messung.py`."""

import json
import sys
import time
from pathlib import Path

WURZEL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WURZEL))

import etk_messung as M  # noqa: E402

DATEI = WURZEL / "daten" / "vorgerechnet.json"
KIPP_STREUEND = [(a, s) for a in (10, 20, 40) for s in ("1", "a", "viertel", "N")]
KIPP_GLEICH_KLEIN = [(a, s) for a in (10, 20, 40) for s in ("a", "viertel", "N")]
KIPP_GLEICH_GROSS = [(56, s) for s in ("a", "viertel", "N")]
GITTER_A = (10, 20, 40, 56)


def laden() -> dict:
    if DATEI.exists():
        return json.loads(DATEI.read_text(encoding="utf-8"))
    return {}


def speichern(daten: dict) -> None:
    DATEI.parent.mkdir(exist_ok=True)
    DATEI.write_text(json.dumps(daten, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def merke(abschnitt: str, schluessel: str, wert) -> None:
    daten = laden()
    daten.setdefault(abschnitt, {})[schluessel] = wert
    speichern(daten)


def kipp(bauart: str, zellen, start: float) -> None:
    for a, stufe in zellen:
        t = time.time()
        z = M.kipp_zelle(bauart, a, stufe)
        merke("kipp", f"{bauart}_{a}_{stufe}", z)
        alle = z["alle"]
        print(f"{bauart:8s} a={a:2d} {stufe:7s} m_x={z['querkanten']:5d} einseitig {alle['einseitig']:3d}/{alle['ziehungen']} "
              f"(ungleich {z['verschiedene'].get('einseitig', 0)}/{z['verschiedene'].get('ziehungen', 0)}, mehr {alle['zu_mehr_nachbarn']} weniger {alle['zu_weniger_nachbarn']}) "
              f"gezielt {z['gezielt'].get('einseitig', '-')}/{z['gezielt']['ziehungen']} halb {alle['halb_mittel']:.3f}/{alle['halb_median']:.3f} ({alle['halb_ab09']}) "
              f"mittel {alle['mittel_mittel']:.3f} spektral {alle['spektral_mittel']:.3f} spanne {alle['spanne_median']:.4f} auc {alle['auc_mittel']:.3f} "
              f"grad {z['grad_min']}..{z['grad_max']} Ø{z['grad_mittel']:.2f} neu {z['neu_gezogen']} | {time.time() - t:.1f} s (gesamt {time.time() - start:.0f} s)", flush=True)


def main(argv) -> None:
    start = time.time()
    teil = argv[0]
    if teil == "kipp_streuend":
        kipp("streuend", KIPP_STREUEND, start)
    elif teil == "kipp_gleich_klein":
        kipp("gleich", KIPP_GLEICH_KLEIN, start)
    elif teil == "kipp_gleich_gross":
        kipp("gleich", KIPP_GLEICH_GROSS, start)
    elif teil == "gitter":
        for a in GITTER_A:
            for k in (1, a):
                z = M.gitter_zelle(a, k)
                merke("gitter", f"{a}_{k}", z)
                al = z["alle"]
                print(f"gitter a={a} Türen {k}: einseitig {al['einseitig']}/{al['ziehungen']} halb {al['halb_mittel']:.3f} mittel {al['mittel_mittel']:.3f} "
                      f"spektral {al['spektral_mittel']:.3f} spanne {al['spanne_median']:.3f} ({time.time() - start:.0f} s)", flush=True)
    elif teil == "gegner":
        for schluessel in argv[1:]:
            alphas = M.abstimmen(schluessel)
            z = M.gegner_zelle(schluessel, alphas)
            merke("gegner", schluessel, z)
            for je in M.ETIKETTEN:
                print(f"{schluessel} je={je}: " + " | ".join(f"{n} {w['mittel']:.4f}/{w['median']:.3f} ({w['ab09']}) k {w['je_klasse']:.3f} an_a {w['anteil_a']:.2f}"
                      + (f" a={w['alpha']}" if w["alpha"] else "") for n, w in z["je"][str(je)]["verfahren"].items()), flush=True)
                print(f"   Sättigung LS normiert {z['je'][str(je)]['saettigung_ls_norm']}")
            print(f"   [{time.time() - start:.0f} s]", flush=True)
    else:
        raise SystemExit(f"unbekannter Teil {teil}")
    print(f"fertig in {time.time() - start:.1f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
