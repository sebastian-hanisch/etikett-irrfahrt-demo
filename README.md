# Welches Etikett trifft die Irrfahrt zuerst? – Lernen mit wenigen Etiketten auf Netzen – Streamlit-Demo

<!-- TODO nach dem Deploy: direkt hierher den Live-Link setzen (Leerzeile davor und danach):
**[→ Demo live ausprobieren](https://sebastianhanisch-etikett-irrfahrt-demo.streamlit.app/)** -->

Demo der Reihe „Irrfahrten auf Netzen“ in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“.
Die Demo „Trefferzeit“ fragt, wie viele Schritte die Irrfahrt im Mittel bis zu einem Ziel braucht. Diese Demo setzt auf dem Netz zwei Ziele mit verschiedenen
Etiketten und fragt, welches die Irrfahrt zuerst trifft. Diese Wahrscheinlichkeit ist zugleich ein einfaches Verfahren, um wenige Etiketten auf ein ganzes Netz auszubreiten.

## Warum dieses Problem

Auf einem Netz sind wenige Plätze beschriftet (Klasse A oder B), die übrigen sollen eingeteilt werden. Die harmonische Lösung (jeder Platz ist der Mittelwert seiner Nachbarn) ist
dafür ein bekannter Weg. **Flach ist noch nicht gekippt:** Werden die Werte flach und haben die zwei Etikettplätze verschieden viele Nachbarn, landen mit der Schwelle ½ oft
fast alle bei dem mit mehr Nachbarn (gemessen auf zufällig verdrahteten Hallen). Hat dagegen jeder Platz gleich viele Nachbarn, kippte in den gemessenen Zellen mit höchstens etwa
einer Querkante je vier Plätze einer Halle keine Ziehung, obwohl die Werte auch dort flach werden. Bei sehr vielen Querkanten schützt gleicher Grad nicht sicher.
Nichts davon ist neue Mathematik.

## Modell

* **Netz:** einfach, ungerichtet. Zwei Hallen; die Klasse eines Platzes ist seine Halle (links A, rechts B). Beschriftet sind je Halle 1, 3 oder 10 Plätze.
* **Werte:** f = 1 auf den Etiketten A, f = 0 auf den Etiketten B, sonst der Durchschnitt der Nachbarn (L_UU f_U = −L_UE y_E). f(x) ist die Wahrscheinlichkeit, dass die Irrfahrt
  (jeder Nachbar gleich wahrscheinlich) ab x zuerst ein Etikett A trifft.
* **Schwellen:** ½; am Mittel der Werte (nimmt gleiche Anteile an; das ist bei zwei Klassen class mass normalization (CMN) mit q = ½); CMN mit einem Anteil q; Anteilsschwelle
  (die obersten q der Werte bekommen A, gleiche Werte an der Grenze anteilig).
* **Gekippt (einseitig):** mindestens 90 % der unbeschrifteten Plätze bekommen mit der Schwelle ½ dieselbe Klasse. Genau auf der Schwelle (Toleranz 1e-12) zählt halb richtig und zu keiner Seite.
* **Netze:** zwei Hallen von Hand (Dreiecke {0, 1, 2} und {3, 4, 5} mit ein bis drei Türen, darunter die Drei-Türen-Variante 0–3, 0–4, 1–3); **Gitterhallen** a × a mit Türen
  zwischen den Randspalten (eine Tür oder a gleichmäßig verteilte); **Zufallshallen mit streuenden Graden** (innen round(4,5 · Größe) zufällige Kanten, dazu m_x zufällige
  Querkanten); **Zufallshallen mit gleichem Grad** (jeder Platz genau 9, bei einer Querkante je Platz 10 Nachbarn; die Querkanten paaren verschiedene Plätze; Stummelpaarung mit
  Kantentausch, nicht exakt gleichverteilt). Gerechnet wird auf der größten Komponente; liegt eine Halle nicht zu mindestens 90 % darin, wird neu gezogen
  (in den Messreihen kam das nicht vor).
* **Zufall:** SplitMix64 (`etk_rng.py`), nur Ganzzahlen für Netze und Etiketten. Feste Zufalls-Seeds je Messreihe in `etk_messung.py`.

Formeln und Lesehilfe stehen im 📐-Expander der App.

## Methodik

Fünf Experimente:

1. **Drei Wege, eine Zahl** (Handnetz): Gleichungssystem in Brüchen, Irrfahrten zählen (100 bis 20 000), ausbreiten und festhalten; die Farbe heißt „Spannung“, das ist dasselbe Gleichungssystem.
2. **Flach ist noch nicht gekippt:** beide Bauarten nebeneinander, eine Ziehung live und die Messreihe. Je Zelle 40 Netze × 10 Ziehungen (ein Etikett je Halle); bei streuenden
   Graden zusätzlich 40 × 10 gezielte Ziehungen, bei denen beide Etikettplätze gleich viele Nachbarn haben.
3. **Die zweite Schwelle und ihr Preis:** 80/20 (640 + 160 Plätze) und 50/50 (400 + 400), je 160 Querkanten, 40 Netze × 10 Ziehungen.
4. **Gegen die Gegner:** harmonisch (½, Mittel), label spreading roh und massennormiert, nächstes Etikett, Spektralschnitt; bei 80/20 zusätzlich die Anteilsschwellen. Je Zelle
   1, 3 oder 10 Etiketten je Halle, Mittel „richtig“. α für label spreading je Zelle aus {0,5; 0,9; 0,99; 0,999; 0,9999; 0,99999; 0,999999} auf **eigenen** Ziehungen
   gewählt (10 × 10; Gitter 100 Ziehungen), Test mit anderen Zufalls-Seeds (40 × 10; Gitter 400 Ziehungen). Bei den Zufallshallen sind auch die Netze für Abstimmung und
   Test verschieden; die Gitterhallen sind ein einziges Netz, dort sind nur die Ziehungen getrennt.
5. **Zählen am Handnetz:** alle Wahlen von ein bis drei Türen und alle neun Etikettpaare, in Brüchen.

Vorgerechnet mit `python tools/vorrechnen.py <Teil>` (Datei `daten/vorgerechnet.json`).

## Befunde (gemessen)

Alle Zahlen gelten für die genannten Netze und Zufalls-Seeds. „Richtig“ = Anteil richtiger unbeschrifteter Plätze (Gleichstand halb).

### A. Handnetze (exakt)

* Eine Tür (2–3) und zwei Türen (2–3, 0–5): mit Schwelle ½ in allen 9 Etikettpaaren 36 von 36 Zuordnungen richtig.
* Drei Türen (0–3, 0–4, 1–3), A = 0 (4 Nachbarn), B = 5 (2 Nachbarn): f(1…4) = 41/49, 45/49, 29/49, 26/49. Mit ½ sind 2 von 4 falsch, mit der Schwelle am Mittel 141/196 alle 4 richtig.
  Wählt man in CMN q = ¾, liegt die Schwelle bei 47/102 und alle vier Plätze gehen an A.
* Alle Türwahlen und Paare, „mindestens ein Platz strikt falsch“ bei ½: 0 von 81 (eine Tür), 72 von 324 (zwei), 324 von 756 (drei); zählt man Werte genau ½ mit, 90 und 414.
  Die Schwelle am Mittel stellt in keinem der 1 161 Fälle einen Platz auf die falsche Seite; bei drei Türen liegt in 36 Fällen ein Platz genau auf ihr. Das gilt für dieses Netz mit sechs Plätzen.
* „Ausbreiten und festhalten“ (Etiketten auf 1 und 4, Start 0): größter Fehler höchstens 0,001 nach 13 Runden (eine Tür) bzw. 16 Runden (zwei Türen).
* **Der Klumpen** (m freie Plätze, alle verbunden; A an a, B an b anderen): die übrigen Plätze haben genau a/(a+b), die Nachbarn von A und B liegen genau 1/(m+1) auseinander.
  Bei a : b = 3 : 1 (m = 10: 17/22, 15/22, 3/4) bekommen mit ½ alle Klasse A; bei 2 : 2 (6/11, 5/11, ½) kippt nichts, obwohl die Werte ebenso flach sind.

### B. Flach und gekippt auf Zufallshallen

Je Zelle 400 Ziehungen mit einem Etikett je Halle. „Verschiedene Grade“: davon die Ziehungen, bei denen die zwei Etikettplätze verschieden viele Nachbarn haben.
„Gezielt gleich“: eine eigene Reihe mit gleich vielen Nachbarn an beiden Etikettplätzen.

| Plätze, Querkanten | streuend: einseitig | davon verschiedene Grade | gezielt gleich | streuend: richtig mit ½ (Mittel / Median / Ziehungen ≥ 0,9) | streuend: Mittel-Schwelle | gleicher Grad: einseitig | gleicher Grad: richtig ½ / Mittel-Schwelle |
|---|---|---|---|---|---|---|---|
| 200, 10 | 41 | 41 von 362 | 0 | 0,941 / 1,000 / 349 | 1,000 | 0 | 1,000 / 1,000 |
| 200, 24 | 141 | 141 von 349 | 0 | 0,808 / 0,965 / 231 | 0,999 | 0 | 0,999 / 1,000 |
| 200, 100 | 337 | 337 von 369 | 1 | 0,572 / 0,515 / 33 | 0,976 | 0 | 0,985 / 0,987 |
| 800, 20 | 132 | 132 von 366 | 0 | 0,831 / 0,996 / 259 | 1,000 | 0 | 1,000 / 1,000 |
| 800, 100 | 328 | 327 von 366 | 4 | 0,579 / 0,506 / 51 | 0,999 | 0 | 0,999 / 0,999 |
| 800, 400 | 380 | 368 von 369 | 83 | 0,520 / 0,503 / 7 | 0,956 | 0 | 0,936 / 0,956 |
| 3 200, 40 | 239 | 239 von 364 | 0 | 0,700 / 0,503 / 158 | 1,000 | 0 | 1,000 / 1,000 |
| 3 200, 400 | 379 | 370 von 370 | 117 | 0,525 / 0,501 / 16 | 0,998 | 0 | 0,997 / 0,997 |
| 3 200, 1 600 | 390 | 370 von 370 | 296 | 0,510 / 0,500 / 6 | 0,944 | 7 | 0,839 / 0,904 |
| 6 272, 56 | nicht gemessen | – | – | – | – | 0 | 1,000 / 1,000 |
| 6 272, 784 | nicht gemessen | – | – | – | – | 0 | 0,998 / 0,999 |
| 6 272, 3 136 | nicht gemessen | – | – | – | – | 36 | 0,850 / 0,915 |

* Mit einer Querkante (streuend; 200, 800, 3 200 Plätze) war in keiner der 400 Ziehungen je Zelle etwas einseitig, richtig mit ½ 1,000.
* **Richtung:** Über alle Zellen mit streuenden Graden ging eine einseitige Ziehung mit verschiedenen Etikettgraden 2 325-mal an den Platz mit mehr Nachbarn und 0-mal an den anderen.
* **Flach allein kippt nicht:** gleicher Grad, 3 200 Plätze, 400 Querkanten: Spanne (95 %- minus 5 %-Quantil) im Median 0,0127, bei streuenden Graden 0,0129; mit gleichem Grad 0 von 400 einseitig.
* **Wo gleicher Grad nicht mehr schützt:** Haben alle Plätze 10 Nachbarn (eine Querkante je Platz), waren bei 200 und 800 Plätzen 0 Ziehungen einseitig, bei 3 200 Plätzen 7 von 400,
  bei 6 272 Plätzen 36 von 400. In den zwei großen Zellen war ½ nur zu 0,839 bzw. 0,850 richtig, die Schwelle am Mittel zu 0,904 bzw. 0,915, der Spektralschnitt zu 1,000.
  Bei streuenden Graden mit gezielt gleichen Etikettgraden: 800 Plätze und 400 Querkanten 83 von 400, 3 200 / 400: 117, 3 200 / 1 600: 296.
* **Rangfolge:** Flache Werte können die Hallen noch gut ordnen: in der Zelle streuend, 3 200 Plätze, 1 600 Querkanten ist die Fläche unter der ROC-Kurve (AUC) im Mittel 0,961 bei einer Spanne von 0,0039 (Median).
* **Gitterhallen** (a gleichmäßig verteilte Türen, ein Netz je Größe, 200 Ziehungen): bei 200, 800, 3 200 und 6 272 Plätzen höchstens 4 von 200 einseitig, richtig mit ½ im Mittel
  0,876 bis 0,878, obwohl die Etikettplätze verschieden viele Nachbarn haben können (2 bis 4). Die Spanne sinkt von 0,600 auf 0,465: bis zu dieser Größe bleiben die Werte dort weit
  gestreut. Mit einer Tür war in keiner Ziehung etwas einseitig. Größer ist nicht gemessen.

### C. Die zweite Schwelle (80/20, 160 Querkanten, 40 Netze × 10 Ziehungen)

Je Zelle richtig / Mittel der Trefferanteile je Klasse / Anteil der Plätze an die große Halle (Klasse A).

| Schwelle (Vorwissen) | 1 Etikett je Halle | 10 je Halle |
|---|---|---|
| ½ (keines) | 0,496 / 0,550 / 0,44 | 0,987 / 0,990 / 0,80 |
| am Mittel (nimmt gleiche Anteile an, hier falsch) | 0,962 / 0,975 / 0,76 | 0,970 / 0,982 / 0,78 |
| CMN mit dem wahren Anteil q = 0,8 | 0,801 / 0,500 / 1,00 | 0,808 / 0,502 / 1,00 |
| Anteilsschwelle (kennt q) | 0,993 / 0,991 / 0,80 | 0,992 / 0,995 / 0,80 |

* Bei ½ und einem Etikett ist der Median 0,217 bei einem Mittel von 0,496: das Mittel allein beschreibt die Zelle nicht.
* Versagt hat die CMN-Formel mit dem wahren Anteil **auf den harmonischen Werten**: praktisch alle Plätze gehen an die große Halle. Dieselbe Formel auf label spreading (α abgestimmt) versagt nicht
  (0,953 bis 0,975 bei 1 bis 10 Etiketten).
* Bei gleich großen Hallen (400 + 400, 160 Querkanten) ist CMN mit q = ½ dasselbe wie die Schwelle am Mittel (richtig 0,996 bei einem Etikett).

### D. Gegen die Gegner

Mittel „richtig“, je Zelle 1 / 3 / 10 Etiketten je Halle.

| Verfahren | streuend 400 + 400, 400 Querkanten | streuend 400 + 400, 20 Querkanten | Gitterhallen a = 20, 20 Türen | 80/20, 160 Querkanten |
|---|---|---|---|---|
| harmonisch, ½ | 0,529 / 0,602 / 0,880 | 0,847 / 1,000 / 1,000 | 0,884 / 0,937 / 0,965 | 0,496 / 0,652 / 0,987 |
| harmonisch, Mittel | 0,956 / 0,974 / 0,977 | 1,000 / 1,000 / 1,000 | 0,952 / 0,961 / 0,971 | 0,962 / 0,968 / 0,970 |
| label spreading roh | 0,877 / 0,943 / 0,967 | 1,000 / 1,000 / 1,000 | 0,935 / 0,958 / 0,977 | 0,910 / 0,941 / 0,962 |
| label spreading massennormiert | 0,957 / 0,973 / 0,978 | 1,000 / 1,000 / 1,000 | 0,952 / 0,970 / 0,983 | 0,965 / 0,971 / 0,973 |
| nächstes Etikett | 0,720 / 0,732 / 0,784 | 0,971 / 0,974 / 0,979 | 0,886 / 0,915 / 0,950 | 0,749 / 0,770 / 0,808 |
| Spektralschnitt | 0,996 / 0,997 / 0,997 | 1,000 / 1,000 / 1,000 | 1,000 / 1,000 / 1,000 | 0,975 / 0,986 / 0,986 |
| Anteilsschwelle (wahres q), harmonisch | – | – | – | 0,993 / 0,994 / 0,992 |

* Gegen die Verfahren ohne wahre Anteile liegt der Spektralschnitt in 8 von 12 Zellen vorn, in 3 gleichauf (Abstand unter 0,001) und in 1 höchstens 0,002 dahinter
  (80/20, 10 Etiketten: 0,986 gegen 0,987 mit Schwelle ½). Die Anteilsschwelle (kennt q) liegt in allen drei 80/20-Zellen vor ihm. Solche Abstände sind nur als Band zu lesen.
* Mit derselben Korrektur (massennormiert) liegt label spreading etwa gleichauf mit der Schwelle am Mittel, auf den Gitterhallen bei 3 und 10 Etiketten darüber. Roh und massennormiert unterscheiden
  sich in der Entscheidungsregel und im abgestimmten α. Auf den Gitterhallen wählt die Abstimmung massennormiert den oberen Rand α = 0,999999; mit α = 0,99999 ist das Ergebnis bis auf 0,0002 gleich.
* Die Schwelle am Mittel erreicht in allen Zellen mit streuenden Graden aus Experiment 2 im Mittel 0,944 bis 1,000.
* **Grund für die Stärke des Spektralschnitts:** Die Klasse ist hier die Halle, also die Zweiteilung, die er sucht (Deutung). Nirgends heißt das „bestes Verfahren“.

## Ehrliche Grenzen

* Nur die genannten Netze, Größen, Querkanten, Etikettzahlen und Zufalls-Seeds sind gemessen. Nicht gemessen: streuende Grade über 3 200 Plätze, gleicher Grad über 6 272 Plätze und mit mehr als
  einer Querkante je Platz, andere mittlere Grade, Gitter über 6 272 Plätze oder mit zufällig gelegten Querkanten, Punktwolken und Bilddaten, mehr als zwei Klassen, ungleichmäßig gezogene Etiketten, Etikettfehler.
* Warum gleicher Grad bei sehr vielen Querkanten nicht mehr sicher schützt, ist nicht untersucht.
* Die Zufallshallen sind erfunden; ein Einsatz in der Praxis ist nicht belegt. Die Klasse ist die Halle, deshalb ist der Spektralschnitt hier stark.
* Dass die Schwelle am Mittel keinen Platz auf die falsche Seite stellt, ist für das Handnetz mit sechs Plätzen über alle Türwahlen und Etikettpaare gezählt und gilt nicht allgemein:
  auf Zufallshallen mit streuenden Graden, 800 Plätzen und 400 Querkanten war sie im Mittel nur zu 0,956 richtig. In 7 der 32 Messzellen mit einem Etikett je Halle (Zufalls- und Gitterhallen) war sie in jeder Ziehung ganz richtig.
* Die Karte der Zufallshallen zeigt nur die Kanten zwischen den Hallen; die Lage der Plätze innerhalb einer Halle hat keine Bedeutung.

## Verifikation

* **Handrechnungen:** Brüche der Handnetze für vier Etikettpaare, Drei-Türen-Variante, CMN-Schwelle 47/102, Runden des Ausbreitens (zusätzlich über die Fehlerrekursion in Brüchen),
  Klumpen (zusätzlich auf dem ausgeschriebenen Netz), Spielerruin f(k) = k/n.
* **Orakel** (`tests/test_oracle_etikett_irrfahrt.py`, unabhängige Rechenwege): Zählung der Wälder aus zwei Bäumen, Trefferzeit-Formel, Identität mit dem Widerstand aus Spannbaum-Zählungen,
  `sklearn` `LabelPropagation` (mit der Adjazenz als Kern und tol 1e-13), dichte Lösung bei mehreren Etiketten, Handzählung des Experiments 5 ganz über Wälder, Zählung einer
  Messzelle mit einer eigenen Schleife. Einmal beim Erstellen lief derselbe Vergleich außerhalb der Suite auf 400 Netzen (Wälder, Trefferzeiten, LU, CG), 250 Netzen (Identität),
  220 Netzen (sklearn, label spreading, Poisson learning, PageRank), 200 Netzen (Spektralschnitt gegen dichten Löser) und 308 Klumpen ohne Abweichung.
* **Eigenschaftstests:** Werte zwischen den Nachbarwerten, Etiketten tauschen (f → 1 − f), Umnummerieren, Kantengewichte skalieren, träge Irrfahrt, CMN mit q = ½ = Schwelle am Mittel, gleiche Zufalls-Seeds.
* **Zahlen dieser README:** `tests/test_claims.py` vergleicht die Zahlen mit `daten/vorgerechnet.json` bzw. rechnet sie neu; ein Teil der Messreihen (alle sieben Zellen der
  Zufallshallen mit 200 Plätzen, zwei der sieben mit 800 Plätzen, drei große Zellen, zwei Gitterhallen, eine Gegnerzelle samt α-Wahl) wird dort mit einem Band neu gerechnet, die
  übrigen Zellen nur gegen die Datei geprüft.
* **Oberfläche:** AppTest (Standard, jeder Button, jedes Preset mit Verdikt-Zeile, Permalink, jeder Zellen-Schalter der Experimente 2 bis 5, größte Netze), Footer, Layout, ausblendbare Regler.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen |
| `app.py` | Streamlit-App |
| `daten/vorgerechnet.json` | vorgerechnete Messreihen |
| `etk_constants.py` | Netze, Regler-Grenzen, Presets, Farben |
| `etk_daten.py` | lädt die vorgerechneten Messreihen |
| `etk_evaluation.py` | Auswertung der gezeigten Instanz, Verdikte, Zahlenformate |
| `etk_hand.py` | Ausbreiten und festhalten, Klumpen, Zählung aller Türwahlen |
| `etk_harmonisch.py` | harmonische Werte (LU, CG, Brüche), Schwellen und Kennzahlen |
| `etk_irrfahrt_sim.py` | Irrfahrt bis zum ersten Treffer eines Etiketts, vektorisiert |
| `etk_layout.py` | fester Kopf |
| `etk_messung.py` | Messreihen, Gegner-Abstimmung, Zufalls-Seeds |
| `etk_netze.py` | Netze: Handnetze, Gitterhallen |
| `etk_presets.py` | Permalink, Presets, ausblendbare Regler |
| `etk_rng.py` | SplitMix64 |
| `etk_szenario.py` | Instanz aus den Einstellungen |
| `etk_verfahren.py` | label spreading, nächstes Etikett, Spektralschnitt, Poisson learning, PageRank |
| `etk_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `etk_zufallshallen.py` | zwei Bauarten von Zufallshallen |
| `tools/vorrechnen.py` | rechnet die Messreihen vor |
| `tools/PRESET_SWEEP.md` | Wahl des Preset-Seeds |
| `requirements.txt`, `requirements-dev.txt` | Bibliotheken |
| `tests/` | Unit-, Orakel-, Eigenschafts-, Claims- und App-Tests |

## Verwandte Demos

* „GCN“: dieselbe Aufgabenklasse (halbüberwachtes Lernen auf einem Netz), anderes Verfahren: dort werden Merkmale geglättet und Gewichte gelernt, hier werden nur Etiketten ausgebreitet. Andere Netze, deshalb keine Rangaussage.
* „Meinungsbildung“: Friedkin–Johnsen mit Empfänglichkeit 0 an den Etiketten und 1 an allen anderen Plätzen ist dieselbe Lösung (im Test in Brüchen nachgerechnet).
* „Quadratische Platzierung“: verwandtes Gleichungssystem mit weichen Ankern, dort Platzierung. „Voter-Modell“: Gewinnchance einer anderen Dynamik. „Spektrale Schnitte“, „Spectral Clustering“: der Spektralschnitt.
* „Pendelzeit“: Fragt man statt „welches zuerst?“, wie viel Strom dabei fließt, erhält man einen Widerstand, und mit ihm die Dauer des Wegs hin und zurück.

## Bewusst nicht umgesetzt

* Mehr als zwei Klassen, Etikettfehler, aktive Auswahl der Etikettplätze, gelernte Gewichte oder Merkmale.
* p-Laplace, iterierter Laplace, Poisson learning als eigenes Verfahren bei mehreren Etiketten (nur der Kasten bei je einem Etikett).
* Ein Literaturwert-Test: offen, weil keine Zahl der Quellen auf diesen Netzen vorliegt.
* PDF-Export, Ausklapper „In einfachen Worten“ (erst mit einer Erklärseite), Auswahl per Mausklick auf die Karte (die Auswahl geht über die Seitenleiste und Experiment 5).

## Literatur

Gelesen wurden die genannten Abschnitte: Zhu, Ghahramani, Lafferty, ICML 2003 (§3.1 harmonische Lösung, Irrfahrt, Spannung; §4 CMN; §7 Schieflage mit fester Schwelle). Zhou, Bousquet, Lal, Weston,
Schölkopf, NIPS 2003 (§2 bis §4, label spreading). Nadler, Srebro, Zhou, NIPS 2009: ein Satz über den Grenzwert sehr vieler unbeschrifteter Punkte bei festen Etiketten, keiner über ein einzelnes
endliches Netz oder Gitter mit festem Grad. Alamgir, von Luxburg, NIPS 2011 (§5, Vorzeichenform der Identität mit dem Widerstand). Holtz u. a., NeurIPS 2024 (§4, Abzug des Mittelwerts).
Calder u. a., ICML 2020 (§1 und §2, Algorithmus 1, Poisson learning). Nichts auf dieser Seite ist als neu gemeint.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Entwickelt mit Python 3.14, getestet in der CI mit Python 3.12.

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Die Suite hat 580 Tests.

Gebaut mit Streamlit, Plotly, NumPy und SciPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Irrfahrten auf Netzen: Trefferzeit bis Schnitt](https://sebastianhanisch.net/konzepte-irrfahrten.html).
