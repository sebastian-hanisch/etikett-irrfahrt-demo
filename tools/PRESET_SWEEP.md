# Preset-Seed

Die Handpresets sind exakt. Für die vier erzeugten Presets gilt ein gemeinsamer Zufalls-Seed: **der kleinste Seed ab 1, bei dem jedes der vier die häufigste Lage seiner
Messzelle zeigt** (Netz und Etikettziehung hängen am Seed). Geprüft wurde:

| Preset | Kriterium | Seed 7 |
|---|---|---|
| Gitterhallen: ½ kippt selten | nicht gekippt, richtig mit ½ mindestens 0,85, verschiedene Nachbarzahlen | richtig 0,911; 3 gegen 4 |
| Streuende Grade: meistens gekippt | gekippt, zum Etikett mit mehr Nachbarn | Klasse B; 7 gegen 11 |
| Gleicher Grad: flach, nicht gekippt | nicht gekippt, Spanne unter 0,1, richtig mit ½ mindestens 0,99 | Spanne 0,050; richtig 0,999 |
| Ungleiche Hallen 80/20 | richtig mit ½ unter 0,5 (die Mehrheit der Ziehungen dieser Zelle liegt dort: Median 0,217) | richtig 0,213 |

Die Einzelziehung ist damit nicht zufällig gewählt, sondern zeigt die häufigste Lage; die Häufigkeiten selbst stehen in den Messreihen der Experimente 2 bis 4.
