"""Simulation: der Blockgenerator liefert die SplitMix64-Folge, die vektorisierten Läufe sind gleich einer einfachen Schleife, die Anteile liegen im Band."""

import math

import numpy as np
import pytest

import etk_harmonisch as H
import etk_netze as N
from etk_irrfahrt_sim import BlockZufall, simuliere_erste_ankunft
from etk_rng import SplitMix64


@pytest.mark.parametrize("seed", [0, 1, 5821, 2**63, 2**64 - 1])
def test_blockgenerator_ist_splitmix64(seed):
    skalar = SplitMix64(seed)
    block = BlockZufall(seed)
    werte = np.concatenate([block.u64(3), block.u64(1), block.u64(0), block.u64(40)])
    assert [int(x) for x in werte] == [skalar.next_u64() for _ in range(44)]


def _schleife(g, start, a, b, laeufe, seed):
    """Einfache Referenz mit derselben Ziehungsreihenfolge: in jedem Schritt die offenen Läufer in aufsteigender Nummer."""
    nb = N.nachbarn(g)
    rng = SplitMix64(seed)
    ort, ergebnis = [start] * laeufe, [-1] * laeufe
    offen = list(range(laeufe))
    while offen:
        rest = []
        for i in offen:
            ort[i] = nb[ort[i]][rng.below(len(nb[ort[i]]))]
            if ort[i] in (a, b):
                ergebnis[i] = int(ort[i] == a)
            else:
                rest.append(i)
        offen = rest
    return ergebnis


@pytest.mark.parametrize("g,start,a,b", [(N.hand_netz(N.DREI_TUEREN), 3, 0, 5), (N.hand_netz(N.EINE_TUER), 0, 1, 4), (N.k_tueren(3, 3), 7, 0, 17)],
                         ids=["drei", "eine", "gitter"])
def test_vektorisierte_laeufe_gleich_der_schleife(g, start, a, b):
    for seed in (3, 4711):
        assert simuliere_erste_ankunft(g, start, a, b, 60, seed).tolist() == _schleife(g, start, a, b, 60, seed)


@pytest.mark.parametrize("start", [0, 3])
@pytest.mark.parametrize("seed", [11, 12, 13])
def test_anteil_im_band(start, seed):
    g = N.hand_netz(N.EINE_TUER)
    exakt = float(H.bruch_werte(N.nachbarn(g), {1: 1, 4: 0})[start])                         # 6/7 ab 0, 2/7 ab 3
    R = 20_000
    treffer = simuliere_erste_ankunft(g, start, 1, 4, R, seed)
    assert (treffer >= 0).all()
    assert abs(treffer.mean() - exakt) < 4 * math.sqrt(exakt * (1 - exakt) / R)


def test_start_auf_etikett_und_fehler():
    g = N.hand_netz(N.EINE_TUER)
    assert (simuliere_erste_ankunft(g, 1, 1, 4, 5, 1) == 1).all()
    assert (simuliere_erste_ankunft(g, 4, 1, 4, 5, 1) == 0).all()
    assert (simuliere_erste_ankunft(g, 0, 4, 5, 50, 1, max_schritte=1) == -1).all()           # nach einem Schritt ist noch kein Etikett erreichbar
    with pytest.raises(ValueError):
        simuliere_erste_ankunft(g, 0, 1, 1, 5, 1)
    with pytest.raises(ValueError):
        simuliere_erste_ankunft(N.netz("x", 4, [(0, 1), (2, 3)]), 0, 1, 3, 10, 1)
