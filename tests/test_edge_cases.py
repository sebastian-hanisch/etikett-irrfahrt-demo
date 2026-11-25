"""Randfälle: Komponente ohne Etikett, benachbarte Etiketten, Etikett mit Grad 1, Werte auf der Schwelle, leere Auswahlen."""

import numpy as np
import pytest

import etk_harmonisch as H
import etk_messung as M
import etk_netze as N
import etk_zufallshallen as Z


def _A(n, kanten):
    return Z.adjazenz_aus_kanten(n, kanten)


@pytest.mark.parametrize("verfahren", ["lu", "cg", "auto"])
def test_komponente_ohne_etikett_hat_kein_f(verfahren):
    A = _A(5, [(0, 1), (2, 3), (3, 4)])
    with pytest.raises(ValueError):
        H.werte(A, [0, 1], [1.0, 0.0], verfahren)
    assert H.werte(A, [0, 4], [1.0, 0.0], verfahren) == pytest.approx([1, 1, 0, 0, 0])      # beide Komponenten haben ein Etikett


def test_komponente_ohne_etikett_in_bruechen():
    g = N.netz("x", 5, [(0, 1), (2, 3), (3, 4)])
    with pytest.raises(ValueError):
        H.bruch_werte(N.nachbarn(g), {0: 1, 1: 0})


def test_benachbarte_etiketten_und_etikett_mit_grad_eins():
    # Weg 0 – 1 – 2 – 3, Etiketten auf 0 (A) und 1 (B): hinter B ist nichts mehr als B zu treffen
    A = _A(4, [(0, 1), (1, 2), (2, 3)])
    assert H.werte(A, [0, 1], [1.0, 0.0]) == pytest.approx([1, 0, 0, 0])
    # Anhänger am Etikett: Platz 3 hängt nur an A
    A = _A(4, [(0, 1), (1, 2), (0, 3)])
    assert H.werte(A, [0, 2], [1.0, 0.0]) == pytest.approx([1, 0.5, 0, 1])


def test_alle_plaetze_beschriftet_oder_nur_einer_frei():
    A = _A(3, [(0, 1), (1, 2)])
    assert H.werte(A, [0, 1, 2], [1.0, 0.0, 1.0]) == pytest.approx([1, 0, 1])
    f = H.werte(A, [0, 2], [1.0, 0.0])
    maske = np.array([False, True, False])
    assert f[1] == pytest.approx(0.5) and H.anteil_richtig(H.vorhersage(f, 0.5), np.array([0, 0, 1]), maske) == 0.5


def test_gleiche_etikettwerte_geben_konstante_werte():
    A = _A(6, N.hand_netz(N.EINE_TUER).kanten)
    assert H.werte(A, [0, 5], [1.0, 1.0]) == pytest.approx([1] * 6)
    assert H.werte(A, [0, 5], [0.0, 0.0]) == pytest.approx([0] * 6)


def test_doppeltes_etikett_abgewiesen():
    A = _A(3, [(0, 1), (1, 2)])
    with pytest.raises(ValueError):
        H.werte(A, [0, 0], [1.0, 0.0])


def test_cmn_anteil_an_den_raendern_abgewiesen():
    for q in (0.0, 1.0):
        with pytest.raises(ValueError):
            H.schwelle_cmn(0.5, q)


def test_zu_viele_etiketten_je_halle():
    with pytest.raises(ValueError):
        M.ziehe_etiketten(M.SplitMix64(1), np.array([0, 0, 1]), 2)


def test_keine_gezielte_ziehung_wenn_es_sie_nicht_gibt():
    halle = np.array([0, 0, 1, 1])
    grad = np.array([2, 2, 5, 7])
    assert M.ziehe_gleiche_grade(M.SplitMix64(1), halle, grad) is None


def test_leere_zusammenfassung():
    assert M.zusammenfassen([]) == {"ziehungen": 0}


def test_kleinste_groesse_des_reglers_geht_ueberall():
    """a = 6, zehn Etiketten je Halle: auch die kleine Halle der ungleichen Hallen (14 Plätze) reicht."""
    import etk_constants as C
    import etk_szenario as S

    for netz in C.NETZE:
        for je in C.ETIKETTEN:
            sz = S.baue_szene(S.Settings(netz=netz, a=C.A_MIN, etiketten=je, quer="a"))
            assert len(sz.etiketten) == (2 if netz == C.NETZ_HAND else 2 * je)
            assert (sz.A != sz.A.T).nnz == 0
