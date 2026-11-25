"""Eigenschaftstests (metamorph) auf Zufallsnetzen mit festen Zufalls-Seeds."""

import numpy as np
import pytest
import scipy.sparse as sp

import etk_harmonisch as H
import etk_messung as M
import etk_verfahren as V
import etk_zufallshallen as Z
from etk_rng import SplitMix64


def _fall(seed, je=1):
    rng = SplitMix64(11_000 + seed)
    hn = Z.baue(rng, "streuend", 20 + rng.below(40), 20 + rng.below(40), 2 + rng.below(30))
    etiketten, y = M.ziehe_etiketten(rng, hn.halle, je)
    maske = np.ones(len(hn.halle), bool)
    maske[etiketten] = False
    return hn, etiketten, y, maske, rng


@pytest.mark.parametrize("seed", range(30))
def test_werte_zwischen_den_nachbarwerten(seed):
    hn, etiketten, y, maske, _ = _fall(seed, 1 + seed % 3)
    f = H.werte(hn.A, etiketten, y)
    assert f.min() >= -1e-12 and f.max() <= 1 + 1e-12
    for i in np.flatnonzero(maske):
        nb = hn.A.indices[hn.A.indptr[i]:hn.A.indptr[i + 1]]
        assert f[nb].min() - 1e-10 <= f[i] <= f[nb].max() + 1e-10
        assert f[i] == pytest.approx(f[nb].mean(), abs=1e-10)


@pytest.mark.parametrize("seed", range(20))
def test_etiketten_tauschen_spiegelt_f(seed):
    hn, etiketten, y, _, _ = _fall(seed, 1 + seed % 3)
    assert H.werte(hn.A, etiketten, 1 - y) == pytest.approx(1 - H.werte(hn.A, etiketten, y), abs=1e-10)


@pytest.mark.parametrize("seed", range(20))
def test_umnummerieren(seed):
    hn, etiketten, y, _, rng = _fall(seed)
    n = len(hn.halle)
    neu = list(range(n))
    rng.shuffle(neu)                                                  # neu[i] = neue Nummer des alten Platzes i
    P = sp.csr_matrix((np.ones(n), (neu, np.arange(n))), shape=(n, n))
    f_alt = H.werte(hn.A, etiketten, y)
    f_neu = H.werte((P @ hn.A @ P.T).tocsr(), [neu[e] for e in etiketten], y)
    assert f_neu[neu] == pytest.approx(f_alt, abs=1e-10)


@pytest.mark.parametrize("seed", range(20))
def test_gewichte_skalieren_und_traege_irrfahrt(seed):
    hn, etiketten, y, _, _ = _fall(seed)
    f = H.werte(hn.A, etiketten, y)
    assert H.werte(3.7 * hn.A, etiketten, y) == pytest.approx(f, abs=1e-9)
    grad = np.asarray(hn.A.sum(axis=1)).ravel()
    # träge Kette: jeder Platz bekommt eine Schleife mit dem Gewicht seines Grads (bleibt mit ½ stehen)
    assert H.werte((hn.A + sp.diags(grad)).tocsr(), etiketten, y) == pytest.approx(f, abs=1e-9)


@pytest.mark.parametrize("seed", range(30))
def test_cmn_mit_halb_ist_die_mittel_schwelle(seed):
    hn, etiketten, y, maske, _ = _fall(seed, 1 + seed % 3)
    f = H.werte(hn.A, etiketten, y)
    a = H.cmn_regel(f, maske, 0.5)
    b = H.vorhersage(f, H.schwelle_mittel(f, maske))
    sicher = np.abs(f - H.schwelle_mittel(f, maske)) > 1e-9
    assert (a[maske & sicher] == b[maske & sicher]).all()


@pytest.mark.parametrize("seed", range(20))
def test_hoehere_schwelle_gibt_a_nie_mehr_plaetze(seed):
    hn, etiketten, y, maske, rng = _fall(seed)
    f = H.werte(hn.A, etiketten, y)
    t1, t2 = sorted((rng.random(), rng.random()))
    assert H.anteil_an_a(H.vorhersage(f, t2), maske) <= H.anteil_an_a(H.vorhersage(f, t1), maske) + 1e-12


@pytest.mark.parametrize("seed", range(20))
def test_gegner_haengen_nicht_an_der_nummerierung(seed):
    hn, etiketten, y, maske, rng = _fall(seed)
    n = len(hn.halle)
    neu = list(range(n))
    rng.shuffle(neu)
    P = sp.csr_matrix((np.ones(n), (neu, np.arange(n))), shape=(n, n))
    B = (P @ hn.A @ P.T).tocsr()
    e_neu = np.array([neu[e] for e in etiketten])
    for alpha in (0.5, 0.99):
        F1 = V.spreading_werte(V.spreading_zerlegung(hn.A, alpha), n, etiketten, y)
        F2 = V.spreading_werte(V.spreading_zerlegung(B, alpha), n, e_neu, y)
        assert F2[neu] == pytest.approx(F1, rel=1e-8, abs=1e-12)
    assert V.naechstes_etikett(B, e_neu, y)[neu] == pytest.approx(V.naechstes_etikett(hn.A, etiketten, y))
    s1 = V.spektralschnitt(V.zweiter_vektor(hn.A), etiketten, y)
    s2 = V.spektralschnitt(V.zweiter_vektor(B), e_neu, y)
    assert s2[neu] == pytest.approx(s1)


@pytest.mark.parametrize("seed", range(10))
def test_gleicher_seed_gleiches_netz_und_gleiche_ziehung(seed):
    a = Z.baue(SplitMix64(seed), "streuend", 100, 100, 24)
    b = Z.baue(SplitMix64(seed), "streuend", 100, 100, 24)
    assert a.kanten == b.kanten and (a.halle == b.halle).all()
    e1 = M.ziehe_etiketten(SplitMix64(seed), a.halle, 3)[0]
    assert e1.tolist() == M.ziehe_etiketten(SplitMix64(seed), b.halle, 3)[0].tolist()
    assert len(set(e1.tolist())) == 6 and (a.halle[e1[:3]] == 0).all() and (a.halle[e1[3:]] == 1).all()


@pytest.mark.parametrize("seed", range(10))
def test_gezielte_ziehung_hat_gleiche_grade(seed):
    hn = Z.baue(SplitMix64(900 + seed), "streuend", 100, 100, 24)
    grad = M.grade_von(hn.A)
    wahl = M.ziehe_gleiche_grade(SplitMix64(seed), hn.halle, grad)
    assert wahl is not None and grad[wahl[0][0]] == grad[wahl[0][1]]
    assert hn.halle[wahl[0][0]] == 0 and hn.halle[wahl[0][1]] == 1
