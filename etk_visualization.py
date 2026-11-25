"""Plotly-Abbildungen: Netzkarte, Histogramm der Werte, Werteverlauf. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am
Diagramm hängen bleiben. Beschriftungen sind Annotationen."""

import numpy as np
import plotly.graph_objects as go

import etk_constants as C
import etk_netze as N

FARBE_KANTE = "rgba(130,130,130,0.45)"
FARBSKALA = [[0.0, C.COLOR_B], [0.5, "#f2f2f2"], [1.0, C.COLOR_A]]
KLICK_FREI = dict(selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)))
WEBGL_AB = 700          # ab dieser Knotenzahl zeichnet die Karte mit WebGL
RINGE_BIS = 100         # bis zu dieser Knotenzahl markieren Ringe die falsch eingeteilten Plätze


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def knotengroesse(n: int) -> int:
    if n <= 10:
        return 30
    if n <= 100:
        return 15
    if n <= 400:
        return 9
    return 6


def _linien(g: N.Netz, kanten):
    xs, ys = [], []
    for a, b in kanten:
        xs += [g.pos[a][0], g.pos[b][0], None]
        ys += [g.pos[a][1], g.pos[b][1], None]
    return xs, ys


def _hallenrahmen(fig, g: N.Netz, halle, namen=("Halle A (wahr)", "Halle B (wahr)")):
    for h in (0, 1):
        punkte = [g.pos[i] for i in range(g.n) if halle[i] == h]
        xs, ys = [p[0] for p in punkte], [p[1] for p in punkte]
        rand = 0.45 if g.n <= 10 else 0.8
        farbe = C.COLOR_A if h == 0 else C.COLOR_B
        fig.add_shape(type="rect", x0=min(xs) - rand, x1=max(xs) + rand, y0=min(ys) - rand, y1=max(ys) + rand, line=dict(color=farbe, width=1.5, dash="dot"), layer="below")
        fig.add_annotation(x=(min(xs) + max(xs)) / 2, y=max(ys) + rand, text=namen[h], showarrow=False, yshift=10, font=dict(size=12, color=farbe))


def karte(g: N.Netz, halle, werte, etiketten, y, grad, kanten=None, falsch=(), offen=(), beschriftung=None, hover=None, farbtitel: str = "f",
          hoehe: int = 400, knotentext=None) -> go.Figure:
    """Netzkarte: Farbe = Werte, gestrichelte Rahmen = wahre Hallen, Fähnchen an den Etikettplätzen mit ihrer Nachbarzahl, Ringe um falsch (schwarz) und genau
    auf der Schwelle liegende (orange) Plätze. `kanten`: die gezeichneten Kanten (Standard: alle)."""
    fig = go.Figure()
    kanten = g.kanten if kanten is None else kanten
    breite = 0.5 if len(kanten) > 300 else 1.4
    xs, ys = _linien(g, kanten)
    gl = g.n >= WEBGL_AB
    Streu = go.Scattergl if gl else go.Scatter
    fig.add_trace(Streu(x=xs, y=ys, mode="lines", line=dict(color=FARBE_KANTE, width=breite), hoverinfo="skip", showlegend=False))
    groesse = knotengroesse(g.n)
    texte = list(hover) if hover is not None else list(g.knoten)
    marker = dict(size=groesse, line=dict(width=0.8 if g.n > 100 else 1, color="rgba(60,60,60,0.7)"), color=[round(float(w), 4) for w in werte],
                  colorscale=FARBSKALA, cmin=0, cmax=1, showscale=True,
                  colorbar=dict(title=dict(text=farbtitel, side="top"), orientation="h", y=-0.14, thickness=10, len=0.8, nticks=5))
    spur = dict(x=[p[0] for p in g.pos], y=[p[1] for p in g.pos], mode="markers", marker=marker, text=texte, hovertemplate="%{text}<extra></extra>",
                showlegend=False)
    fig.add_trace(Streu(**spur, **KLICK_FREI))
    for plaetze, farbe in ((falsch, C.COLOR_FALSCH), (offen, C.COLOR_OFFEN)):
        plaetze = list(plaetze)
        if plaetze and g.n <= RINGE_BIS:           # auf großen Netzen würden Ringe die Farbe verdecken; dort zeigt die Ansicht „Klasse“ die Einteilung
            fig.add_trace(go.Scatter(x=[g.pos[i][0] for i in plaetze], y=[g.pos[i][1] for i in plaetze], mode="markers",
                                     marker=dict(size=groesse + 5, color="rgba(0,0,0,0)", symbol="circle-open", line=dict(width=2, color=farbe)),
                                     hoverinfo="skip", showlegend=False))
    if knotentext is not None:
        for i in range(g.n):
            fig.add_annotation(x=g.pos[i][0], y=g.pos[i][1], text=knotentext[i], showarrow=False, font=dict(size=12, color="#111111"),
                               bgcolor="rgba(255,255,255,0.85)", yshift=-26)
    if beschriftung is None:
        beschriftung = g.n <= 10
    if beschriftung:
        for i in range(g.n):
            fig.add_annotation(x=g.pos[i][0], y=g.pos[i][1], text=g.knoten[i], showarrow=False, font=dict(size=13, color="#111111"),
                               bgcolor="rgba(255,255,255,0.75)")
    marken = [(int(k), "A" if wert == 1 else "B") for k, wert in zip(etiketten, y)]
    for knoten, klasse in marken:
        farbe = C.COLOR_A if klasse == "A" else C.COLOR_B
        fig.add_trace(go.Scatter(x=[g.pos[knoten][0]], y=[g.pos[knoten][1]], mode="markers",
                                 marker=dict(size=groesse + 9, color="rgba(0,0,0,0)", line=dict(width=3.5, color=farbe)), hoverinfo="skip", showlegend=False))
    if len(marken) <= 2:
        for nummer, (knoten, klasse) in enumerate(marken):
            farbe = C.COLOR_A if klasse == "A" else C.COLOR_B
            fig.add_annotation(x=g.pos[knoten][0], y=g.pos[knoten][1], text=f"<b>{klasse}</b> · {int(grad[knoten])} Nachb.", showarrow=True, arrowhead=0,
                               ax=-30 if klasse == "A" else 30, ay=-34 if klasse == "A" else 34, font=dict(size=12, color="#ffffff"), bgcolor=farbe,
                               arrowcolor=farbe)
    _hallenrahmen(fig, g, halle)
    rand = 0.7 if g.n <= 10 else 1.6
    xs_alle, ys_alle = [p[0] for p in g.pos], [p[1] for p in g.pos]
    # zwei unsichtbare Eckpunkte erzwingen den Rand; gleicher Maßstab über scaleanchor nur mit automatischem Bereich
    fig.add_trace(go.Scatter(x=[min(xs_alle) - rand, max(xs_alle) + rand], y=[min(ys_alle) - rand, max(ys_alle) + rand], mode="markers",
                             marker=dict(size=1, opacity=0), hoverinfo="skip", showlegend=False))
    fig.update_xaxes(visible=False, fixedrange=True)
    fig.update_yaxes(visible=False, fixedrange=True, scaleanchor="x", scaleratio=1)
    fig.update_layout(height=hoehe, margin=dict(l=5, r=5, t=30, b=5), dragmode=False, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    return fig


def histogramm(werte, mittel: float, hoehe: int = 260, titel_x: str = "Wert f an den unbeschrifteten Plätzen", klassen: int = 50, beschriften: bool = True) -> go.Figure:
    """Histogramm von f über [0, 1] mit den beiden Schwellen als senkrechte Linien (Balken vorab gezählt, damit die Figur klein bleibt)."""
    anzahl, kanten = np.histogram(np.asarray(werte, dtype=float), bins=klassen, range=(0.0, 1.0))
    mitten = (kanten[:-1] + kanten[1:]) / 2
    fig = go.Figure(go.Bar(x=[round(float(m), 4) for m in mitten], y=[int(a) for a in anzahl], width=1.0 / klassen, marker_color="#8c8c8c",
                           hovertemplate="f um %{x:.2f}: %{y} Plätze<extra></extra>", showlegend=False))
    for wert, farbe, strich, text, versatz in ((0.5, C.COLOR_HALB, "dash", "½", 0), (mittel, C.COLOR_MITTEL, "solid", "Mittel", -18)):
        fig.add_shape(type="line", x0=wert, x1=wert, y0=0, y1=1, yref="paper", line=dict(color=farbe, width=2, dash=strich))
        if beschriften:
            fig.add_annotation(x=wert, y=1, yref="paper", yshift=12 + versatz, text=text, showarrow=False, font=dict(size=12, color=farbe),
                               bgcolor="rgba(255,255,255,0.85)")
    fig.update_xaxes(title_text=titel_x, range=[-0.01, 1.01])
    fig.update_yaxes(title_text="Plätze")
    fig.update_layout(height=hoehe, margin=dict(l=10, r=10, t=36, b=10), bargap=0, plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def verlauf_ausbreiten(verlauf, exakt, start: int, hoehe: int = 240) -> go.Figure:
    """Wert des Startplatzes beim Ausbreiten und Festhalten über die Runden, mit dem exakten Wert als Linie."""
    runden = list(range(len(verlauf)))
    fig = go.Figure(go.Scatter(x=runden, y=[round(float(v[start]), 6) for v in verlauf], mode="lines+markers", line=dict(color=C.COLOR_A, width=2),
                               name="nach r Runden", hovertemplate="Runde %{x}: %{y:.4f}<extra></extra>"))
    fig.add_shape(type="line", x0=0, x1=max(runden) or 1, y0=exakt, y1=exakt, line=dict(color=C.COLOR_MITTEL, width=2, dash="dash"))
    fig.add_annotation(x=max(runden) or 1, y=exakt, text="exakter Wert", showarrow=False, yshift=10, xanchor="right", font=dict(size=12, color=C.COLOR_MITTEL),
                       bgcolor="rgba(255,255,255,0.85)")
    fig.update_xaxes(title_text="Runden r")
    fig.update_yaxes(title_text=f"Wert von Platz {start}", range=[-0.03, 1.03])
    fig.update_layout(height=hoehe, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="rgba(0,0,0,0)", showlegend=False)
    return lock_axes(fig)
