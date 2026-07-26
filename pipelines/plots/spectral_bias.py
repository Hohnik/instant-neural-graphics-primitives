"""Spectral Bias, echt trainiert: 1D-MLP ohne Encoding auf eine Summe aus drei Sinus.
Zielfunktion: sin(2pi x) + 0.45 sin(8pi x) + 0.25 sin(40pi x)   -> Perioden 1, 4, 20
Ergebnis: die Grundschwingung sitzt nach 100 Schritten, die hoechste Frequenz nie.

pip install numpy pandas altair vl-convert-python
"""

import numpy as np, pandas as pd, altair as alt

SNAPS = [100, 8000]

x = np.linspace(0, 1, 900, dtype=np.float32)[:, None]
y = np.sin(2 * np.pi * x) + 0.45 * np.sin(8 * np.pi * x) + 0.25 * np.sin(40 * np.pi * x)

r = np.random.default_rng(0)
D = [1, 64, 64, 1]
P = [
    r.normal(0, np.sqrt(2 / D[i]), (D[i], D[i + 1])).astype(np.float32)
    for i in range(3)
] + [np.zeros(D[i + 1], np.float32) for i in range(3)]
P[3] = (-P[0][0] * r.uniform(0, 1, D[1])).astype(
    np.float32
)  # ReLU-Knicke ueber [0,1] streuen
M = [np.zeros_like(p) for p in P]
V = [np.zeros_like(p) for p in P]

rows = [{"x": a, "y": b, "Kurve": "Zielfunktion"} for a, b in zip(x.ravel(), y.ravel())]
for t in range(1, max(SNAPS) + 1):
    h0 = np.maximum(0, x @ P[0] + P[3])
    h1 = np.maximum(0, h0 @ P[1] + P[4])
    out = h1 @ P[2] + P[5]
    d2 = (2 / len(x)) * (out - y)
    d1 = (d2 @ P[2].T) * (h1 > 0)
    d0 = (d1 @ P[1].T) * (h0 > 0)
    for i, g in enumerate(
        [x.T @ d0, h0.T @ d1, h1.T @ d2, d0.sum(0), d1.sum(0), d2.sum(0)]
    ):
        M[i] = 0.9 * M[i] + 0.1 * g
        V[i] = 0.999 * V[i] + 0.001 * g**2
        P[i] -= 1e-3 * (M[i] / (1 - 0.9**t)) / (np.sqrt(V[i] / (1 - 0.999**t)) + 1e-8)
    if t in SNAPS:
        rows += [
            {"x": a, "y": b, "Kurve": f"MLP nach {t} Schritten"}
            for a, b in zip(x.ravel(), out.ravel())
        ]

df = pd.DataFrame(rows)
order = ["Zielfunktion"] + [f"MLP nach {t} Schritten" for t in SNAPS]

alt.Chart(df).mark_line().encode(
    x=alt.X("x:Q", axis=None),
    y=alt.Y("y:Q", axis=None),
    color=alt.Color(
        "Kurve:N",
        sort=order,
        title=None,
        scale=alt.Scale(domain=order, range=["#CFCFCF", "#E69F00", "#0072B2"]),
        legend=alt.Legend(
            orient="top-right", labelFontSize=15, symbolStrokeWidth=4, labelLimit=300
        ),
    ),
    strokeWidth=alt.condition(
        alt.datum.Kurve == "Zielfunktion", alt.value(2.5), alt.value(3)
    ),
).properties(width=760, height=330).configure_view(stroke=None).configure(
    background="white"
).save("spectral_bias.png", scale_factor=3)
print("spectral_bias.png")
