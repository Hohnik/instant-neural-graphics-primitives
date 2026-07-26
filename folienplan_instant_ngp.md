# Folienplan — Instant NGP (Müller et al., 2022)
**Niklas Hohn · ~50 min Vortrag + Q&A · 55 Folien**

Roter Faden: *"Nicht ein größeres Gehirn — ein besseres Gedächtnis."*
Zwei verschachtelte Spannungsbögen: die **Abstimmung** (Folie 6 → aufgelöst Folie 37) und die **Kollisionsfrage** (Folie 30 → 31).

---

## Globale Design-Regeln

| Regel | Wert |
|---|---|
| Wörter pro Folie | Statement-Folien: 1–8 · normale Folien: max. 15–20 · nie Fließtext außer Zitaten |
| Wörter pro Zeile (horizontal) | max. 5–6, Zeilenumbruch an Sinneinheiten |
| Schriftgröße | Titel 60–80 pt · Kernaussagen 40–60 pt · Labels/Achsen min. 24 pt · **nichts unter 20 pt** |
| Kontrast | min. 4.5:1. Auf deinem Creme-Hintergrund: fast-schwarz (#1A1A1A). **Achtung:** das Grau deiner Formeln auf der DeepSDF-Folie ist zu schwach — dunkler machen, nur die Ergebnisse fett schwarz |
| Farbenblindheit | Okabe-Ito-Palette: Blau #0072B2, Orange #E69F00, Grün #009E73, Vermillion #D55E00. **Nie Rot-vs-Grün als einzige Unterscheidung** — immer zusätzlich Form/Label (✓/✗, gestrichelt/durchgezogen) |
| Leerraum | min. 30 % der Folie leer. Eine Idee pro Folie — lieber eine Folie mehr als ein Element mehr |
| Konsistenz | Farben fest vergeben: Encoding/Tabelle = Blau, MLP = Orange, Ground Truth/Vergleichsmethoden = Grau. Zieht sich durch alle Diagramme |

---

## I — Das Versprechen (7 Folien, ~6 min)

**Folie 1 — Titel** *(existiert)*
- Text: Papertitel · Autoren (Thomas Müller, Alex Evans, Christoph Schied, Alexander Keller) · Nvidia, Mai 2022 · Niklas Hohn, 27.07.26
- Ergänzen: „SIGGRAPH 2022 Best Paper" als kleine Zeile — begründet sofort, warum sich 50 min lohnen.
- Design: Render als Hintergrund nur, wenn Text davor 4.5:1 Kontrast behält (ggf. dunkles Overlay).

**Folie 2 — Der Traum**
- Text: keiner. Nur NeRF-Flythrough-Video (Original-NeRF 2020), kommentarlos starten.
- Speaker: „Das ist keine 3D-Software. Das sind Fotos."

**Folie 3 — Der Input**
- Text: „3D aus normalen Fotos" (4 Wörter, 48 pt)
- Visual: Raster der Input-Fotos → Pfeil → Szene.

**Folie 4 — Der Haken** *(dein „Rückblick vor 2022")*
- Text: NeRF (2020) = 1–2 Tage · Mip-NeRF (2021) = ~3 h · NSVF (2021) = 3+ h
- **INGP-Zeile hier noch NICHT zeigen** — die kommt auf Folie 5 als Payoff.
- Design: Tabelle max. 3 Zeilen, Zeiten groß (60 pt), Methodennamen klein.

**Folie 5 — Das Versprechen** *(dein „All at Once"-Video)*
- Text: „1 GPU (RTX 3090) · ~1 Minute · State-of-the-Art-Qualität"
- Visual: Instant-NGP-Video. Die INGP-Zeile aus Folie 4 fährt ein: **1–5 Minuten statt Tagen**.
- Max. 10 Wörter auf der Folie, Rest sagst du.

**Folie 6 — Die Abstimmung (Misconception)**
- Text: „Was hat sich geändert?"
  A) Bessere GPU-Hardware
  B) Kleineres Netz, weniger Parameter
  C) Schlechtere Qualität, dafür schnell
  D) 9× MEHR Parameter
- Handzeichen, committen lassen. **Nicht auflösen** — „Merkt euch eure Antwort."
- Design: 4 Optionen je eine Zeile, max. 5 Wörter, 36 pt. Sonst nichts auf der Folie.

**Folie 7 — Ablauf** *(existiert)*
- Text: I Das Versprechen · II Das Problem — Neural Fields · III Der Trick — Multiresolution Hash Encoding · IV Die Umsetzung · V Das Ergebnis · VI Die Zukunft
- Speaker Notes wie gehabt; für III: „Die eine Idee, die eigentlich nicht funktionieren dürfte."
- Als „Wo sind wir?"-Marker zwischen den Teilen wiederverwenden (aktuelles Kapitel hervorgehoben — per Fettung UND Farbe, nicht Farbe allein).

---

## II — Das Problem: Neural Fields (12 Folien, ~11 min)

**Folie 8 — Was ist ein Neural Field?**
- Text: „f(x, y, z, θ, φ) → (Dichte, Farbe)" + dein Satz gekürzt: „Für jeden Punkt: eine Dichte, eine Farbe."
- Visual: Koordinate → MLP-Box (Orange) → Wert. Ein Diagramm, keine Sätze.

**Folie 9 — Vier Anwendungen**
- Text: nur 4 Labels: Gigapixel-Bild · SDF · Radiance Caching · NeRF
- Visual: 4 Bilder im Quadrat. Botschaft: eine Idee, viele Aufgaben.

**Folie 9b — Memorieren, nicht generalisieren (NEU — Kernerkenntnis)**
- Text: „Ein Netz = EINE Szene." (Statement, 60 pt) · darunter klein: „fitten → dicht abfragen"
- Visual: Mini-Tabelle „Woher kommt die Wahrheit?": NeRF ← Fotos · SDF ← Mesh · NRC ← Pathtracer · Gigapixel ← Pixel
- Speaker: Das Netz generalisiert nicht — es memoriert eine Funktion. Pro Szene wird von Null trainiert. **Deshalb ist Trainingszeit der Preis pro Szene** — und 1 Tag → Sekunden der Unterschied zwischen Offline-Tool und interaktivem Werkzeug.
- Diese Folie gibt Folie 4 rückwirkend ihr Gewicht.

**Folie 10 — NeRF-Prinzip I**
- Visual: Kamerastrahl durch Szene, Samplepunkte. Text: nur Labels (Strahl, Samples).

**Folie 11 — NeRF-Prinzip II**
- Visual: Samples → Volume Rendering → ein Pixel. Fortsetzung desselben Diagramms.
- Speaker: „Millionen Punkte pro Bild — merkt euch: jeder Punkt = eine Netzauswertung."

**Folie 12 — Naives MLP scheitert**
- Visual: Bildregression: Original vs. Matsch, nebeneinander. Text: „MLP direkt auf (x,y)? →" (Rest zeigt das Bild)

**Folie 13 ⏭ — Warum?**
- Text: „MLPs lernen niedrige Frequenzen zuerst." (Spectral Bias, 1 Satz)

**Folie 14 — Frequency Encoding**
- Visual: sin/cos-Wellen verschiedener Frequenzen vor dem MLP. Text: „Encoding: Koordinaten → Frequenzen"
- Gleiche Bildregression jetzt scharf.

**Folie 15 — Der Preis**
- Text: „8 Schichten × 256 Neuronen · Millionen Auswertungen pro Bild"
- Speaker: darum Tage. Qualität ✓, Geschwindigkeit ✗.

**Folie 16 — Dense Grid**
- Visual: Voxelwürfel mit Feature-Vektoren (Blau), das MLP schrumpft (Orange kleiner).
- Text: „Nachschlagen statt Rechnen — aber O(n³)"
- Visual-Detail: Würfel fast komplett leer/durchsichtig — „das meiste ist Luft".

**Folie 17 ⏭ — Sparse Grids / Octrees**
- Text: „Speicher nur an der Oberfläche — aber: Woher weiß man, wo die ist?"
- Speaker: Strukturupdates während des Trainings, szenenspezifisch, kompliziert.

**Folie 18 — Das Trilemma**
- Visual: Dreieck: schnell / speichereffizient / allgemein. Jede bisherige Methode an einer Kante (nur 2 von 3).
- Text: „Wähle zwei." · unten: „Sackgasse?"
- Design: Dreieck-Ecken mit Symbolen + Wörtern, nicht nur Farbe.

---

## III — Der Trick: Multiresolution Hash Encoding (16 Folien, ~15 min)

**Folie 19 — Zwischenfolie**
- Text: „III — Der Trick" (sonst nichts). Kurze Pause, Blickkontakt.

**Folie 20 — Die Gitterpyramide**
- Visual: L Gitter von grob nach fein übereinander (2D-Darstellung). Text: „16 Auflösungen, ein Punkt"

**Folie 21 — Build 1: Zellecken**
- Visual: Punkt x auf einem groben Gitter, 4 Ecken markiert.

**Folie 22 — Build 2: Lookup**
- Visual: Ecken → Pfeile in die Level-Tabelle (Blau) → Feature-Vektoren.

**Folie 23 — Build 3: Interpolation**
- Visual: gewichtete Mischung der 4 Ecken-Features zum Punkt-Feature.
- Speaker: dadurch glatt + differenzierbar.

**Folie 24 — Build 4: Alle Level → tiny MLP**
- Visual: Features aller Level konkateniert → kleines oranges MLP → Ausgabe.
- Folien 21–24: identisches Layout, nur Elemente kommen dazu (Build-Animation über Folien).

**Folie 25 — Die Zahlen**
- Text: „L = 16 Level · F = 2 Features · T = 2¹⁹ Einträge pro Level"
- **Nicht ausmultiplizieren** — sonst leakt Antwort D der Abstimmung.

**Folie 26 — Das Problem**
- Visual: feines Gitter mit sehr vielen Zellen vs. Tabelle mit T Plätzen daneben.
- Text: „Feine Level: mehr Zellen als Plätze."

**Folie 27 — Die Hash-Funktion**
- Text: „h(x) = (x₁ · π₁ ⊕ x₂ · π₂ ⊕ x₃ · π₃) mod T"
- Visual: mehrere Zellen → Pfeile auf denselben Slot. Text: „Kollisionen. Unvermeidbar."

**Folie 28 — Die Frage**
- Text: nur „Wie lösen sie die Kollisionen?" (60 pt, zentriert)
- Publikum raten lassen. 20–30 Sekunden aushalten.

**Folie 29 — Die Auflösung**
- Text: **„Gar nicht."** (80 pt, sonst leere Folie)

**Folie 30 — Warum es klappt #1**
- Text: „Grobe Level: kollisionsfrei." · Visual: Pyramide, untere Level grün abgehakt (✓-Symbol, nicht nur Farbe).
- Speaker: Grobgeometrie ist immer verankert.

**Folie 31 — Warum es klappt #2**
- Visual: zwei Punkte kollidieren im selben Slot — einer auf Oberfläche (dicker Gradientenpfeil), einer in Luft (dünner Pfeil).
- Text: „Der Gradienten-Kampf: Oberfläche schlägt Luft."

**Folie 32 ⏭ — Warum es klappt #3**
- Text: „Das MLP kennt die anderen Level — und entwirrt den Rest."

**Folie 33 — Adaptivität gratis (geschärft)**
- Visual: Trilemma-Dreieck von Folie 18, jetzt drei ✓.
- Text: „Das Grid muss die Szene nie kennen — das Training verteilt den Speicher selbst."
- Speaker: Oberflächen gewinnen die Slots, Luft verliert. Keine Datenstruktur-Logik, kein Strukturupdate, voll differenzierbar, szenenunabhängig. Das ist die eigentliche Eleganz — nicht „guter Kompromiss", sondern emergente Adaptivität.

**Folie 34 ⏭ — Der Regler**
- Visual: Paper-Kurve: Tabellengröße T ↔ Qualität/Speicher.
- Text: „Ein Hyperparameter statt Architektursuche."

---

## IV — Die Umsetzung (8 Folien, ~9 min)

**Folie 35 — Der Parameter-Schock** *(deine DeepSDF-Folie)*
- Inhalt wie gehabt: Zitat + Rechnung 1 837 568 vs. 16 781 632.
- Titel ändern in „IV Die Umsetzung — Moment mal…"
- Ergänzen unten: „9× mehr Parameter — wieso ist das schneller?!"
- **Callback zur Abstimmung:** „Wer B gesagt hat: D war richtig." (B ✗)
- Design-Fix: graue Formelteile dunkler (Kontrast!), nur Endzahlen fett schwarz; Zitat kürzen oder auf 2 Zeilen à max. 12 Wörter.

**Folie 36 — Pro Abfrage**
- Text: „DeepSDF: berührt ALLE 1 837 568 → ~3,7 M FLOPs · INGP: 4 416 + 256 Einträge → ~10 k FLOPs"
- Visual: beide Parameterbestände als Flächen; DeepSDF komplett eingefärbt, INGP-Tabelle fast leer mit winzigen markierten Pixeln.
- Punchline unten: „~400× weniger Rechnung — pro Abfrage."

**Folie 37 — Punchline**
- Text: **„Parameter sind billig — solange man sie nicht anfasst."** (Statement-Folie, 54 pt)
- Speaker: Tabelle = Speicher, MLP = Rechnung. Gradient updated auch nur 256 Einträge — sparse forward, sparse backward.

**Folie 38 — Weniger Schritte (NEU)**
- Text: „Nicht nur billiger pro Schritt — auch weniger Schritte."
- Visual: links MLP als voll vernetzter Graph („ein Update zieht an allem"), rechts Tabelle mit 256 markierten Zellen („ein Update schreibt lokal").
- Speaker: Gradienten-Interferenz vs. fast unabhängige lokale Probleme. *Schreiben ins Gedächtnis statt Umverdrahten des Gehirns.*

**Folie 39 — Das Framework-Problem**
- Visual: Speicherhierarchie: pro Layer ein Kernel, Zwischenergebnisse → langsamer globaler Speicher (lange Pfeile).
- Text: „Ein Kernel pro Layer = ständig zur Speisekammer laufen."

**Folie 40 — Fully-Fused**
- Visual: gleiches Diagramm, ein Kernel, alles bleibt on-chip (kurze Pfeile).
- Text: „4 416 Parameter passen on-chip → ein Kernel → ~10×" · klein: tiny-cuda-nn

**Folie 41 — Occupancy Grid**
- Visual: Strahl durch Szene, leere Bereiche übersprungen (gestrichelt).
- Text: „Nicht rechnen, was man nicht sieht."

**Folie 42 — Die Multiplikation**
- Text: „billiger pro Query × weniger Schritte × Hardware ausgereizt × Sampling ≈ 1000×"
- **Callback:** „Gleiche GPU." (A ✗)
- Design: eine Zeile, groß, Faktoren einzeln einfliegen lassen.

---

## V — Das Ergebnis (7 Folien, ~8 min)

**Folie 43 — Demo**
- Live-Training von 0 auf fertig (oder offizielles Video). Kein Text. Größter Zeitblock (2–3 min).
- Backup-Video bereithalten, falls Live-Demo zickt.

**Folie 44 — Die Zahlen**
- Visual: PSNR-vs.-Zeit gegen NeRF/mip-NeRF (Spalten: 5 s / 1 min / 5 min).
- **Callback:** „Gleiche Qualität." (C ✗ — alle drei Hypothesen gefallen.)
- Design: Achsenbeschriftung min. 24 pt, Linien unterscheidbar per Farbe UND Strichmuster.

**Folie 45 — Gigapixel**
- Visual: Vorher/Nachher, Zoom auf Detail. Text: „Stunden → Sekunden"
- **Ehrlicher Untertitel (NEU):** „Kein Kompressionsverfahren — ein Stresstest für Hochfrequenz-Detail."

**Folie 46 ⏭ — SDF**
- Ergebnisbild. Speaker Note (NEU): praktischer Wert = schnelle Abfragen gegen bekannte Meshes (Games/Sim); Ground Truth via BVH/OptiX ist selbst teuer.

**Folie 47 ⏭ — Radiance Caching**
- Ergebnisbild. Speaker Note (NEU): spezialisiert — Echtzeit-Caching teurer Beleuchtung; wird pro Frame weitertrainiert.

**Folie 48 — Grenze #1**
- Visual: Zoom-Crop mit Hash-Grieseln. Text: „Kollisionen hinterlassen Spuren."

**Folie 49 ⏭ — Grenze #2**
- Text: „Bei langem Training gewinnt mip-NeRF (manchmal)."
- Ehrlichkeit vor dem Finale = Glaubwürdigkeit.

---

## VI — Die Zukunft (4 Folien, ~5 min)

**Folie 50 — Das Erbe**
- Visual: Zeitstrahl: Best Paper SIGGRAPH 2022 → instant-ngp / tiny-cuda-nn (GitHub) → Nerfstudio, Handy-3D-Scanner → 3D Gaussian Splatting (2023)
- Dein Punkt einbauen: **Unreal Engine 5: Neural Radiance Caching als Experimental Feature.**

**Folie 51 — Heute**
- Text: „Hash Grids heute: Robotik · SDF-Pipelines · generatives 3D"

**Folie 52 — Loop schließen**
- Video von Folie 2/5 noch einmal, kommentarlos.

**Folie 53 — Das Ende**
- Schwarzer Hintergrund, weißer Text (max. Kontrast), nacheinander:
  1. „‚Schneller = kleiner' war falsch."
  2. „Mehr Parameter — die man fast nie anfasst."
  3. **„Nicht ein größeres Gehirn. Ein besseres Gedächtnis."**
  4. Counter: „1–2 Tage → Sekunden" · Danke.
- Speaker: optionale letzte Drehung: „Ein besseres Gedächtnis" beschreibt das ganze System — eine Maschine, die eine Szene auswendig lernt (Bogen zu Folie 9b).

---

## Anhang: Q&A-Munition (keine Folien)

- **„Woher kommen die Ideen?"** — tiny fused MLPs: Müllers Radiance-Caching-Paper (2021) · parametrische Grids: NSVF, lokale SDF-Grids · Hash-Funktion: Spatial Hashing (Teschner et al.). Beitrag = Kombination + der Mut, Kollisionen zu ignorieren.
- **„Ist das nicht nur Memorisierung?"** — Ja, genau — und das ist der Punkt (Folie 9b). Schneller Funktions-Memorierer für beobachtbare räumliche Felder. Für Klassifikation/Generierung/Zeitreihen das falsche Werkzeug.
- **„Warum kein JPEG fürs Gigapixel-Bild?"** — JPEG/AVIF schlagen es in allem — es ist ein Benchmark, kein Produkt (Folie 45).
- **„Ablation?"** (steht in deinen Notizen) — Paper Fig. 10/Tab: T-Sweep zeigt Qualität↔Speicher; ohne Multiresolution bricht es ein → beide Zutaten nötig.
- **„Und heute?"** — 3DGS hat NeRF-Rendering überholt, aber Hash Grids leben in SDF-/Robotik-/Diffusion-3D-Pipelines weiter; UE5 nutzt NRC.

## Skip-Reihenfolge bei Zeitnot
46 / 47 / 49 zuerst, dann 13 / 17 / 34 / 32. Teil III bleibt unangetastet.
