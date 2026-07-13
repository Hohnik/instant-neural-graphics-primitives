Instant Neural Graphics Primitives

Intro:
1. ich möchte den monolithen sehen -> bilder vom monolith in der uni von ein paar stellen
2. daneben eine handgezeichnete skitze des monolithen mit den punkten von wo die fotos aufgenommen worden sind als rote punkte dargestellt (entwickelt sich immer weiter) das sind die punkte aus der wir die 3D welt sehen können
3. ich möchte den monolithen von anderen Seiten sehen -> ein paar bilder aus anderen blickwinkeln
4. ich möchte mich auch zwischen den bildern umsehen können -> viele bilder (ein video) die ein kreis um den monolithen ziehen
5. ich möchte ihn auch von weiter oben sehen können oder näher dran oder weiter weg
6. the solution is NeRF (Neural Radiance Fields) -> render a 3D scene with just a few photos of the scene
7. Oha die perfekte lösung für unser problem lass uns einfach mal das training starten! (trainingsfolie mit der verbleibenden Zeit in Tagen)
8. Ok aber wenn die Scene mal trainiert ist dann sollte es ja kein problem mehr sein mich in der umgebung zu bewegen oder? (wieder rendering/ladezeit pro bild in minuten)
9. Zeige plot mit Y-Achse=Qualität, X-Achse=Geschwindigkeit und zeichne NeRF bei hohe qualität aber langsame geschwindigkeit ein.

TASKS:
1. Gigapixle Image -> Nmax=1/2*image_width
2. Radiance Caching -> Nmax=2^19
3. SDF (Signed Distance Function) -> Nmax=2048*scene_size
4. NeRF (Neural Radiance Fields) -> Nmax=2048*scene_size


what is criticed on this paper?
    - why are the sizes chosen of the e.g. Layers in Fig. 10 -> not explained
how big are the models?


what is PSNR (Peak Signal to Noise Ratio) 38.59dB ? why is this used as a result/comparrison

explain what exactly the different appications are: Gigapixel, SDF, NeRC, NeRF

the models are only worth it if you use it extensively
-> query for every pixle on the screen as well as all overlapping pixles in the next frames comming

frame by frame comparison of scene NRC (Neural Radiance Caching) but saying what the benefit is after that

go through the whole workflow and show real input and output values 

their hardware is a RTX3090

what are colliding gradients exactly? real example?

explain the hash collisions in detail because i dont get it and i have read the paper

the features of the paper are not bijective with a regular grid of points: what does this mean?


| symbol | value | meaning |
|---|---|---|
| L | 16 | resolution levels |
| F | 2 | features per entry |
| T | 2¹⁹ = 524288 | hash table size |
| N_min | 16 | coarsest grid |
| N_max | varies | finest grid |
| b | ~1.38 | geometric growth factor |

## Intro - The Problem
...

## Neural Graphic Primitive's and Multiresolution Hash Encoding -> What is this?
Graphic Primitive -> Pixel (Picture-Element), Triangles, Voxels(Volume-Element / 3D Pixels): image https://artificialnature.net/gct633/img/GL_GeometricPrimitives.png remove text and V's 
Neural -> defined by a NeuralNetwork
Instant -> because its faster than before and in some cases even real time 


## Architecture
### During training

### During inference
1. Taskspecifics
(2. Encoding
3. Hashing
4. MLP > Density)
5. Encoding
Hashing
MLP > Color

## Algorithm
Imagine the Scene is overlaied with 16 different grids with sizes ranging from coarse 2x2 grids to fine 64.000x64.000 (dont know if this number is acurate yet!)
1. For each sample point (x,y[,z]) we do the following simultaniously for all grids/layers
    a) find the corners of the box that point (x,y) sits in for that grid level > 4 per layer for 2D, 8 per layer for 3D
    b) get a feature vector for each of those corners
        > In a perfect world we would have a massive table storing a unique vector for every corner in the universe
        > corners grow quadratic in 2D and cubic in 3D space
        > NOTE: Each layer has its own hash table with parameter count L * T * F (layers * hashtable size * feature vector size) mostly 16 * 2**19 * 2 = 16.777.216
        I) For each corner take the (x,y) coordinate of the corner and hash it with the hash function
            > h(x,y) = (x ⊕ y * π2)
            > h(x,y, z) = (x ⊕ y * π2 ⊕ z * π3)
            > π1 = 1; π2 = 2 654 435 761; π3 = 805 459 861
        II) Use the result to index into the hash table of size T = 2**19
        III) The hash table consists of 2-dimensional vectors (a description of that point)
    c) for each layer get the feature vectors and blend them via linear interpolation to get the midpoint of these corners. This gives us one 2D vector for each layer/grid
        > Linear Interpolation for 4 Corners: x = 1/4*x1 + 1/4*x2 + 1/4*x3 + 1/4*x4 and the same for y
    d) concatinate all 16 2-dimensional vectors and some auxiliary inputs 𝜉 ∈ R**𝐸 like view direction in 3D and texture in NeRC to get a 32+-dimensional vector
    e) use this vector as the input of a MLP with 2 hidden layers, each 64 neurons wide (32*64 + 64*64 + 64*3 = 6.336 parameter MLP) that predicts the color for most tasks


## SlideSection - Gigapixel Image

Slide x: What is "Gigapixel Image"
explaination that its a benchmark to go from 2D coordinate to 3D Color value and then the PSNR dB is evaluated

Slide x: Comparative Models
- ACORN

Slide x: Speed comparison
For comparison, on the Tokyo panorama from Figure 1, ACORN
achieves a PSNR of 38.59 dB after 36.9 h of training. With a similar
number of parameters (𝑇= 224), our method achieves the same
PSNR after 2.5 minutes of training, peaking at 41.9 dB after 4 min.
Figure 6 showcases the level of detail contained in our model for a
variety of hash table sizes 𝑇 on another image.
=> 2 bars with the equivalent amount colored of how long they took

Slide x: Were does this Speedup come from?
It is difficult to directly compare the performance of our encoding
to ACORN; a factor of∼10 stems from our use of fully fused CUDA
kernels, provided by the tiny-cuda-nn framework [Müller 2021].
The input encoding allows for the use of a much smaller MLP than
with ACORN, which accounts for much of the remaining 10×–100×
speedup. That said, we believe that the biggest value-add of the
multiresolution hash encoding is its simplicity. ACORN relies on an
adaptive subdivision of the scene as part of a learning curriculum,
none of which is necessary with our encoding.


## SlideSection - Signed Distance Functions

Slide x: What is a SDF?
explain
S igned : outside of the object is positive, inside is negative
D distance : output is the distance from an object ('s border)
F function : input x, y coordinate -> output value

Slide x: Examples of SDF's in 2D
https://iquilezles.org/articles/

Slide x: Examples of SDF's in 3D
https://iquilezles.org/articles/

Comparative Models
- NGLOD -> octree (show octree representation / easier quadtree -> is 2D instead of 3D => use NOC example that i already have coded for showcase OR just make a quick sketch (black lines handdrawn -> NOC) of how it would look like if you put some point after each other in the scene)
- Frequency


## SlideSection - NeRF (Neural Radiance Fields)

Explaination what is NeRF + Visualizations
What are other ones doing? what is the base Mildenhall paper doing?
Comparison of NeRF [Mildenhall et al. 2020], mip-NeRF [Barron et al. 2021a], and NSVF [Liu et al. 2020], which all require on the order of hours to train. In contrast, we list results of our method after training for 1 s to 5 min. Our PSNR is competitive with NeRF and NSVF after just 15 s of training, and competitive with mip-NeRF after 1 min to 5 min of training.
Next, we analyze the degree to which our speedup originates from our efficient implementation versus from our encoding. To this end, we additionally report PSNR for a nearly identical version of our implementation: we replace the hash encoding by the frequency encoding and enlarge the MLP to approximately match the architecture of Mildenhall et al. [2020] (“Ours: Frequency”); see Appendix D for details. This version of our algorithm approaches NeRF’s quality after training for just ∼ 5 min, yet is outperformed by our full method after training for a much shorter duration (5 s–15 s), amounting to a 20–60× improvement caused by the hash encoding and smaller MLP. For “Ours: Hash”
    -> True comparison 20-60 times improvement by hash encoding and smaller mlp

## NeRF

## Ray Marching
Flashlight analogy
Think of the camera as a bundle of millions of tiny flashlights all glued together at one single point, but each pointing at a slightly different angle.
(x,y,z,theta,phi) -> (x,y,z) ist die taschenlampe und (theta,phi) die richtungen von jedem lichtschein

Step 1: Feed $(x, y, z)$ into the first MLP. It tells you the density $\sigma$. This is the same for every ray hitting that point. -> thats the reason we hash it!!!

Summary for the whole image:
    Camera Origin: Fixed for all $2,000,000$ rays.
    Direction $(\theta, \phi)$: Unique for every pixel.
    Result: A different set of $(x, y, z)$ samples for every pixel, each leading to a unique color, which creates your final picture.

Multiray tracing for anti aliasing
    Instead of shooting one ray through the exact center of the pixel, they shoot two (or more) rays at tiny, slightly different offsets within the area of that one pixel.
    The $(x, y, z)$ coordinates they hit will be slightly different, and the $(\theta, \phi)$ will be slightly different. They then average the colors of those rays to get the final pixel color. This makes edges look smooth instead of "jaggy" (pixelated).
    => to add effects such as anti-aliasing, motion blur and depth of field by brute-force tracing of multiple rays per pixel, as shown in Figure 12.

## The Occupancy Grid



## SlideSection - Future work

- The hash function could be swaped for a "better" one to get a speed and quality improvement because of the reduction of hash colisions
    or  (1) developing a continuous formulation of indexing that is amenable to analytic differentiation or (2) applying an evolutionary optimization algorithm that can efficiently explore the discrete function space.
- Microstructure to to hash collisions










==========================================



Gute Wahl — schnelle Folienfolge hält die Spannung besser als Text-Wände. Hier der Plan auf ~50 Folien aufgebläht, hauptsächlich indem Builds zu Einzelfolien werden (1 Gedanke = 1 Folie). Mit ⏭ markiert: kann bei Zeitnot weg.

## I — Das Versprechen (6 Folien)

1. Titel (Paper, Autoren, NVIDIA, SIGGRAPH 2022)
2. NeRF-Flythrough-Video, ohne Kommentar laufen lassen
3. "3D aus normalen Fotos" — die Input-Fotos zur Szene
4. "Training 2020: ~1 Tag pro Szene"
5. Instant-NGP-Video: 5 Sekunden, eine GPU
6. Nur: "Die GPU wurde nicht 1000× schneller. Was ist passiert?"
7. Ablauf-Folie

## II — Das Problem (11 Folien)

8. "Was ist ein Neural Field?" — Diagramm Koordinate → MLP → Wert
9. Die vier Anwendungen als 4 Bilder (Gigapixel, SDF, NRC, NeRF)
10. NeRF-Prinzip: Strahl + Samples (ein Diagramm)
11. Volume Rendering: Samples → Pixel (Fortsetzung des Diagramms)
12. Naives MLP: verwaschenes Ergebnis vs. Original
13. "Warum?" — Spectral Bias in einem Satz ⏭
14. Frequency Encoding: sin/cos-Idee
15. Der Preis: 8×256-MLP, Millionen Auswertungen pro Bild
16. Dense Grid: schnell, aber O(n³) — Bild: Voxelwürfel, fast alles Luft
17. Sparse Grids/Octrees: brauchen Strukturupdates, szenenspezifisch ⏭
18. Trilemma-Dreieck: schnell / speichereffizient / allgemein — wähle zwei. "Sackgasse."

## III — Der Trick (13 Folien)

19. Leere Folie: "Der Trick" — kurze Pause, Neugier
20. Die Gitterpyramide: L Level, grob → fein (2D)
21. Build 1: Punkt x, Zellecken auf Level 1
22. Build 2: Feature-Lookup aus der Tabelle
23. Build 3: Interpolation
24. Build 4: alle Level konkateniert → tiny MLP
25. Die Zahlen: L=16, F=2, T=2¹⁹
26. Das Problem: feine Level haben mehr Zellen als Tabellenplätze
27. Hash-Funktion h(x) — viele Zellen, ein Slot
28. Nur die Frage: "Wie lösen sie die Kollisionen?" (raten lassen)
29. Ein Wort: "Gar nicht."
30. Warum es klappt #1: grobe Level kollisionsfrei → Geometrie verankert
31. Warum es klappt #2: Gradienten-Mittel — Oberfläche schlägt leere Luft (Visual: zwei kollidierende Punkte)
32. Warum es klappt #3: MLP disambiguiert über die anderen Level ⏭
33. Trilemma-Dreieck nochmal — drei Häkchen
34. Der Regler: T steuert Qualität ↔ Speicher stufenlos ⏭

## IV — Die Umsetzung (7 Folien)

35. "Reicht der Trick allein für 1000×?" — "Nein."
36. Scoreboard: 8×256 vs. 2×64; ~10k Netz-Parameter vs. Millionen im Encoding
37. "Das Netz ist nur noch ein Decoder."
38. Normal: ein Kernel pro Layer, Umweg über langsamen Speicher (Diagramm)
39. Fully-fused: ein Kernel, alles on-chip → ~10× ⏭ (oder mit 38 zusammen)
40. Occupancy Grid: Strahl überspringt leere Luft
41. Die Multiplikation: Encoding × Fused MLP × Sampling ≈ 1000×

## V — Das Ergebnis (7 Folien)

42. Live-Demo oder Demo-Video (größter Zeitblock, 2–3 min)
43. Tabelle: PSNR vs. Zeit gegen NeRF/mip-NeRF
44. Gigapixel: Stunden → Sekunden (Vorher/Nachher)
45. SDF-Ergebnis ⏭
46. Radiance Caching ⏭
47. Grenze #1: Hash-Grieseln (Zoom-Crop)
48. Grenze #2: mip-NeRF gewinnt bei langem Training ⏭

## VI — Die Zukunft (4 Folien)

49. Zeitstrahl: Best Paper → GitHub → Nerfstudio/Scanner-Apps → 3D Gaussian Splatting
50. "Hash Grids stecken heute in Robotik, SDFs, generativem 3D"
51. Video von Folie 2 nochmal — Loop geschlossen
52. Schwarz: "Nicht ein größeres Gehirn — ein besseres Gedächtnis." + Stunden → 5 s. Danke.

Skip-Strategie: Die ⏭-Folien liegen bewusst *nicht* im Kern (III bleibt fast komplett) — bei Zeitnot fliegen zuerst 45/46/48, dann 13/17/34. So bleibt der Spannungsbogen intakt, egal wie viel du kürzt.


