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
how big are the models?

what is PSNR 38.59dB ? why is this used as a result/comparrisson

explain what exactly the different appications are: Gigapixel, SDF, NeRC, NeRF

the models are only worth it if you use it extensively
-> query for every pixle on the screen as well as all overlapping pixles in the next frames comming

frame by frame comparisson of scene NRC (Neural Radiance Caching) but saying what the benefit is after that

go through the whole workflow and show real input and output values 

their hardware is a RTX3090

what are coliding gradients exactly? real example?


| symbol | value | meaning |
|---|---|---|
| L | 16 | resolution levels |
| F | 2 | features per entry |
| T | 2¹⁹ = 524288 | hash table size |
| N_min | 16 | coarsest grid |
| N_max | varies | finest grid |
| b | ~1.38 | geometric growth factor |


SlideSection - Gigapixel Image
Slide x: Comparative Models
- ACORN

Slide x: Speed comparisson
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


