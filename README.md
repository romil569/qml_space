# QML Space

Can a quantum machine learning model help spot satellite collisions? This project tests that on real close-approach
warnings from the European Space Agency, and lets you explore the answer inside a 3D solar system you can fly through.

**The honest answer: not yet.** A one-line rule is the main alert. The quantum model is experimental and does not beat it.
The best model overall is XGBoost, which is classical.

![The shuttle above Earth](docs/screenshots/earth_and_shuttle.jpg)

| | |
| --- | --- |
| ![Conjunction Control](docs/screenshots/conjunction_control.jpg) **Conjunction Control:** real ESA events and what each method said | ![Saturn](docs/screenshots/saturn.jpg) **Saturn** and its rings |
| ![Cosmic Cliffs](docs/screenshots/cosmic_cliffs.jpg) **Cosmic Cliffs:** a Webb photo turned into a 3D scene | ![Space Gallery](docs/screenshots/space_gallery.jpg) **Space Gallery:** the original photos |

[Demo video (89 seconds, 34 MB)](docs/qml_space_demo.mp4). [The app next to real photos](docs/comparisons).

## Run it on Windows

1. Install [Python 3.13](https://www.python.org/downloads/) and [Node.js 22 or later](https://nodejs.org/).
2. On the GitHub page, choose **Code**, then **Download ZIP**, and unzip it. Or run `git clone https://github.com/romil569/qml_space.git`.
3. Double-click `start-windows.bat`. The first start needs internet and takes a few minutes, because it builds the 3D front end.
4. Your browser opens at http://127.0.0.1:8000. Close the black window to stop.

If the 3D view is slow, choose **Low** under **Display**, or open http://127.0.0.1:8000/?mode=2d for the 2D version.

<details>
<summary>Mac, Linux, or doing it by hand</summary>

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-app.txt
cd web && npm ci && npm run build && cd ..
python -m api
```

</details>

## What is real in the app

- **Real:** the ESA warnings and every model score, planet and main moon positions and rotation, star positions, lunar relief.
- **Compressed:** the default cinematic scale shrinks sizes and distances so everything is visible. True scale does not.
- **Illustrative:** close-approach orbits (ESA removed the satellite names and positions), warp, engine flames, and the depth,
  size and distance of nebulae and galaxies.

All results come from recorded model runs, served by the FastAPI backend. Circuits are simulated exactly, not run on quantum hardware.

## Results

The task: two days before the closest approach, decide if an event will end up high risk. Only 66 of the 8,293 training
events do, so a model that always says "safe" is 99.2% accurate and useless. We use F2, which rewards catching risky
events more than avoiding false alarms.

**Cross-validation, 10 seeds, 8,293 events**

| Model | F2 (95% interval) | Caught of 66 | False alarms | Accuracy |
| --- | --- | --- | --- | --- |
| Always "safe" | 0 | 0 | 0 | 99.2% |
| XGBoost, all features | **0.466** (0.380 to 0.541) | 44.9 | 173 | 97.7% |
| **Latest-risk rule (main alert)** | 0.411 (0.328 to 0.486) | **47.0** | 261 | 96.6% |
| Quantum model in the app (experimental) | 0.409 (0.331 to 0.478) | 43.7 | 226 | 97.0% |
| Its classical twin, no circuit | 0.401 (0.324 to 0.470) | 43.2 | 231 | 96.9% |

The rule says "the latest risk stays the same". The quantum model ties the rule and its twin, and scores below XGBoost.

**ESA's own test set** (lower challenge score is better). We had already opened this set, so these are not clean numbers.

| Model | Challenge score | F2 |
| --- | --- | --- |
| Challenge winner (sesc) | 0.556 | 0.733 |
| Latest-risk rule | 0.694 | 0.739 |
| Quantum model in the app | 0.768 | 0.698 |
| XGBoost, all features | 1.162 | 0.643 |

**Newer quantum designs.** We then tried four new circuit modules and a last round of 28 variants, 11 of them new quantum
designs, with success rules fixed in advance. None beat its classical twin or XGBoost beyond noise. The final
verdict is RED and the study is frozen.

| Read more | |
| --- | --- |
| [results/RESULTS.md](results/RESULTS.md) | First fair comparison, before and after, one test-set opening |
| [results/ROUND2.md](results/ROUND2.md), [LOOP.md](results/LOOP.md) | Why alerts missed events, and the improvement rounds |
| [research/README.md](research/README.md), [final table](research/results/final_table.md) | The quantum architecture study |
| [research/weights/README.md](research/weights/README.md) | Trained weights of 52 research designs |
| [research/last_round/results/RESULTS.md](research/last_round/results/RESULTS.md) | The last round |
| [docs/reports/phase1_baseline_report.md](docs/reports/phase1_baseline_report.md), [raw output](results/phase1) | What was wrong with the original demo |
| [docs/reports/phase2_before_and_after.md](docs/reports/phase2_before_and_after.md) | The first new quantum model, before and after |
| [docs/reports/final_results_hinglish.md](docs/reports/final_results_hinglish.md) | Final summary in Hinglish, with 10 examiner questions |

![F2 score of every model](research/results/chart1_f2.png)

## Rerun the experiments

The app does not need this. The raw ESA data is not in the repository because of its size (a 221 MB download).

1. Install the full requirements: `pip install -r requirements.txt` (Python 3.13).
2. Download `Collision Avoidance Challenge - Dataset.zip` from [Zenodo record 4463683](https://zenodo.org/records/4463683).
3. Put these three CSV files directly in `data/esa/`. They are inside the zip's `kelvins_competition_data` folder:
   - `test_data.csv` and `test_data_private.csv`
   - `train_data.csv`, which is packed in a second zip, `train_data.zip`. Unzip that one too.

```bash
python -m esa.sweep_quantum               # quantum variants, one change at a time
python -m esa.sweep_classical 36 8 auc    # same tuning budget for SVM, XGBoost and MLP
python -m esa.round2                      # the improvement round
python -m esa.confirm                     # final recipes on ten new seeds
python -m research.study                  # the architecture study
```

Finished runs are logged in `results/` and reused. Scripts that open a test set refuse to run twice.

`main.py` is the original demo. Its synthetic and sample data contain no real close approaches, so it stops with an
explanation. `--legacy-noise-labels` brings back the old random labels. Scores on them say nothing about collisions.

## Tests

```bash
pip install -r requirements.txt
python -m pytest tests
```

The tests do not need the ESA data.

## Project structure

| Folder | What it holds |
| --- | --- |
| `api/` | FastAPI backend and the recorded results it serves |
| `web/` | 3D front end: React, Three.js, TypeScript |
| `esa/` | Data preparation, quantum and classical models, training and evaluation |
| `research/` | The frozen quantum architecture study. The app does not use it |
| `results/` | Reports and raw logs of every run |
| `tests/` | Backend, circuit, model and pipeline tests |
| `docs/` | Reports, screenshots, comparisons, the demo video, [early screenshots](docs/early_screenshots) and the [photo reference board](docs/reference_board) |
| `main.py` and the other files at the top, `outputs/` | The original demo and its plots |

## Credits

**NASA, ESA and the photographers did not make, review or endorse this project.** The app has the same list under **Credits**.

**Data.** [ESA Collision Avoidance Challenge dataset](https://zenodo.org/records/4463683), European Space Agency,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We grouped the warnings by event and prepared them for the models.

**Planets and Saturn's rings.** Maps by [Solar System Scope](https://www.solarsystemscope.com/textures/),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Resized and converted. We changed the colours of Mars, Jupiter and Saturn to match NASA photos.

**Moon.** Colour and height maps from the [CGI Moon Kit](https://svs.gsfc.nasa.gov/4720): NASA's Scientific Visualization Studio.

**Stars and Milky Way.** [Deep Star Maps 2020](https://svs.gsfc.nasa.gov/4851): NASA/Goddard Space Flight Center Scientific Visualization Studio.

**Shuttle and other moons.** [NASA 3D Resources](https://github.com/nasa/NASA-3D-Resources). Converted, with two swapped side
textures corrected and the NASA logo removed.

**Nebulae, galaxies and deep fields.** The gallery shows each photo resized only. For the 3D scenes we changed all of them:
resized, faded the edges, darkened the background, moved many stars into separate layers and added estimated depth and extra haze.

| Photo | Telescope | Credit | Terms | We also |
| --- | --- | --- | --- | --- |
| [Cosmic Cliffs](https://science.nasa.gov/asset/webb/cosmic-cliffs-in-the-carina-nebula-nircam-image/) | Webb | NASA, ESA, CSA, STScI | NASA media guidelines, STScI policy |  |
| [Pillars of Creation](https://science.nasa.gov/asset/webb/pillars-of-creation-nircam-image/) | Webb | NASA, ESA, CSA, STScI; Image Processing: Joseph DePasquale (STScI), Anton Koekemoer (STScI), Alyssa Pagan (STScI) | NASA media guidelines, STScI policy | cropped at the top and bottom |
| [Southern Ring Nebula](https://science.nasa.gov/asset/webb/southern-ring-nebula-nircam-image/) | Webb | NASA, ESA, CSA, STScI | NASA media guidelines, STScI policy |  |
| [Tarantula Nebula](https://science.nasa.gov/asset/webb/tarantula-nebula-nircam-image/) | Webb | NASA, ESA, CSA, STScI, Webb ERO Production Team | NASA media guidelines, STScI policy |  |
| [Orion Nebula](https://esahubble.org/images/heic0601a/) | Hubble | NASA, ESA, M. Robberto (Space Telescope Science Institute/ESA) and the Hubble Space Telescope Orion Treasury Project Team | CC BY 4.0 |  |
| [Helix Nebula](https://esahubble.org/images/heic0307a/) | Hubble and Kitt Peak | NASA, NOAO, ESA, the Hubble Helix Nebula Team, M. Meixner (STScI), and T.A. Rector (NRAO). | CC BY 4.0 |  |
| [Centre of the Milky Way](https://science.nasa.gov/image-detail/hubble-spitzer-chandra-milkywaycenter-stsci-01evt5dw8r3b3vzyxy425t78dp/) | Chandra, Hubble and Spitzer | NASA, ESA, SSC, CXC, and STScI | NASA media guidelines, STScI policy |  |
| [Andromeda Galaxy](https://esahubble.org/images/heic2501a/) | Hubble | NASA, ESA, B. Williams (University of Washington) | CC BY 4.0 | filled the blank rim of the mosaic with a soft glow |
| [Sombrero Galaxy](https://esahubble.org/images/opo0328a/) | Hubble | NASA/ESA and The Hubble Heritage Team (STScI/AURA) | CC BY 4.0 |  |
| [Whirlpool Galaxy](https://esahubble.org/images/heic0506a/) | Hubble | NASA, ESA, S. Beckwith (STScI), and The Hubble Heritage Team (STScI/AURA) | CC BY 4.0 |  |
| [Stephan's Quintet](https://science.nasa.gov/asset/webb/stephans-quintet-nircam-and-miri-composite-image/) | Webb | NASA, ESA, CSA, STScI | NASA media guidelines, STScI policy |  |
| [Webb's First Deep Field](https://science.nasa.gov/asset/webb/webbs-first-deep-field-nircam-image/) | Webb | NASA, ESA, CSA, STScI | NASA media guidelines, STScI policy |  |
| [Hubble eXtreme Deep Field](https://esahubble.org/images/heic1214a/) | Hubble | NASA, ESA, G. Illingworth, D. Magee, and P. Oesch (University of California, Santa Cruz), R. Bouwens (Leiden University), and the HUDF09 Team | CC BY 4.0 |  |

Terms: [ESA/Hubble, CC BY 4.0](https://esahubble.org/copyright/), [NASA media guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/), [STScI content use policy](https://www.stsci.edu/copyright).

<details>
<summary>Reference photos, used to compare colours and light. Some appear in docs/comparisons and all are in docs/reference_board</summary>

- [Earthset, Artemis II](https://www.nasa.gov/image-detail/art002e009288/): NASA
- [Shadows at the Edge of Lunar Day](https://www.nasa.gov/image-detail/amf-art002e009281/): NASA
- [Artemis II in Eclipse](https://www.nasa.gov/image-detail/amf-art002e009301/): NASA
- [Apollo 8: Earthrise](https://www.nasa.gov/image-article/apollo-8-earthrise/): NASA
- [The Blue Marble](https://www.nasa.gov/image-article/blue-marble-view-from-apollo-17/): NASA
- [Good Morning, Earth!](https://www.nasa.gov/image-article/good-morning-earth/): NASA/Chris Williams
- [Earth Awash in Lights of the Night](https://science.nasa.gov/earth/earth-observatory/earth-awash-in-lights-of-the-night-92912/): NASA, ISS Crew Earth Observations Facility and the Earth Science and Remote Sensing Unit, Johnson Space Center
- [Sunspots](https://svs.gsfc.nasa.gov/11211): NASA/SDO/AIA/HMI/Goddard Space Flight Center
- [Magnificent Outburst](https://science.nasa.gov/photojournal/magnificent-outburst/): NASA/SDO
- [Schiaparelli Hemisphere](https://science.nasa.gov/photojournal/schiaparelli-hemisphere/): NASA/JPL/USGS
- [Views of Martian Terrain](https://science.nasa.gov/photojournal/raw-natural-and-white-balanced-views-of-martian-terrain/): NASA/JPL-Caltech/MSSS
- [Cassini Jupiter Portrait](https://science.nasa.gov/photojournal/cassini-jupiter-portrait/): NASA/JPL/Space Science Institute
- [Jupiter's Colorful Cloud Belts](https://science.nasa.gov/photojournal/jupiters-colorful-cloud-belts/): Enhanced image by Kevin M. Gill (CC-BY) based on images provided courtesy of NASA/JPL-Caltech/SwRI/MSSS
- [Saturn ... Four Years On](https://science.nasa.gov/photojournal/saturn-four-years-on/): NASA/JPL/Space Science Institute
- [The Day the Earth Smiled](https://science.nasa.gov/photojournal/the-day-the-earth-smiled/): NASA/JPL-Caltech/SSI
- [Endeavour, STS-108](https://images.nasa.gov/details/iss003e8272): NASA
- [Endeavour, STS-113](https://images.nasa.gov/details/iss005e21543): NASA
- [Endeavour, STS-126](https://www.nasa.gov/image-article/another-view-of-shuttle-endeavour/): NASA
- [Shuttle tail, STS-132](https://images.nasa.gov/details/iss023e041581): NASA (photographer: Oleg Kotov)
- [Atlantis cockpit](https://images.nasa.gov/details/KSC-99pp0441): NASA
- [Atlantis cockpit, wide view](https://images.nasa.gov/details/KSC-99pp0412): NASA

</details>

**Facts and positions.** [NASA fact sheets](https://nssdc.gsfc.nasa.gov/planetary/factsheet/) and [Astronomy Engine](https://github.com/cosinekitty/astronomy) (MIT).

**Software.** React, Three.js, React Three Fiber, drei, postprocessing, Zustand, FastAPI, PennyLane, PyTorch, scikit-learn and XGBoost are
open source. GSAP is used under its [standard no-charge licence](https://gsap.com/standard-license). The typeface is Saira, under the SIL Open Font License.

## License

The code is under the [MIT License](LICENSE). The images, maps, models and ESA data keep their own terms, listed above.
