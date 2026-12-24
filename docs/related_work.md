# Related work

This project puts a protection level around a drone's position when that position comes from matching
images to a satellite map. This page lists the work it builds on or comes close to, and says what is
different. The last section says which gap is left.

**When and how.** Searched on 24 December 2026, in English, with a general web search. This field
moves every month, so repeat the search before relying on this page.

**How far each source was read.** Each entry says one of these:

- **Full text**: the whole article was put through a page reader, a tool that answers questions about
  a page. That is weaker than reading every line. Check a number in the source before you reuse it.
- **Parts**: some sections were read as plain text.
- **Abstract**: the abstract page only.
- **Search result**: only what a search engine showed. Treat these as pointers.

"Reports no integrity numbers" means that none were found in what was read.

## Contents

1. [The closest works](#1-the-closest-works)
2. [Finding a drone on a satellite map, frame after frame](#2-finding-a-drone-on-a-satellite-map-frame-after-frame)
3. [Integrity for cameras and maps](#3-integrity-for-cameras-and-maps)
4. [Solution separation and RAIM](#4-solution-separation-and-raim)
5. [Knowing when a place match is wrong](#5-knowing-when-a-place-match-is-wrong)
6. [Datasets](#6-datasets)
7. [What gap is left](#7-what-gap-is-left)

## 1. The closest works

### GeoAnchor: *Knowing When You Do Not Know* (Günel, 2026)

[arXiv 2612.00042](https://arxiv.org/abs/2612.00042). **Read: full text of the paper. The code was not
opened for this review.**

- **What it does.** It combines visual odometry with satellite matching in a particle filter. DINOv2
  proposes places, LoFTR matches them, and a robust homography checks the match. It learns the compass
  error in flight from the rotation that each match still needs.
- **What it reports.** Ten real UAV-VisLoc flights. On seven of them the median error is 8.4 to 24.8 m.
  On the other three it does not work well. On flight 03 it reports a median of 8.35 m over all 768
  frames. The share of frames that match the map, which can be measured before a flight, predicts
  whether the system will work there. It also reports a useful negative result: a stronger matcher
  (RoMa) made navigation worse, because it matches unrelated images with confidence.
- **How this project differs.** GeoAnchor did the navigation part before this project, and on more
  flights. This project uses the same recipe: odometry, DINOv2 retrieval, matching, homography check, particle
  filter, and compass error from match rotation. What it adds is a protection level per frame, and a
  score for that level against the truth. The paper gives no error bound per frame and does not test
  one. Its "coverage" is the share of frames that get a position, which is a different thing.
- **To be fair to it.** Its code is reported to output an uncertainty and a reliability flag that the
  paper does not describe. A fair comparison must use them.

### AMISS: *An Integrity Framework for Magnetic Navigation* (Shankar, Sengupta, Clawson, Pullen, 2026)

[arXiv 2611.24893](https://arxiv.org/abs/2611.24893). **Read: full text.**

- **What it does.** Aircraft position from a map of the Earth's magnetic field, with a solution
  separation monitor on top. It works over a window of time, and it outputs protection levels.
- **What it reports.** One simulated path with injected faults, 100 random runs. Protection levels are
  thousands of metres. Missed detections are frequent, roughly 30 to 60% of faults depending on the
  setting, and the authors say more work is needed.
- **How this project differs.** The idea is the same: a map, a sequence, and solution separation over
  time. The sensor and scale are different, and AMISS has no real flight. It leaves map errors that are
  linked over space to later work. A shifted map is the blind spot of this project too.

### *Quantifying Robot Localization Safety* (Abdul Hafez, Duenas Arana, Joerger, Spenko, 2020)

[Record](https://par.nsf.gov/biblio/10203881), [text](https://par.nsf.gov/servlets/purl/10203881).
**Read: parts (abstract, introduction, experiments).**

- **What it does.** It brings solution separation to a robot that finds itself from mapped landmarks,
  using a sliding window of past measurements.
- **What it reports.** Simulation, and one drive of a real car with laser scanners past mapped poles
  and tree trunks. It bounds the integrity risk by calculation. Availability was 92% with solution
  separation and 85% with a chi-squared test.
- **How this project differs.** It is the earliest work found here that applies solution separation to
  map-based navigation on real data. It calculates a risk from assumed fault rates. This project counts
  how often the bound failed against the truth. The sensor is a laser and GPS updates are part of the
  estimate, so it is neither visual nor GPS-denied.

## 2. Finding a drone on a satellite map, frame after frame

Localisation itself is a busy field. None of these reports a protection level, or how often the system
was dangerously wrong without a warning.

**Kinnari, Verdoja, Kyrki (2021), *GNSS-denied geolocalization of UAVs by visual matching of onboard
camera images with orthophotos*.** [arXiv 2103.14381](https://arxiv.org/abs/2103.14381). *Full text.*
A particle filter joins odometry with matching to an aerial photo map. Three real flights in Sweden,
4 to 7 km each, with simulated inertial data. The spread of the particles is shown but not checked
against the error.

**Kinnari and others (2022), *LSVL*.** [arXiv 2212.03581](https://arxiv.org/abs/2212.03581). *Full
text.* It searches 100 km² with a grid filter, on eight flights of about 41 km in all, with simulated
odometry. The estimate counts as converged once its spread falls below 100 m. The best version is then
12.6 m off on average. One older method it compares with also "converged" in most flights, with a mean
error of about 4 km. So a filter that is sure and wrong has been seen in this field before. LSVL does
not count how often it happens frame by frame. An [earlier paper](https://arxiv.org/abs/2110.01967)
handles winter and summer images (*abstract*).

**ObliqueLoc (Liu, Zhang, Li, Xiao, 2026).** [arXiv 2612.04930](https://arxiv.org/abs/2612.04930).
*Full text.* The filter's own uncertainty decides how far to search, and map fixes that do not fit are
refused. Median error of 3.4 m on 139 real videos. It uses uncertainty, but does not test whether that
uncertainty is right. "Coverage" there again means that an answer was given.

**TRACE-Loc (Liao, Chen, Li, Liu, 2026).** [Drones 10, 794](https://doi.org/10.3390/drones10110794).
*Parts.* It picks a believable path through the retrieval candidates, on the UAV-VisLoc dataset. Like
this project it resamples blocks of frames to get its intervals. It is about finding a first position,
not about bounding the error.

**Others, in short:**

| Work | What it is | Read |
|---|---|---|
| [NGPS](https://arxiv.org/abs/2607.18936) (Sharma, 2026) | Satellite matching in a Kalman filter whose trust follows match quality; five flights, 2.9 m RMSE | Abstract |
| [OrthoSLAM](https://arxiv.org/abs/2612.04261) (Dhaouadi and others, 2026) | Full pose from an aerial photo map without a height model; 26 real flights | Abstract |
| [CPFL](https://www.mdpi.com/2504-446x/10/6/437) (Su and others, 2026) | Particle filter without inertial data; says "lost" when the match score is low; one area | Most of the text |
| [SWA-PF](https://arxiv.org/abs/2509.13795) (Yuan and others, 2025) | Particle filter on labelled images (road, building, and so on) | Full text |
| [NaviLoc](https://www.mdpi.com/2504-446X/10/2/97) (Shpagin, Panchenko, 2026) | Fits the whole path at once; one 2.3 km flight, 58 frames | Full text |
| [GIM with a particle filter](https://link.springer.com/article/10.1186/s43020-026-00232-w) (Li, Jiang and others, 2026) | A matcher used without extra training, plus a particle filter | Search result |
| [Jurevičius and others](https://arxiv.org/abs/1910.12121) (2019) | How to turn image likeness into particle weights; simulated flights | Abstract |
| [FAVILoc](https://github.com/zlthaha/FAVILoc) | Open code; 2.8 to 6.5 m RMSE on nine AerialVL sequences | Project page |

## 3. Integrity for cameras and maps

**Zhu, Meurer, Günther (2022), *Integrity of Visual Navigation*.**
[NAVIGATION 69(2)](https://navi.ion.org/content/69/2/navi.518). *Most of the text.* A review. Cameras
have no agreed integrity method, and GPS methods do not carry over directly. It names wrong matches on
repeating patterns as a fault of their own kind, and warns that more than half of the measurements can
be wrong at once. Map-based methods are only touched on.

**Li and Waslander (2019), *Visual Measurement Integrity Monitoring for UAV Localization*.**
[arXiv 1909.08537](https://arxiv.org/abs/1909.08537). *Full text.* A protection level for a stereo
camera inside a known feature map, in the style of GPS monitoring. Tested on real recordings in one
machine hall. Its level held the error in about 95% of frames on most sequences, where the usual
three-sigma bound held far fewer. *Difference:* a hall and not a flight over land, the faults are
single features, and each frame is judged by itself. A whole wrong place that several frames agree on
is not the fault it looks for.

**Gupta and Gao (2021), *Data-Driven Protection Levels for Camera and 3D Map-Based Safe Urban
Localization*.** [arXiv 2101.06379](https://arxiv.org/abs/2101.06379). *Full text.* A neural network
estimates the position error of a car's camera against a laser-scanned map, and turns it into a
protection level. On one held-out KITTI drive the bound failed in about 1% of frames, which was the
target. False alarms were frequent: 14 to 47%. *Difference:* it starts within about a metre of the
truth, and each frame is separate. But it does what this project wants to do: it measures a visual
protection level against truth on real data, and it shows the price.

**Zheng, Wen, Hsu (2022), line features with a prior 3D map.**
[arXiv 2211.15127](https://arxiv.org/abs/2211.15127). *Abstract.* A protection level that allows for
several wrong lines at once. Tested with an indoor drone and an outdoor ground vehicle.

**Bruvik and others (2026), *Protection Levels for Vision-Based Pose Estimation*.**
[arXiv 2608.10023](https://arxiv.org/abs/2608.10023). *Full text.* Protection levels for landing by
sight, from the corners of a runway. Simulated noise only; the authors leave real images to later work.
The risk numbers in it are design targets, not measurements.

**SASGeo (Trukhina, Vashkelis, 2026).** [arXiv 2607.07737](https://arxiv.org/abs/2607.07737). *Full
text.* It defines the chance that a map fix is false, and accepts a fix only when that chance is low
enough for the mission. The test is 220 made-up single-frame searches. The calibrated version of that
chance is described but not built. *Difference:* this project needs the same quantity, but does not
rely on it alone, because false fixes can come in runs.

**Alja'afreh, Karime, Al Mallah (2026), *Integrity-Aware Hierarchical Navigation for UAVs*.**
[Drones 10, 738](https://www.mdpi.com/2504-446x/10/10/738). *First half of the text.* Real flights of a
small drone that notices false GPS signals and recovers by satellite matching. It reports detection
and false alarm rates for its GPS check. The authors say themselves that they compute no protection
level and no rate of hazardous misleading information. *Difference:* the monitor watches GPS, not the
map fix.

**Larson (2010), *An Integrity Framework for Image-Based Navigation Systems*.**
[Dissertation, AFIT](https://scholar.afit.edu/etd/1967/). *Abstract.* An early carry-over of GPS
integrity to images of mapped targets. It finds that knowing the camera's attitude helps a lot.

**Uijt de Haag and others (2001), terrain database integrity monitor.**
[NASA](https://ntrs.nasa.gov/citations/20040086062). *Parts.* It checks a stored terrain map against a
radar altimeter, in real flights near two airports. A coarse map caused false alarms. *Difference:* GPS
gives the position, and the monitor checks the map. That is the check this project lacks: it needs a
second source that does not share the map's error. A
[later paper](https://ieeexplore.ieee.org/document/1391321) extends it to sideways shifts and to
navigation by terrain (*search result*).

**Honeywell patent US 11835341 (2023), integrity monitoring for map-based vision navigation.**
[Text](https://patents.google.com/patent/US11835341B2/en). *Full text.* Several layers of filters
compare features from cameras with overlapping views and give protection levels. No flight data is
shown. This is a description of a document and not legal advice. Anyone with commercial plans should
have it read properly.

## 4. Solution separation and RAIM

RAIM is how a GPS receiver checks itself: it has more satellites than it needs, so it can test whether
they agree. **Solution separation** computes the position again with some satellites left out. If the
answers differ a lot, one of the left-out satellites may be faulty, and the protection level grows.

- **Blanch and others (2012), *Advanced RAIM User Algorithm Description*.**
  [Paper](https://web.stanford.edu/group/scpnt/gpslab/pubs/papers/Blanch_IONGNSS_2012_B5_nr7_rev2.pdf).
  *Parts.* The step-by-step method. The risk is shared out over a list of possible faults, each with a
  known prior chance.
- **Gupta and Gao (2021), *Reliable GNSS Localization Against Multiple Faults Using a Particle Filter
  Framework*.** [arXiv 2101.06380](https://arxiv.org/abs/2101.06380). *Full text.* A particle filter
  that expects several faulty satellites and estimates the risk itself. Its uncertainty is cautious, so
  false alarms are common.

**What this project borrows, and what it cannot.** It borrows the comparison. The two solutions are not
"all satellites" and "one left out". They are the position now, and an older position carried forward by
odometry. It cannot borrow the guarantee. Aviation has agreed figures for how often a satellite fails. No
such figure was found for how often a satellite map match fails, or how long a run of false ones lasts. So there is no calculated risk
such as one in ten million here, only counts.

## 5. Knowing when a place match is wrong

**Claxton and others (2024), *Improving Visual Place Recognition Based Robot Navigation by Verifying
Localization Estimates*.** [arXiv 2407.08162](https://arxiv.org/abs/2407.08162). *Full text.* A small
network judges whether each place match is within tolerance. A ground robot then uses only the matches
of the last 1.5 m that passed, carried forward by odometry. In one test, precision rose from 97.1 to
99.9% while the share of frames with an answer fell to 90%. *Difference:* the answer is yes or no, with
no radius, and long runs of false matches are not tested. The trade is the same as here: fewer wrong
answers for less availability.

**Hussaini, Fischer, Milford (2025).** [arXiv 2503.06840](https://arxiv.org/abs/2503.06840).
*Abstract.* Predicts for each frame whether matching a sequence will help or mislead.

**Noumane and Aboussalah (2026), *When Structure Is Not Enough: Geometry and Reliability in UAV-to-Map
Localization*.** [SSRN 7549358](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7549358). *Search
result; the page itself could not be opened.* As shown there, comparing the best place with the next best
does not reliably reveal large errors on UAV-VisLoc. **This matters here:** the false-fix model in this
project uses that same comparison as one of its inputs. It must earn its place on flights kept apart.

**Gebreyesus, Alkhatib, Lowry (2026), *Conformal Prediction for Reliable Visual Place Recognition*.**
[arXiv 2612.26890](https://arxiv.org/abs/2612.26890). *Full text.* Returns a set of places that holds
the right one at a chosen rate. At a 90% target it reached 89 to 93%. That holds only if calibration
images resemble test images. When they differed, by season or by day and night, it fell as low as 58%.
*Difference:* street and rail images, one at a time. The warning carries over: a bound calibrated on
some flights may fail on a flight that looks different.

**Zaffar, Nan, Kooij (2024), *On the Estimation of Image-Matching Uncertainty in Visual Place
Recognition*.** [arXiv 2404.00546](https://arxiv.org/abs/2404.00546). *Full text.* The plain distance
between two image descriptions beats several learned uncertainties. Checking the geometry of the match is
best, and slowest. That supports checking every match with a homography, as is done here.

**Miller and others (2025), *Through the Lens of Doubt*.**
[arXiv 2510.13464](https://arxiv.org/abs/2510.13464). *Abstract.* Uncertainty from the pattern of
retrieval scores, without training.

**UASTHN (Xiao, Loianno, 2025).** [arXiv 2502.01035](https://arxiv.org/abs/2502.01035). *Full text.*
Night-time heat images against satellite maps. It matches several cut-outs of the same image and refuses
the answer when they disagree. About 7 m error with 97% of images answered. Single images.

## 6. Datasets

| Dataset | Contents | Read |
|---|---|---|
| [UAV-VisLoc](https://arxiv.org/abs/2405.11936) (Xu and others, 2024) | 6,742 drone images, 11 satellite maps, China | Abstract |
| [UAV-VisLoc, extended](https://zenodo.org/records/24442075) (2026) | 14,998 images in 30 sequences, CC BY 4.0. Sequences 22 to 30 are cut from aerial photo maps and are not flights | Record page |
| [AerialVL](https://github.com/hmf21/AerialVL) (He and others, 2024) | 11 sequences, about 70 km, MIT licence | Project page |
| [VPAIR](https://github.com/AerVisLoc/vpair) (Schleiss and others, 2022) | More than 100 km between Bonn and the Eifel; academic use only | Project page |
| [ALTO](https://arxiv.org/abs/2207.12317) (Cisneros and others, 2022) | Two helicopter flights of about 150 and 260 km | Abstract |

## 7. What gap is left

**Every part of this project exists somewhere else.**

- Sequential satellite-map navigation on real flights: GeoAnchor and several others.
- Solution separation over a time window: AMISS, and Abdul Hafez and others.
- A visual protection level checked against truth on real data: Li and Waslander, Gupta and Gao.
- A monitor on real flights of a drone that also uses satellite matching: Alja'afreh and others, but it
  watches GPS.

**What was not found is all of it together:** for navigation on a satellite map, on real flights, how
often the system was dangerously wrong while it claimed to be fine, how often it was usable, and how
long the alarm took.

**Three cautions.**

1. *Not found is not the same as not done.* This was a web search in English. Conference papers behind
   paywalls, theses, military reports and company work are hardly covered. Several entries above were
   read only as abstracts.
2. *The gap is narrow.* It is a measurement that seems to be missing, not a new method. AMISS shows that
   others are working on the same idea for other maps, so it may close soon.
3. *This project has not closed it either.* So far the monitor has been scored on one real flight, the
   development flight, and that flight has no dangerous error for it to catch. The
   [write-up](writeup.md) gives the state of the results.
