# Conditioning variables beyond the time of flight

Candidates from the guided-wave SHM literature for conditioning KE-GAN v2, checked against the OGW plate
(500 x 500 x 2 mm quasi-isotropic CFRP, 5-cycle Hann burst at 40 kHz, damage = aluminium disk on tacky tape).

Data-access settings:

- A: intact measurements and physics only. This is the setting of KE-GAN v2.
- B: A plus damaged measurements of the dev groups (D5-D8, D21-D24). Test damages are never used.
- C: the damaged measurement of the same damage that is generated (case study 1 of the paper, PCC). Not a
  prediction; results in C are not compared with A or B.

Facts from the data used below (local analysis scripts, not part of the repository): at 40 kHz the A0 mode dominates (calibrated speed about
1.2 mm/us; the dataset paper reports an A0 phase velocity of 1166 m/s at 20 C). In-band intact energy before the A0
direct wave is 3 % (median), so S0 is weak. Of the in-band signature energy, 59 % lies within +-25 samples of the A0
scattered time of flight, 14 % 25-60 samples after it, 25 % later, 2 % before it. The spectral centroid of the
signatures is 38.5 kHz, of the direct-wave packets 39.2 kHz.

| candidate | physical rationale | how it is computed | data needed | setting | tested here |
|---|---|---|---|---|---|
| A0 scattered time of flight (current) | the wave scattered at the damage arrives after travelling actuator-damage-sensor | anisotropic slowness fitted to direct-wave times of intact data | intact | A | baseline |
| scattered energy from geometric spreading (current) | cylindrical spreading, energy ~ 1/(d1 d2) | from geometry; overall level kappa unknown (0.01 assumed) | geometry | A (shape), B for kappa | baseline |
| scattering directivity | scatterers do not radiate equally in all directions; delaminations scatter mostly forward, a surface mass (magnet) blocks forward transmission and scatters more evenly [Hervin and Fromme] | energy factor ((1 + cos theta)/2)^n, theta between incident and scattered direction; n chosen on dev | geometry | A (n from dev scores) | A1, trained |
| calibrated scattering strength | the level and directivity of scattering depend on the scatterer (size/wavelength, bonding) | fit kappa and n to per-path signature energy of dev damages | damaged, dev groups | B | B1, trained |
| dispersion-aware arrival and shape | A0 is dispersive; the packet widens with distance, so a longer scattered path gives a longer packet | stretch the envelope of the direct packet by the width growth fitted over the 36 direct paths (0.022 samples/mm) | intact | A | A2, no gain, not trained |
| multi-mode arrivals (S0, mode conversion) | each mode, and converted modes, arrive at their own time | per-mode group velocity from intact direct waves | intact | A | not trained: S0 carries about 3 % of the energy at 40 kHz and 2 % of the signature energy is earlier than A0; relevant at higher excitation frequencies |
| boundary reflections of the scattered wave | the scattered wave also reaches the sensor via the plate edges | image sources for the four edges, before and after the damage, spreading amplitudes | geometry | A | A3/A5, worse in band, not trained |
| direct-wave shadowing | a scatterer on or near the direct path lowers and delays the direct wave (Fresnel zone; the elliptical weighting of RAPID) | kernel in the distance from damage to path | geometry for the shape, level unknown | A shape, B level | partly covered by the directivity factor (largest for paths through the damage); not tested on its own |
| scatterer ringing | a bonded mass can act as a resonator and ring after the incident packet | packet convolved with exp(-t/tau), tau fitted on dev envelopes | damaged, dev | B | B2, same as B1, not trained |
| frequency-band amplitude ratios | scattering strength depends on frequency (size/wavelength) | ratio of signature energy in sub-bands, or across excitation frequencies | multi-frequency excitations (40-260 kHz exist in OGW; only 40 kHz is cached here) | A needs a scatterer model, B/C if measured | not tested: at 40 kHz the signature spectrum matches the direct packet (centroid 38.5 vs 39.2 kHz) |
| temperature / environment | temperature changes the A0 velocity (-0.825 m/s per C in the dataset paper) and causes a global change on all paths | velocity and amplitude shift from temperature | temperature labels of the measurements | A if labels exist | not tested; 70 % of the full-band signature energy is below 10 kHz and is the same at every damage position, which looks like such a global change |
| damage indices of the measured signal (SDC/PCC, scattered energy, band ratios) | standard SHM damage indices [RAPID, delay-and-sum] | from the damaged measurement of the same damage | damaged, same damage | C | not tested; the published PCC model (V0) is in this setting |

Sources: Hervin and Fromme, anisotropy influence on guided wave scattering for composite structure monitoring
(https://discovery.ucl.ac.uk/id/eprint/10159840/), only the search summary was readable, the PDF could not be parsed
here; Moll et al., temperature affected guided wave propagation in a composite plate complementing the Open Guided Waves
platform, Sci. Data 2019 (https://pmc.ncbi.nlm.nih.gov/articles/PMC6778066/); delay-and-sum localisation in
composites (https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10181622/); RAPID and its signal difference coefficient
(https://mdpi.com/1996-1944/15/11/3887); dispersion compensation for multimodal Lamb waves
(https://researchonline.ljmu.ac.uk/id/eprint/28679/).
