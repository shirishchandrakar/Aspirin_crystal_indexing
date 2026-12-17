# Aspirin crystal indexing

**Microscopy Hackathon 3, Problem 1.1 (NanoMEGAS): resolving the a/c indexing ambiguity in serial electron diffraction**

Swati Mahato¹, Shirish Chandrakar², Kshitij Bagga³, Christoph Gammer¹

¹ Erich Schmid Institute of Materials Science, Leoben, Austria
² Indian Institute of Technology Kanpur, Kanpur, Uttar Pradesh, India
³ Mastercard, Gurugram, India

## The problem and the result

The a and c axes of aspirin are almost equal (a = 11.429 Å, c = 11.395 Å, 0.3 % apart), so every crystal can be indexed as *h k l* or as
*l −k h*. A list that mixes both settings is wrong. This program takes the raw frames and the unit cell, and writes **one list of h, k, l
and intensity with all crystals in the same setting and the axes a and c named**. It uses no atomic positions and no space group.

## Quick start

Needs Python 3.11 or later (tested with 3.13). In the folder of this README:

```
pip install -r requirements.txt
python -m aspirin_indexing PATH_TO_RAW_FRAMES -o results
```

The list to submit is then `results/merged.hkl`; `results/README_results.txt` says whether all checks passed.

| Way to run | How |
|---|---|
| Notebook | Open `aspirin_crystal_indexing.ipynb`, set `DATA` to the folder with the raw frames, run all cells |
| Window | `python -m aspirin_indexing.gui`, or double-click `start_gui.bat` on Windows. It opens in the browser and runs on this computer only |
| Check against a known structure | `python -m aspirin_indexing check results structure.cif` (afterwards; it changes nothing) |

The defaults are the values of the challenge: cell 11.429 6.597 11.395 90 95.75 90, 0.00583 1/Å per pixel, 1° precession. The voltage,
200 kV, is an assumption. All can be changed; see `python -m aspirin_indexing -h`.

Reads TIFF, NPY, MRC and PNG, single frames or stacks. BLO, MIB, DM and HDF5 need `pip install rosettasciio`. The raw files are only read.

## Method

1. **Preprocess and sort.** Mask hot pixels and the cross between the detector chips, find the beam, estimate the background. Frames
   without crystals are sorted out by the number of clear spots and the diffuse scattering.
2. **Find spots.** Three finders: a small neural network (15 × 15 px patches, trained on random lattices only), correlation with an 11 × 11 px
   template, and a matched filter for sparse electron counts. The data decide which goes first; the others are backups.
3. **Index with a = c.** Both axes get their mean, so nothing is decided too early. Pairs of spots give trial orientations, the one that
   explains the most spots is refined by least squares. Detector distortion is fitted with all crystals.
4. **Decoy test.** 40 of the frames are also indexed with five invented cells of the same volume. The acceptance limit is the level that only 5 % of
   these results reach. A crystal below it is kept only if its intensities agree with the other crystals.
5. **Choose the setting of each crystal.** Two scores are added (log-likelihood ratios); at least 3 is needed.
   - Position: `(S2 − S1) / 2σ²`, where S1 and S2 are the weighted sums of squared position errors of the two settings, fitted with the true cell.
   - Intensity: `−n/2 · ln(1 − r²)` for each setting, where r is the correlation of n reflections with the other crystals (a negative r counts as 0).
6. **Name the axes.** Intensities only bring all crystals into the same setting. Which axis is a comes from the positions alone: the position
   scores of all crystals are added. A positive sum keeps the names, a negative one exchanges a and c everywhere. At least 3 σ is
   needed. The refined ratio a/c is a second check.
7. **Merge.** Every frame gets a scale and a B factor; reflections are averaged in 2/m and written in SHELX HKLF 4 format.

Comparing intensities between frames uses measured data only, in the way of Brehm & Diederichs (2014). To use spot positions alone, add
`--mode geometry`; far fewer crystals are then certain.

## Results folder

| File | Content |
|---|---|
| `merged.hkl` | The result, if `README_results.txt` says READY |
| `merged_ac_exchanged.hkl` | The same data with a and c exchanged, for comparison |
| `unmerged.hkl`, `reflections.csv` | Every observation; batch number = crystal |
| `frames.csv` | Outcome, reason, orientation and scores of every frame |
| `report.png`, `gallery.png`, `report_1` to `report_4` | Pictures |
| `summary.json`, `README_results.txt`, `log.txt` | Numbers and checks |
| `calibration.npz` | For indexing new frames in the window |

## Tests and limits

**The numbers below come from simulated frames** that resemble the real ones (sparse counts, wandering beam, distortion, chip gap, empty
frames). The simulated packing is not that of real aspirin, and multiple scattering is only imitated, so real data will do less well.

| Test | Result |
|---|---|
| 300 frames: crystals merged | 178, of these 173 with correct indices |
| Correctly indexed crystals in the right a/c setting | 173 of 173 |
| Correlation with the true amplitudes | 0.927 |
| Time, two processor cores, without pictures | 71 s |
| 90 new frames, one by one: marked "Indexed" | 33, of these 32 correct, none with a and c exchanged |

The video shows another simulated run of 210 frames. The BLO, MIB, DM and HDF5 formats are untested.

## Files

| File | Purpose |
|---|---|
| `aspirin_indexing/` | The program |
| `aspirin_crystal_indexing.ipynb` | Notebook for a complete run |
| `start_gui.bat`, `start_gui.sh` | Start the window |
| `simulate.py`, `score.py`, `solve_check.py` | Make simulated frames (needs `rdkit`) and compare a run with the truth |
| `train_cnn.py` | Training of the spot network (needs `jax`) |

## Reference

Brehm, W. & Diederichs, K. (2014). Acta Cryst. D70, 101-109. doi:10.1107/S1399004713025431
