# Shape model learned from a transparent in-image barcode

Code and results of the paper *Crack-Width Measurement Using a Shape Model Learned from a Transparent In-Image Barcode* (under review). The photographs are in [`../images`](../images).

The label carries 18 black bars of five known thicknesses on transparent film, so that the bars lie on the same surface as the crack. In every photograph, a small conditional variational autoencoder is trained on the pixel rows of these bars. It generates 64 templates for each of 481 thicknesses. A single pixel row of the crack is compared with all templates: the most similar thickness is the width, and the scores give a 90 % range. Nothing is carried over from one photograph to another.

## Measure one photograph

```
pip install -r requirements.txt
python measure.py ../images/concrete_crack/1786287857.webp --between 966,2614,976,2746
```

`--between` gives two points in pixels, one on either side of the crack. The width is read where the line between them crosses the crack, perpendicular to the crack. The program prints

```
16.71 px/mm, 299 pixel rows of the barcode
texture beside the crack 0.103 (textured surface)
crack inclined by 6 degrees to the pixel grid
width 0.440 mm, 90 % range 0.350 to 0.540 mm
five neighbouring profiles: [0.495, 0.47, 0.44, 0.365, 0.34]
```

Without `--between`, the 14 lines of the printed gauge above the label are measured, which tests the method against known widths:

```
python measure.py ../images/fabric/VisionCrack_1793252955426.JPG
```

One photograph takes about one minute on one processor core (`VC3_THREADS` sets the number of threads). No graphics card is needed.

## Numbers of the paper

```
python report.py
```

prints the numbers of Tables 2 and 3 and of Sections 3.2 to 3.7 from the saved results in `results/` within seconds. The scripts below measure the photographs again and write to `work/`. The long ones can be shared between processes, for example `python gauge.py 0 2` and `python gauge.py 1 2`.

| Script | Part of the paper | Results of the paper in `results/` |
|---|---|---|
| `gauge.py` | Table 2, Sections 3.2 to 3.4: 14 printed lines, 44 photographs, 109,186 pixel rows | `table2_methods.csv`, `range_coverage.csv`, `gauge_rows/` |
| `visioncrack.py` | Table 2, first row: the VisionCrack method on the same rows | `table2_methods.csv` |
| `variants.py` | Table 3 and Section 3.5: number of templates, mean of several rows, random seeds | `table3_variants.csv` |
| `thin_bars.py` | Section 3.6: thin bars left out, joined profiles | `thin_bars.csv` |
| `wall_crack.py` | Section 3.7: crack in a wall, barcode on transparent and on opaque film | `wall_crack.csv` |
| `concrete_crack.py` | Section 3.7 and Figure 10: crack in concrete, four points | `concrete_crack.csv` |
| `inclination.py` | lines that cross the pixel rows at 0 to 30 degrees | `inclination.csv` |

`lib.py` takes the profiles from a photograph, `model.py` holds the shape model, the templates and the range, `features.py` collects the profiles of one photograph, and `paths.py` sets the folders.

## Result files

Widths and errors are in millimetres. `tag` is the name of the photograph.

| File | Contents |
|---|---|
| `photographs.csv` | photographs of the printed gauge, with the 44 of the test set |
| `table2_methods.csv` | mean absolute error of each method per photograph, and the share of rows within 0.05 mm (`_within`) |
| `table3_variants.csv` | the same for 1, 8, 64 and 256 templates per thickness and for the mean of 1, 3 and 5 pixel rows |
| `fixed_threshold.csv` | Figure 7b: error with one threshold for all surfaces, calibrated on the bars |
| `range_coverage.csv` | share of the rows whose 50, 80, 90 and 95 % range holds the printed width, and width of the 90 % range |
| `gauge_rows/<surface>.csv` | every pixel row (`row`) of every gauge line (`line`, 0 to 13): printed width, width by each method, and the limits `lo` and `hi` of the 90 % range |
| `thin_bars.csv` | error on the lines of 0.50 to 1.00 mm when the bars of 0.50 and 1.00 mm are left out |
| `wall_crack.csv` | five pixel rows of the wall crack in each photograph; row 0 lies on the line where the crack scale read 0.40 mm |
| `wall_crack_rows.csv` | input of `wall_crack.py`: pixel row of that line (`yb`) and pixel column of the crack (`cx`) |
| `concrete_crack.csv` | width, range and inclination at the four points of the concrete crack |
| `inclination.csv` | error at each angle, without and with the correction by the cosine |

`gauge_rows/` is a repeated run with the code of this folder. Its mean error agrees with the paper (0.0361 mm in both), and the error of a single photograph differs from `table2_methods.csv` by 0.007 mm at most. The coverage by line width and the errors above 0.10 mm in the paper come from this run.

## Crack-scale readings

- Wall crack: 0.40 mm on the line where the paint changes colour.
- Concrete crack, points 1 to 4 from left to right: 0.50, 0.30, 0.40 and 0.55 mm. These readings were taken after the photographs had been measured, on the block closed again after its use in another study. An earlier reading gave 0.40, 0.30, 0.30 and 0.50 mm.

The widths of the printed lines are design widths. They were not measured with another instrument.
