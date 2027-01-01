# SheetFree: find the ink in a closed scroll before anyone traces a sheet

To read a Herculaneum scroll today, someone first has to trace each papyrus sheet through the CT scan, and that is the slow part. SheetFree doesn't wait for it. It takes the raw scan, finds the sheets inside small cubes by itself, and returns a 3D map of ink. Tracing can then start where the writing is.

![A closed scroll, the ink SheetFree finds in it, and one sheet: raw scan, SheetFree and published labels](scan-to-letters.png)

*PHerc0139. SheetFree read 18 mm of this scroll's height with no traced sheet. A published trace (blue) was used only afterwards, to look at the result. This is the 35 mm stretch with the most labelled letters in the part we read. Both ink networks were trained on other parts of this scroll; scrolls they never saw are [below](#close-to-tracing-first-on-intact-scrolls).*

## Watch the letters appear

![The raw scan of one sheet wipes to SheetFree's reading, and lines of Greek letters appear](reveal.gif)

The same sheet twice: the raw CT scan, where you see only fibres, then SheetFree's reading. In the top line on the right, **ΧΟΝ** stands out.

## The letters vanish from the wrong side

Ink sits on one face of the papyrus. So we read the same papyrus again from its back, with everything else unchanged. Real letters should disappear, and they do.

![One passage of PHerc0139 read by SheetFree from the written side and from the wrong side](both-sides.png)

*The passage from the top of this page, read from both sides. One fixed grey range for both.*

![Ten letters of PHerc0814: the label, the usual way, SheetFree, and SheetFree from the wrong side](letters.png)

*The ten letters of PHerc0814 that SheetFree reads best, out of 97. The label shapes were mostly cut from a published prediction made the usual way, so the first two rows match by design. The third row was made without a sheet.*

| All complete letters in the 18 mm we read from both sides | SheetFree | Wrong side |
|---|---|---|
| PHerc0814, 97 letters: mean AUC (0.5 is chance, 1 is perfect) | **0.869** | 0.495 |
| PHerc0139, 86 letters: mean AUC | **0.849** | 0.528 |
| Letters above 0.8, both scrolls | **140** of 183 | 0 of 183 |

## The same lines on other scrolls

![PHerc0306B and PHerc0343: the published ink map, SheetFree with no sheet, and the control](published-text.png)

Left, the published ink map, made on a traced sheet. Middle, SheetFree, which was given no sheet. Right, the same papyrus from the wrong side. Against the published maps SheetFree scores 0.983 and 0.961, and the wrong side 0.470 and 0.677. Those maps come from Reader V3, one of our two networks, so this shows that the traced sheet isn't needed; it is not separate proof of ink.

## Six metres of papyrus in one run

We gave SheetFree one slab of PHerc0814, the scroll's centre line and no traced sheet: 45 mm of the scroll's height, 29,533 cubes. It took 1 hour 52 minutes on two machines working in parallel, one of them with an RTX 3080. At its measured speed, that card alone would need a little over five hours.

![The 82 windings of PHerc0814, read before any sheet was traced](slab-strip.png)

*All 82 windings, 1,183 cm² of papyrus, cut into ten rows. [GreenTomato5's published strip](https://huggingface.co/datasets/GreenTomato5/herculaneum-strips) was used only afterwards, to look at the finished scores. Grey: no traced sheet.*

**Then it says where to trace first.** `where_to_trace.py` ranks 1.2 mm blocks by how much strong ink they hold. It needs no labels and no sheet, and we fixed the rule before scoring any letter:

| The best 10% of blocks hold | Labelled letters | Traced papyrus | Against chance |
|---|---|---|---|
| **PHerc0814, whole slab** | **51%** of 501 | 18% | **2.9 times** |
| PHerc0814 from the wrong side, middle 18 mm | 24% of 469 | 15% | 1.6 times |
| PHerc0814 by scan brightness alone, middle 18 mm | 8% of 469 | 14% | 0.6 times |
| **PHerc0139, 18 mm** | **30%** of 93 | 16% | **1.9 times** |
| PHerc0139 from the wrong side | 12% of 93 | 15% | 0.8 times |
| PHerc0139 by scan brightness alone | 12% of 93 | 11% | 1.0 times |

From the wrong side the lead disappears on PHerc0139 and shrinks on PHerc0814. What is left there comes from well-kept papyrus: people could only label letters where the papyrus is in good shape.

**[Download the finished slab](../../releases/tag/pherc0814)**: the scores at half size (3 GB), the full-size reading along the strip, and the ranked places, so you can use the result without running anything.

## Close to tracing first, on intact scrolls

![Five scrolls: labelled letters, the usual way with a traced sheet, SheetFree with no sheet, and SheetFree with the sheet](sheetfree-scrolls.png)

*Left to right: labelled letters; the usual way, Argus V3 given the traced sheet; SheetFree given no sheet; SheetFree given the sheet. On PHerc0139, PHerc0814 and PHerc1451 we took the window with the most labelled letters, before any reading was seen. PHerc0841 and PHerc1447 are patches we used to choose settings. We also read a second window on each of the first three, picked where the usual way scores best. The usual way is further ahead there: [see both sets](RESULTS.md#a-second-set-of-windows-picked-where-the-usual-way-is-at-its-best).*

| Mean AUC against labelled ink | SheetFree, **no sheet** | Best other reader without a sheet | The usual way, **traced sheet given** |
|---|---|---|---|
| PHerc0841, new to both networks | **0.882** | 0.878 | 0.885 |
| PHerc0814, 96 letters | **0.870** | 0.868 | 0.880 |
| PHerc0139, 63 letters | **0.841** | 0.839 | 0.855 |
| PHerc1451, 11 letters, new to both | 0.726 | **0.734** | 0.742 |
| PHerc0846A, crushed, new to both | 0.665 | **0.715** | 0.755 |

On the four intact scrolls SheetFree comes within 0.02 of a reader that was handed the traced sheet. It is level with the best other sheet-free reader there, and behind on crushed papyrus. If you do have a trace, `read_sheet.py` combines both readings: 0.889 against 0.880 on PHerc0814, and level on two other scrolls. [Every number, range and rival](RESULTS.md#against-other-ways-to-read-without-a-sheet).

## Prize-winning text, found without a sheet

On 28 December the organisers [announced](https://scrollprize.substack.com/p/santa-brought-letters-first-letters) the last First Letters winners, whose traced sheets and ink maps are public. SheetFree was given neither, and its settings were chosen without them.

![The three winning ink maps, SheetFree with no sheet, and the control](winning-text.png)

| Text | Area | AUC, no sheet | AUC, wrong side | Published ink found at 1% false marks | Same, wrong side |
|---|---|---|---|---|---|
| PHerc1545 winning text | 6.4 cm² | **0.886** | 0.614 | **59%** | 3% |
| PHerc0257 winning text | 7.2 cm² | **0.833** | 0.545 | **31%** | 4% |
| PHerc1218 winning text | 4.6 cm² | **0.839** | 0.651 | **38%** | 10% |

Here the winning map is taken as the answer. It marks more than the accepted letters, so not all of it is certain ink. Credit for the winning text: Priyank Aranke (PHerc0257, PHerc1218) and The Garden Variety (PHerc1545), surfaces and ink maps CC BY-NC 4.0.

More published text, on PHerc0358 and PHerc0211, is in [the full results](RESULTS.md#more-published-text-read-without-a-sheet).

## Use it

```sh
pip install -r requirements.txt
curl -L -o reader-v3.pth https://huggingface.co/domenicor046/reader-v3/resolve/main/reader-v3.pth
curl -L -o argus-v3.pth https://huggingface.co/ruiconte/argus-v3/resolve/main/argus-v3.pth

python run.py SCAN.zarr ink.zarr --micron 9.362 --umbilicus umbilicus.json   # a scan, no sheet needed
python where_to_trace.py ink.zarr places.csv                                 # where to trace first
python view_sheet.py SHEET ink.zarr ink.tif                                  # the scores along any tifxyz sheet
```

- **The scan can be a folder or a public address.** Only the parts it needs are fetched, and a stopped run picks up where it left off. `--z0`, `--z1` and `--box Y0 Y1 X0 X1` choose a part, and `--top-third` takes the part the 3D Ink Prize judges.
- **It fits on a 10 GB graphics card.** An RTX 3080 reads 1.6 cubes a second in 5 GB of memory. The top third of a large scroll, about 36,000 cubes, takes a little over six hours on that one card.
- **The centre line** helps decide which side is written. [vesuvius-center-lines](https://huggingface.co/datasets/SharpMeow/vesuvius-center-lines) (CC BY-NC 4.0) has lines for many scans, and [CENTRE-LINES.sha256](CENTRE-LINES.sha256) lists the ones we tested. For any other scan, `centre_line.py` estimates one.
- **`--wrong-side`** makes the control above for any scan.

**Read a traced sheet.** This example fetches one published sheet of PHerc1447 and reads 1.9 cm² of it from the public scan. It took 10 minutes on an RTX 3080, download included:

```sh
L=https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/resolve/7e4d918712a8d8642a6fdeee45b80217c1e98317
for c in x y z; do curl -L --create-dirs -o w058/$c.tif $L/w058/tifxyz/$c.tif; done
S=https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr
python read_sheet.py w058 $S out --micron 8.64 --umbilicus centre-1447.json --step 4 --window 624 962 542 1022
```

`out/ink.png` should look like this:

![The published sheet w058 of PHerc1447, read by read_sheet.py](example-w058.png)

[Commands that repeat the tests](RESULTS.md#repeat-the-tests) use public data only.

## What it can't do yet

- **The picture is noisier than a good trace gives.** At a strict setting, 1% false marks, it finds a quarter of the ink in PHerc0814's complete letters. It shows where the writing is, and some letters whole, but not a finished text.
- **Crushed scrolls are still hard.** TriGeoInk3D is clearly better on PHerc0846A.
- **It can't show ink that the two networks can't see.** On one patch from each of six unread scrolls, picked without looking at ink, an earlier version showed no letters.
- **The wrong-side control can't tell ink from a stain on the same side.** A dark patch by itself is not ink.

[All limits, and eight things we tried that did not help](RESULTS.md#limits).

## Credits

- [Reader V3](https://github.com/DomRusso2/reader-v3), Domenico Russo, and [Argus V3](https://huggingface.co/ruiconte/argus-v3), ruiconte. Both MIT, used unchanged.
- Shared tests: DeepakEz (villa #2877), ToukoUrsin and the HercUeNet authors (PHerc0846A), GreenTomato5 (letter labels, MIT), and Yupeng Tang ([vesuvius-3d-ink](https://github.com/yupengtang/vesuvius-3d-ink), MIT), whose choice of letters, centre lines and tables made the comparison possible.
- Other sheet-free readers compared here: [TriGeoInk3D](https://github.com/laoniandisko/trigeo-ink-3d), [ink3d](https://github.com/ToukoUrsin/ink3d), [incrop-3d-ink](https://github.com/Grudgeboy/incrop-3d-ink), [vesuvius-3d-recto-stos](https://github.com/ericnyt/vesuvius-3d-recto-stos). We worked separately from them.
- PHerc1447 sheets and labels: [ink-8um-pherc1447-surfaces](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces). PHerc0358 surface and signs: [PHerc0358-first-letters](https://github.com/l-pommeret/PHerc0358-first-letters). Scans, meshes, PHerc0841 labels and published ink maps: [Vesuvius Challenge open data](https://scrollprize.org/data).

## Licence

Our own code is under the MIT licence ([LICENSE](LICENSE)), copyright 2026 Omri Amarilio.

The pictures here are made from the Vesuvius Challenge scans, so they are under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), like the scans. Reader V3 and Argus V3 are MIT. The PHerc0846B labels ([licence](benchmark/PHerc0846B/HERCUENET-LICENSE.txt)) and the choice of letters in `benchmark/letters.py` ([licence](benchmark/VESUVIUS-3D-INK-LICENSE.txt)) are MIT too, from their authors.
