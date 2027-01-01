# SheetFree: full results, controls and limits

The [front page](README.md) has the pictures and the short version. This page has every number behind them, including the tests where others do better.

- **Fourteen scrolls were tested.** The settings come from three of them, PHerc1447, PHerc0211 and PHerc0841, and were fixed before the others were scored.
- **With a traced sheet** the package is level with the usual way, and slightly ahead on one scroll of three.

## The PHerc0814 slab in detail

We read one whole slab of PHerc0814 with `run.py` and its default settings: 45 mm of the scroll's height, 29,533 cubes, every one that holds papyrus. No sheet was given. It took 1 hour 52 minutes on two machines working in parallel, one of them with an RTX 3080. At its measured speed, that card alone would need a little over five hours.

![The 82 windings of PHerc0814, read before any sheet was traced](slab-strip.png)

*All 82 windings of [GreenTomato5's published strip](https://huggingface.co/datasets/GreenTomato5/herculaneum-strips), 1,183 cm² of papyrus and about six metres long, cut into ten rows. The strip was used only afterwards, to look at the finished scores. Grey: no traced sheet.*

We then scored it on the 110 complete letters labelled on that strip. Each letter's box averages an AUC of 0.872, and 93 of the 110 score above 0.8. The 96 letters in the table below score 0.864 at the surface and 0.870 over nine voxels, exactly as they did when we read only the points around them. At a level that marks 1% of the blank papyrus inside the boxes, the reading finds 25% of the ink in complete letters and 16% of the ink in the 391 partial ones, and marks 1.5% of the whole strip. So it shows where the writing is, and some letters whole, but it isn't a finished text.

Two limits. Most of these ink labels were cut from a published prediction, so the scores partly measure agreement with that prediction. Both ink networks also trained on other parts of this scroll.

![A 60 mm stretch of the strip: published ink prediction above, SheetFree below](slab-close.png)

*The 60 mm stretch with the most complete letters, chosen before we read it. The usual way is given the traced sheet and draws the letters more cleanly. SheetFree finds the same lines without it. Darker means more likely ink; the two readings have different scales.*

**Where to trace first.** Ranking needs no labels and no sheet. `where_to_trace.py` sorts blocks of 1.2 mm by how much strong ink they hold, and we fixed that rule before scoring any letter. The best 10% of blocks hold 51% of the 501 labelled letters but only 18% of the traced papyrus. The best 20% hold 72% of the letters and 33% of the papyrus. So on this scroll a tracer who starts at the top of the list meets letters nearly three times as often as chance.

Labelled letters sit on well-kept papyrus, so a list that only found well-kept papyrus could also do well. We tested that on the middle 18 mm of the slab, which holds 469 of the letters, and wrote the test down first:

| Blocks ranked by | Letters in the best 10% | Traced papyrus in the best 10% | Mean AUC on complete letters |
|---|---|---|---|
| **SheetFree** | **50%** | 17% | **0.869** |
| SheetFree, every sheet read from its wrong side | 24% | 15% | 0.495 |
| Brightness of the scan, no ink reader | 8% | 14% | not scored |

From the wrong side the letters vanish: 0.495 is chance. That list still does somewhat better than chance, so a small part of the lead comes from well-kept papyrus, but most of it comes from the written side. `run.py --wrong-side` repeats the control.

**On a second scroll the lead is smaller.** We then read 18 mm of PHerc0139 the same way, the stretch with the most labelled letters, and again fixed the test before reading. The best 10% of blocks hold 28 of its 93 letters (30%) and 16% of the traced papyrus, so about twice as many as chance. The best 20% hold 54% and 32%. By scan brightness alone the best 10% hold 12% of the letters and 11% of the papyrus. The 86 complete letters inside that stretch average an AUC of 0.849. Read from the wrong side, the best 10% of blocks hold 12% of the letters and 15% of the papyrus, no better than chance, and the same 86 letters average 0.528 (95% range 0.507 to 0.549). None of them scores above 0.8, against 60 from the right side. So on this scroll the lead does not come from well-kept papyrus. Both networks trained on other parts of it.

![A cut through PHerc0814, with the strongest ink in red](slab-cut.png)

*One cut through the scroll, with the strongest scores in red. Solid patches in crushed or frayed areas are often false marks.*

```sh
# umb_PHerc0814.json: the centre line from vesuvius-3d-ink. PHerc0814_batch1_main: unzipped from GreenTomato5's labels (links below).
S=https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr
python run.py $S ink.zarr --micron 9.362 --umbilicus umb_PHerc0814.json --z0 768 --z1 5632
python where_to_trace.py ink.zarr places.csv                 # blocks with the most strong ink first
python view_sheet.py PHerc0814_batch1_main ink.zarr ink.tif  # the scores along any tifxyz sheet
```

**Download the finished slab.** The [release page](../../releases/tag/pherc0814) has the scores at half size (3 GB, in two parts), the full-size reading along the strip, and the ranked places. They are under CC BY-NC 4.0, like the scans. On the 110 letters the half-size scores give the same average, 0.872. To look at them along a sheet, add `--shrink 2` to `view_sheet.py`.

## Against other ways to read without a sheet

Several groups published this kind of reader in December, and we compare on their own tests. The numbers are AUC against labelled ink: 0.5 is chance, 1 is perfect. Each column uses the same points or letters for every row.

| Method | Ink networks | PHerc0841 | PHerc0814, 96 letters | PHerc0139, 63 letters | PHerc1451, 11 letters | PHerc0846A, crushed | PHerc0846B, crushed |
|---|---|---|---|---|---|---|---|
| **SheetFree**, averaged over 9 voxels | Reader V3, Argus V3 | **0.882** | **0.870** | **0.841** | 0.726 | 0.665 | 0.744 |
| **SheetFree**, at the surface | Reader V3, Argus V3 | 0.879 | 0.864 | 0.837 | 0.714 | 0.662 | 0.741 |
| vesuvius-3d-ink | Argus V3 | 0.876 | 0.868 | 0.839 | **0.734** | 0.638 | |
| TriGeoInk3D v3 | ten retrained | 0.875 | | | | **0.715** | |
| ink3d | Reader V3 | 0.791 | | | | 0.565 | |
| vesuvius-3d-recto-stos | Argus V3 | 0.750 | | | | | |
| incrop-3d-ink | Reader V3 | 0.687 | | | | 0.539 | |
| *For comparison: Argus V3, given the traced sheet* | | *0.885* | *0.880* | *0.855* | *0.742* | *0.755* | |

- **How to read it.** On the four intact scrolls SheetFree is level with vesuvius-3d-ink, the strongest of the others there: at the surface the letters differ by −0.003 on PHerc0814 (95% range −0.010 to +0.003), −0.001 on PHerc0139 (−0.010 to +0.008) and −0.020 on PHerc1451 (−0.046 to +0.001). On crushed PHerc0846A it scores a little higher, and TriGeoInk3D is well ahead of both. Bold marks the best score without a sheet in each column. In the first three columns the leads are 0.002 to 0.006, too small to matter, and averaging helps others too: TriGeoInk3D gives 0.878 on PHerc0841 when averaged over three voxels.
- **PHerc0841** is the shared test of [villa #2877](https://github.com/ScrollPrize/villa/pull/2877): 60,213 points on three sheets. **The letters** on PHerc0814, PHerc0139 and PHerc1451 come from [GreenTomato5's labels](https://huggingface.co/datasets/GreenTomato5/herculaneum-strips); Yupeng Tang chose which ones count for his test of vesuvius-3d-ink, and we used the same letters and pixels. On PHerc0814 and PHerc0139 people picked and named the letters, but the ink inside each box was mostly cut from an ink prediction they were shown. So those two columns partly measure agreement with that prediction. The ink on PHerc1451 and PHerc0841 was drawn by hand. **PHerc0846A and PHerc0846B** are crushed scrolls with [HercUeNet](https://github.com/jeff-j-chen/HercUeNet) labels.
- "Averaged over 9 voxels" is the mean of the four voxels on each side of the sheet and the sheet itself. Our pictures and `read_sheet.py` use it. The other groups' rows are at the sheet's surface, as they report them.
- Both networks were trained on parts of PHerc0139 and PHerc0814, so those two are not new scrolls for them, in our rows or in the others'. PHerc0841, PHerc1451, PHerc0846A and PHerc0846B are new to both.
- **Speed.** TriGeoInk3D's page reports 363 seconds for 20 cubes of this size, about 18 seconds each. SheetFree takes 0.65 seconds a cube on an RTX 3080. vesuvius-3d-ink reports 0.5 on part of an RTX PRO 6000. The machines differ, so only the large gap means much.
- The other groups' rows are their published numbers, except TriGeoInk3D on PHerc0841 and PHerc0846A, which we scored ourselves from its released volumes and which match its author's.

## With a traced sheet

`read_sheet.py` takes the same traced sheet as the usual way and averages the usual reading with the 3D one. The two make different mistakes, which is why the mix can help. Same letters as above, mean AUC:

| Reading | PHerc0814, 96 letters | PHerc0139, 63 letters | PHerc1451, 11 letters | PHerc1447, w058 |
|---|---|---|---|---|
| Argus V3, the usual way | 0.880 | 0.855 | 0.742 | 0.916 |
| `read_sheet.py` | 0.889 | 0.857 | 0.741 | 0.921 |
| Difference | +0.009 | +0.002 | 0.000 | +0.005 |
| 95% range | +0.002 to +0.015 | −0.003 to +0.007 | −0.013 to +0.014 | |
| Letters read better | 58 of 96 | 35 of 63 | 4 of 11 | |

So there is a small gain on one of the three scrolls, and the other two are level. With three scrolls tested, one small gain is weak evidence.

**Is it the 3D reading, or just more averaging?** We checked. The usual way with both networks, both turns and five depths does twice the work of ours and has no 3D part. On PHerc0814's letters it reaches 0.881. `read_sheet.py` is still ahead at 0.889, by 0.008 (95% range 0.0003 to 0.015, 63 of 96 letters). So on this scroll the 3D reading adds something, by a small margin. On PHerc0139 the same check gives 0.857 too, so there the 3D reading adds nothing. We did not run it on PHerc1451.

- The mix, 60% usual and 40% 3D, was fixed on five sheets of PHerc0841 and PHerc1447 before any of these letters were read with a sheet. PHerc1447's w058 is one of those five, so only the letter columns are a fair test.
- Argus V3's letter scores are Yupeng Tang's published ones. Our own run of the usual way, with both networks, gives 0.876 on PHerc0814, 0.855 on PHerc0139 and 0.728 on PHerc1451.
- The gain is in telling ink from blank papyrus overall. At a strict cut-off, 3% false marks on the five development sheets, the usual way finds as much ink or slightly more (39.7% against 38.6%).
- One written side for the whole sheet also helps on crushed papyrus: 0.680 on PHerc0846A, against 0.662 when each cube decides for itself, and no change on PHerc0846B.

## A second set of windows, picked where the usual way is at its best

The windows at the top were picked by counting labelled letters. These were picked afterwards, by Argus V3's published scores on the traced sheet, so they show the usual way in its best light:

![Labelled letters, the usual way with a traced sheet, and SheetFree with no sheet, in a second window on three scrolls](sheetfree-second-windows.png)

AUC in each window, all labelled pixels:

| Scroll | First window: usual way, sheet given | First window: SheetFree, no sheet | Second window: usual way, sheet given | Second window: SheetFree, no sheet |
|---|---|---|---|---|
| PHerc0139 | 0.910 | 0.900 | 0.919 | 0.879 |
| PHerc0814 | 0.834 | 0.833 | 0.917 | 0.893 |
| PHerc1451 | 0.804 | 0.798 | 0.841 | 0.814 |

SheetFree finds the same lines without a sheet. Its picture is noisier, and on PHerc0139's second window several letters are harder to make out.

## Controls: the same cubes, read from the wrong side

![Five scrolls read with no sheet, and the same cubes read from the unwritten side](sheetfree-controls.png)

Letters should disappear when the papyrus is read from its unwritten side, and they do. But the control is not always blank. On this PHerc1447 patch it fills with dark blotches, and Reader V3 alone does the same there. So the written side matters, and a dark patch by itself is not ink.

## More on the prize-winning text

- **PHerc0257's winning text** lies inside the third of the scan that the 3D Ink Prize judges (the thin line in the picture marks where it begins). Α, Λ and Η are clear, and parts of the letters after them.
- **PHerc1218 is the weakest of the three.** Parts of its letters show, but nobody could read the words from our picture alone.
- The winning maps were made with another network, Studio, alone or averaged with Reader V3 (PHerc1545).

## More published text, read without a sheet

**Published letters of PHerc0358.** The [finders](https://github.com/l-pommeret/PHerc0358-first-letters) released their traced surface and twelve boxed signs. Eleven of the twelve match with no sheet given (AUC 0.953, against 0.588 from the wrong side). The miss, sign 6, is a Μ on a fold, where the wrong face was read.

![PHerc0358: the published ink picture, SheetFree with no sheet, and the control](pherc0358-letters.png)

**PHerc0306B, PHerc0343 and PHerc0211.** With no sheet it agrees with the published ink maps: AUC 0.983, 0.961 and 0.961, against 0.470, 0.677 and 0.546 from the wrong side. The PHerc0211 control still has several dark blotches, but they do not follow the letters.

![PHerc0306B and PHerc0343: published ink map, SheetFree, and the control](published-text.png)

![PHerc0211: the published ink map, SheetFree, and the control](pherc0211-lines.png)

The published maps of these four come from Reader V3, which is also half of our pair. So they show that the method works without a sheet; they are not separate proof of ink.

## How it works

1. **Cut.** The scan is read in cubes of 256 voxels, 128 apart, so every voxel is covered several times.
2. **Find the sheets.** Inside a cube, the direction of the papyrus layers is measured from the scan itself, and a smooth field is fitted that follows them. No trace, segmentation network or neighbouring cube is used.
3. **Choose the written side.** The fibres and the scroll's centre line vote.
4. **Read.** Slabs of 17 layers are cut parallel to the sheets at every depth and scored by the two networks, one in one direction and one turned by 180°. Using both costs no extra time.
5. **Put back.** Every slab's scores return to their place in 3D, and overlapping cubes are averaged.

`read_sheet.py` does the same for only the cubes that a traced sheet touches. All those cubes vote together on the written side, because a sheet has only one. The usual reading along the trace is then averaged in, 60 to 40. These weights, and the choice of the two networks, were set on five sheets of PHerc0841 and PHerc1447, so the PHerc0841 column above is not fully independent of them. The other columns are.

## Limits

- **Crushed scrolls are still hard.** On PHerc0846A some tiles score below chance, and TriGeoInk3D is clearly better there.
- **It cannot show ink that the two networks cannot see.** On one patch from each of six unread scrolls, picked without looking at ink, an earlier version showed no letters.
- The wrong-side control shows whether a mark sits on one side of a sheet. It cannot tell ink from a stain that sits on the same side.
- Without a sheet each cube picks its written side alone. Where the centre line is wrong and the fibres are unclear, it can pick the wrong one.
- Without a sheet the picture is noisier than the usual way on PHerc0814, PHerc0139 and PHerc1451, even where the letters can be read.
- On an NVIDIA card two repeat runs agree on 99.87% of voxels.

## Tried without success

- **Reader V5 inside this method.** It scored lower than Reader V3 on PHerc0841 (0.81 against 0.85), ran 2.5 to 3 times slower, and its weights are non-commercial.
- **More networks.** We tried mixes of up to eight open ones, among them TriGeoInk3D's four retrained readers. On half of PHerc1447's w058 the best mix gained 0.002 (0.912 against 0.911). A third network added 0.0025 on four development sheets. The networks themselves set the limit here, not the 3D method around them.
- **More cubes.** A second grid of cubes between the first doubles the time and changed nothing (0.755 on w060 either way).
- **Retraining Reader V3** on 20,240 windows cut the way this method cuts them. On w058 it scored lower, 0.888 to 0.907 against 0.910.
- **Following curved sheets more closely** inside each cube. It came nearer to perfect layers but found no more ink.
- **Sharpening the scan first.** It gained 0.004 on five development sheets, then lost 0.004 on PHerc0846B.
- **Choosing the face with the stronger ink**, or averaging both. Both helped PHerc0846A and hurt PHerc0846B more.
- **Reading a trace that wanders off its sheet.** We expected 3D reading to win here. It doesn't: a flat reader tried at 17 depths does as well or better.

## Repeat the tests

Everything needed is public, and each test reads only the parts of the scan it needs.

**Letters of PHerc0814, PHerc0139 and PHerc1451.** Take the scroll's `..._tifxyz_labels.zip` from [GreenTomato5's label set](https://huggingface.co/datasets/GreenTomato5/herculaneum-strips), and its centre line and `results_letters.json` from [vesuvius-3d-ink](https://github.com/yupengtang/vesuvius-3d-ink). `--sheet` adds the readings with the traced sheet:

```sh
python benchmark/letters.py PHerc0814_batch1_main_tifxyz_labels.zip PHerc0814 out-0814 \
  --umbilicus umb_PHerc0814.json --theirs results_letters.json --sheet
```

**PHerc0846B.** The twelve tiles are included ([HercUeNet](https://github.com/jeff-j-chen/HercUeNet) labels, MIT). It takes a few minutes:

```sh
curl -L -o umbilicus-0846B.json https://huggingface.co/datasets/SharpMeow/vesuvius-center-lines/resolve/main/lines/PHerc0846B/PHerc0846B_20250804142305_finder-v2_umbilicus.json
S=https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr
python benchmark/points.py benchmark/PHerc0846B/*.npz --scan $S --umbilicus umbilicus-0846B.json
```

The same script reads ToukoUrsin's PHerc0846A point files from [ink3d](https://github.com/ToukoUrsin/ink3d). Our scores letter by letter are in [evidence](evidence).

**PHerc1447, the whole-volume way.** This fetches one published sheet with its labels, reads its part of the scan with `run.py`, and scores it:

```sh
L=https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/resolve/7e4d918712a8d8642a6fdeee45b80217c1e98317
for f in tifxyz/x.tif tifxyz/y.tif tifxyz/z.tif labels/inklabels.png labels/mask.png; do
  curl -L --create-dirs -o ink-8um-pherc1447-surfaces/w058/$f $L/w058/$f
done
S=https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr
python prepare.py ink-8um-pherc1447-surfaces/w058 centre-1447.json surface.npz
python run.py $S w058.zarr --micron 8.64 --umbilicus centre-1447.json --z0 12676 --z1 14071 --box 2262 3057 3166 5179
python sample_sheet.py surface.npz w058.zarr sampled.npy
python score.py surface.npz sampled.npy
```

The last line should give an AUC of 0.913 at depth 0. It took 14 minutes in our run, download included.
