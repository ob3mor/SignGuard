![SignGuard — Offline signature comparison](assets/cover.svg)

<p align="center">
  <a href="#run-on-windows"><b>Quick start</b></a> &nbsp; · &nbsp;
  <a href="#screen-by-screen"><b>Screenshots</b></a> &nbsp; · &nbsp;
  <a href="#how-it-works"><b>Model</b></a> &nbsp; · &nbsp;
  <a href="#test-results"><b>Results</b></a> &nbsp; · &nbsp;
  <a href="data/README.md"><b>Dataset</b></a>
</p>

**SignGuard** compares two signature scans on a Windows desktop. Inspect the normalized ink, swap in a different candidate and export a one-page PDF. The included model runs offline on a CPU.

<p align="center">
  <img src="assets/gallery/walkthrough.gif" width="820" alt="SignGuard demo selecting two scans, running two comparisons and switching to light mode">
</p>

The demo holds the reference fixed. The first candidate scores **99.5%** and the second scores **49.4%**. Both results come from the app using illustrated strokes and a separate demo history.

> [!IMPORTANT]
> A high score cannot establish who signed a document. In one CEDAR example, an imitation scores **91.8%** and passes the **66%** threshold. Always review the original evidence.

## Run on Windows

Use 64-bit Python 3.12. Extract the repository and open PowerShell in the folder containing `app.py`. Install the dependencies once.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\Launch.cmd
```

Double-click **Launch.cmd** on later visits. You can compare your own scans immediately. To enable the three CEDAR examples, follow the [data preparation guide](data/README.md) and reopen the app.

## Screen by screen

Select any screenshot for a full-size view.

| 01 &nbsp; Start a comparison | 02 &nbsp; Choose the reference |
|:---|:---|
| [![Empty comparison workspace](assets/gallery/start.png)](assets/gallery/start.png) | [![One reference image with the second slot empty](assets/gallery/reference.png)](assets/gallery/reference.png) |
| Choose two authorized PNG, JPEG or BMP scans. | Check that the preview keeps the complete stroke. |

| 03 &nbsp; Inspect the ink | 04 &nbsp; Run the comparison |
|:---|:---|
| [![Normalized ink previews side by side](assets/gallery/preview.png)](assets/gallery/preview.png) | [![First candidate above threshold at 99.5%](assets/gallery/first-result.png)](assets/gallery/first-result.png) |
| Check both crops for cut-off strokes or background marks. | The app compares the score with the fixed threshold. |

| 05 &nbsp; Change the candidate | 06 &nbsp; Review recent scores |
|:---|:---|
| [![Second candidate below threshold at 49.4%](assets/gallery/second-result.png)](assets/gallery/second-result.png) | [![Light theme showing two recent comparisons](assets/gallery/light.png)](assets/gallery/light.png) |
| Replacing an image clears the result until you run again. | Switch themes without losing the current comparison. |

### Export a record

<table>
<tr>
<td width="36%" valign="top">
<a href="assets/gallery/report.png"><img src="assets/gallery/report.png" alt="One-page PDF for the second comparison showing a 49.40% score"></a>
</td>
<td valign="top">
<p><b>Export PDF</b> saves the current score, threshold, decision, input category and comparison time.</p>
<p>In this example the second candidate scored <b>49.40%</b>. The PDF labels it <b>Below threshold</b> and explains how to interpret the result.</p>
<p><b>Local history</b> stores up to 50 comparisons in <code>%USERPROFILE%\.signguard\history.json</code>. Both the history and PDF exclude signature images, filenames and input paths.</p>
</td>
</tr>
</table>

## How it works

| Stage | What happens |
|---|---|
| [Prepare](src/data.py) | Remove the light background, crop to the strokes and center each scan on a 96 × 48 canvas while preserving its proportions. |
| [Encode](src/model.py) | Pass both scans through the same three convolutional blocks to produce 64 features per scan. |
| [Compare](src/model.py) | Combine absolute differences and elementwise products. Swapping the two scans preserves the score. |
| [Choose the threshold](src/train.py) | Sample 3,072 pairs per epoch for 18 epochs. Validation accuracy peaked at **75.54%** in epoch 4 with a threshold of **0.66**. |

## Test results

The [saved model](results/model.pt) classified **3,658 of 4,416 pairs correctly (82.84%)**. The CEDAR split assigns 39 target writers to training, eight to validation and eight to testing. No target writer appears in more than one split.

| Actual pair | Score ≥ 0.66 | Score < 0.66 | Error rate |
|---|---:|---:|---:|
| Two genuine scans | 1,903 | 305 | 13.81% false rejection |
| Genuine and imitation | 453 | 1,755 | 20.52% false acceptance |

Each test writer contributes 276 genuine pairs and 276 genuine–imitation pairs. Pairs reuse scans, and the identities of the imitators are unknown. These results describe a balanced test with eight target writers. Different pens, backgrounds and cropping can change the score.

[Metrics and writer split](results/metrics.json) · [All 4,416 test scores](results/test.csv)

<details>
<summary><b>Try the three CEDAR examples</b></summary>

All three use the same reference from writer 02. They are separate from the illustrated demo above.

| Example | Score | Interpretation |
|---|---:|---|
| Two genuine samples | 98.7% | Correct acceptance |
| Genuine and imitation | 12.8% | Correct rejection |
| False acceptance example | 91.8% | An imitation crosses the threshold |

</details>

<details>
<summary><b>Run the tests and reproduce the experiment</b></summary>

Run the [test suite](tests/test_app.py) from the repository root. Five tests work without CEDAR. The example and full evaluation tests require the [processed dataset](data/README.md).

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

To train a separate model after preparing CEDAR, run `.\.venv\Scripts\python.exe -m src.train`. New weights, metrics and scores go to `runs/local/`. The desktop app continues to use the files in `results/`.

</details>
