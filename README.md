# SignGuard

SignGuard compares a reference signature with a second scan on a Windows desktop. It shows the ink the model sees, calculates a similarity score and exports a PDF for review. The trained model runs locally on a CPU. You can compare your own scans without downloading a dataset or training anything.

[Data preparation](data/README.md) · [Experiment results](results/metrics.json) · [All test scores](results/test.csv)

> **How to read the score**
>
> An imitation in the demo scores **91.8%**, well above the **66%** threshold. A score measures visual similarity. It cannot establish who signed a document.

## Run on Windows

Use 64-bit Python 3.12. Download and extract the complete repository, then open PowerShell in the folder containing `app.py`. Run these commands once to create a local environment and install the CPU dependencies.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\Launch.cmd
```

After setup, double-click **Launch.cmd** to reopen the app.

1. Choose a reference and a candidate scan in PNG, JPEG or BMP format. Use images you have permission to process, with dark ink on light paper.
2. Inspect both previews. Check for cut-off strokes, stamps or stray marks before selecting **Run comparison**.
3. Read the score and threshold together. Select **Export PDF** to save a record of the current comparison. Changing either input clears the previous result.

The app keeps the last 50 scores in `%USERPROFILE%\.signguard\history.json`. History and reports contain the time, input category, score and decision. Both exclude the signature images, input filenames and paths.

## Try the three examples

The examples use the same reference from CEDAR writer 02. If the example menu is disabled, close the app, follow the [dataset instructions](data/README.md) and reopen it. The processed cache stays local.

| Example | Score | Interpretation |
|---|---:|---|
| Two genuine samples | 98.7% | Correct acceptance |
| Genuine and imitation | 12.8% | Correct rejection |
| False acceptance example | 91.8% | An imitation crosses the threshold |

## How the comparison works

1. **Prepare the ink.** [Image processing](src/data.py) removes the light background, crops to the strokes, adjusts contrast and centers the result on a 96 × 48 canvas.
2. **Encode both scans.** A [shared convolutional network](src/model.py) produces 64 features per image. Absolute differences and elementwise products make the comparison symmetric. Swapping the scans preserves the score.
3. **Select a threshold.** The [training script](src/train.py) samples 3,072 pairs per epoch for 18 epochs. Validation accuracy peaked at **75.54%** in epoch 4 with a threshold of **0.66**. The desktop app loads the [saved weights](results/model.pt) and this threshold.

## Evaluation on unseen writers

We split 55 target writers into 39 for training, eight for validation and eight for testing. Each test writer contributed 276 genuine pairs and 276 genuine–imitation pairs. At the fixed threshold, **3,658 of 4,416** comparisons were correct (**82.84% accuracy**).

| Actual pair | Score ≥ 0.66 | Score < 0.66 | Error rate |
|---|---:|---:|---:|
| Two genuine scans | 1,903 | 305 | 13.81% false rejection |
| Genuine and imitation | 453 | 1,755 | 20.52% false acceptance |

The test pairs reuse scans, and the identities of the imitators are unknown. These figures describe a balanced experiment with eight target writers. Performance can change with different writers, pens, backgrounds or cropping.

## Verify the results

Run the tests from the repository root. The local scan, history, image processing and PDF checks work without CEDAR. The two dataset checks require the processed cache.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

To reproduce the experiment separately after [preparing CEDAR](data/README.md), run `.\.venv\Scripts\python.exe -m src.train`. New weights, metrics and scores go to `runs/local/`. The app continues to use the files in `results/`.
