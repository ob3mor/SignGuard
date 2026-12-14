# SignGuard

Compare a reference signature and a second scan on Windows. A shared-weight convolutional network scores the pair. The desktop app previews normalized ink, supports light and dark themes, keeps a local list of 50 recent scores and exports a PDF review record. The score is an experimental similarity signal. It cannot authenticate an identity or a document.

## Run the project

Extract the entire project. On the original course workstation use `Launch.cmd`. On a new Windows machine run from the project root in PowerShell with Python 3.12 and installed dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Select two authorized, tightly cropped scans with dark ink on light paper. Click **Run comparison**, then **Export PDF**. The application performs inference offline. The history file at `~/.signguard/history.json` contains timestamps, a generic input category, scores and decisions. Images and filenames are excluded. The interface does not check whether the reference is genuine.

See [data preparation](data/README.md) to enable the optional examples.

## Experiment

The [CEDAR signatures](https://www.kaggle.com/datasets/shreelakshmigp/cedardataset) use the same 39/8/8 target writer split as the individual exercises. Grouping is by target identity. Imitator identities are unknown. There are 276 distinct genuine pairs per writer. We sample an equal number of genuine versus imitation pairs for each target. Each pair uses different images. No target writer crosses splits. Many pairs reuse an image within their own split, so they are not independent observations.

Both inputs pass through the same three-block CNN. Absolute differences and elementwise products of two 64-dimensional embeddings give the same result in either order. AdamW trains on 3,072 randomly sampled pairs per epoch for 18 epochs. Validation accuracy selected epoch 4 and a similarity cutoff of 0.66. We used a fixed seed of 42 and the CPU.

| Evaluation | Result |
|---|---:|
| Validation accuracy | 75.54% |
| Test accuracy | 82.84% |
| Genuine pairs above threshold | 1,903 / 2,208 |
| Genuine pairs rejected | 305 / 2,208 |
| Imitation pairs accepted | 453 / 2,208 |
| Imitation pairs rejected | 1,755 / 2,208 |

The demo includes one known false acceptance. Paper texture, cropping, unfamiliar pens and target composition can affect the score. The benchmark has eight test writers and balanced pairs. It does not establish performance on real financial documents.

`python -m src.train` saves a new run under `runs/local`. `python -m unittest discover -s tests -v` checks the UI, symmetric scores, PDF generation, history and saved test results with the cache present. [Metrics](results/metrics.json) · [Pair scores](results/test.csv)
