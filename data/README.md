# CEDAR offline signatures

This project uses the [CEDAR signature collection on Kaggle](https://www.kaggle.com/datasets/shreelakshmigp/cedardataset). The University at Buffalo researchers describe the data collection in [Offline Signature Verification](https://cedar.buffalo.edu/~srihari/papers/IJPRAI2004.pdf). Refer to the provider for use terms.

From the repository root, run `python -m src.data --download`. If Kaggle needs a browser session or a transfer is interrupted, download the ZIP from the link above and run `python -m src.data --archive "path/to/cedar.zip"`. The local course package already includes the processed cache. Git ignores the ZIP, cache and temporary downloads.

Each target writer has 24 genuine images (0) and 24 skilled imitations (1). The index in a forgery filename identifies the target, not necessarily the person imitating the signature. Writer grouping therefore controls for target overlap. The identities of the imitators are unavailable.

The loader reads PNG bytes without extracting unrelated archive contents. It verifies every expected sample ID, then hashes the ordered list of individual PNG hashes. The expected digest is stored in `images.sha256`. Archive metadata and compression do not matter.

Each scan becomes a grayscale ink image. We remove light background noise, crop to the ink bounding box, cap intensity at the 95th percentile of remaining ink and fit inside a 92 by 44 box centered on a 96 by 48 background. We divide by 255 when loading the tensor. No normalization statistics are estimated from other writers.

The shuffle uses NumPy seed 42. The training set contains 39 target writers and the validation and test sets contain eight each. All 2,640 original PNGs have unique hashes. Four pairs of forgeries in training become identical after processing. Retaining one per pair gives 1,868 training inputs (936 genuine and 932 forged). Validation and test each have 384 distinct inputs, evenly split. The exact writer IDs are recorded in `results/metrics.json`.
