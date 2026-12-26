"""CEDAR image preparation. Labels and target IDs come only from filenames."""
import argparse
import hashlib
from io import BytesIO
from pathlib import Path
import re
import shutil
import urllib.request
import zipfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/cedar.zip"
CACHE = ROOT / "data/cedar-48x96.npz"
URL = "https://www.kaggle.com/api/v1/datasets/download/shreelakshmigp/cedardataset"
PATTERN = re.compile(r"(original|forgeries)_(\d+)_(\d+)\.png", re.I)


def split_ids():
    """Each of 55 target writers belongs to one partition only."""
    ids = np.random.default_rng(42).permutation(np.arange(1, 56))
    return dict(zip(("train", "validation", "test"),
                    [sorted(p.tolist()) for p in np.split(ids, [39, 47])]))


def download():
    temp = ARCHIVE.with_suffix(".part")
    request = urllib.request.Request(URL, headers={"User-Agent": "SignGuard/1.0"})
    with urllib.request.urlopen(request, timeout=180) as src, temp.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    if not zipfile.is_zipfile(temp):
        raise ValueError("Kaggle did not return a ZIP. See data/README.md for manual download.")
    temp.replace(ARCHIVE)


def preprocess(raw):
    """Remove the paper background, crop to the ink, preserve aspect ratio."""
    with Image.open(BytesIO(raw)) as image:
        if image.has_transparency_data:
            # Transparent pixels are paper, not black ink.
            image = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
        gray = np.asarray(image.convert("L"))
    ink = 255 - gray
    ys, xs = np.where(ink > 64)
    if len(xs) < 20:
        raise ValueError("Unreadable scan")
    if len(xs) > ink.size * .5:
        raise ValueError("Use dark ink on light paper.")
    ink = ink[ys.min():ys.max()+1, xs.min():xs.max()+1]
    ink = np.where(ink >= 36, ink, 0)
    scale = max(float(np.percentile(ink[ink > 0], 95)), 1)
    scaled = np.clip(ink * (255. / scale), 0, 255).astype("uint8")
    patch = Image.fromarray(scaled)
    patch.thumbnail((92, 44), Image.Resampling.LANCZOS)
    frame = Image.new("L", (96, 48))
    frame.paste(patch, ((96 - patch.width) // 2, (48 - patch.height) // 2))
    return np.array(frame)


def prepare(path=ARCHIVE):
    records = {}
    with zipfile.ZipFile(path) as archive:
        for file in archive.namelist():
            match = PATTERN.fullmatch(Path(file).name)
            if not match:
                continue
            kind, person, number = match.groups()
            key = (int(person), int(kind.lower() == "forgeries"), int(number))
            if key in records:
                raise ValueError(f"Repeated sample ID {key}")
            records[key] = file
        expected = [(w, y, n) for w in range(1, 56) for y in (0, 1) for n in range(1, 25)]
        if set(records) != set(expected):
            raise ValueError(f"Expected 2640 CEDAR scans. Found {len(records)} unique IDs.")
        images, hashes = [], []
        for key in expected:
            raw = archive.read(records[key])
            images.append(preprocess(raw))
            hashes.append(hashlib.sha256(raw).hexdigest())
    digest = hashlib.sha256("".join(hashes).encode()).hexdigest()
    expected_digest = ROOT / "data/images.sha256"
    if expected_digest.exists() and digest != expected_digest.read_text().strip():
        raise ValueError("Image contents differ from the recorded dataset.")
    writer, labels, sample = np.array(expected).T
    np.savez_compressed(CACHE, images=np.stack(images), writer=writer, labels=labels,
                        sample=sample, digest=digest)
    print(f"{len(images)} images, {len(set(hashes))} distinct PNG files. Digest {digest}")


def load():
    if not CACHE.exists():
        if not ARCHIVE.exists():
            raise FileNotFoundError("Run python -m src.data --download first. See data/README.md")
        prepare()
    with np.load(CACHE, allow_pickle=False) as data:
        images, y, writer, sample = (data[k] for k in ("images", "labels", "writer", "sample"))
        if str(data["digest"]) != (ROOT / "data/images.sha256").read_text().strip():
            raise ValueError("Unexpected dataset cache")
    parts = {name: np.flatnonzero(np.isin(writer, people)) for name, people in split_ids().items()}
    # Four training pairs become identical after normalization. Keep one per pair.
    train = parts["train"]
    _, first = np.unique(images[train].reshape(len(train), -1), axis=0, return_index=True)
    parts["train"] = train[np.sort(first)]
    return images, y, writer, sample, parts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    if args.download and not args.archive.exists():
        download()
    prepare(args.archive)
