"""Step 1: build manifest.csv  (one row per sample: path, text, signer).

A "sample" is either a video file, or a folder that directly contains image frames.

Usage examples:
    # sentence text = name of the parent folder, signer parsed from file name
    python src/make_manifest.py data/raw/ISL_CSLRT_Corpus --text-from parent

    # sentence text = file name (without trailing number), signer via regex
    python src/make_manifest.py data/raw/... --text-from stem --signer-regex "signer(\\d+)"

IMPORTANT: open manifest.csv afterwards and eyeball it. If text or signer look
wrong, fix them in Excel / a script. Everything downstream just reads this file.
"""
import argparse
import re
from pathlib import Path

import pandas as pd

VID_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpg", ".mpeg", ".m4v"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def clean_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[_\-\.]+", " ", s)
    s = re.sub(r"[^a-z0-9 ?']", " ", s)
    s = s.replace("?", " ")
    return re.sub(r"\s+", " ", s).strip()


def find_samples(root: Path):
    vids = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in VID_EXT]
    if vids:
        return sorted(vids), "video"
    frame_dirs = sorted({p.parent for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT})
    return frame_dirs, "frames"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="data/manifest.csv")
    ap.add_argument("--text-from", choices=["parent", "stem"], default="parent",
                    help="parent: sentence = parent folder name; stem: sentence = file/folder name")
    ap.add_argument("--signer-regex", default=None,
                    help="regex applied to the path string; group(1) = signer id")
    a = ap.parse_args()

    root = Path(a.root)
    samples, kind = find_samples(root)
    print(f"Found {len(samples)} samples of type '{kind}'")
    if not samples:
        raise SystemExit("No videos or frame folders found. Run inspect_dataset.py first.")

    rows = []
    for p in samples:
        rel = p.relative_to(root)
        if a.text_from == "parent":
            # video: sentence = folder the video sits in
            # frames: sentence = the folder that holds the frames
            raw = p.parent.name if kind == "video" else p.name
        else:
            raw = re.sub(r"[_\- ]*\d+$", "", p.stem if kind == "video" else p.name)
        signer = "S0"
        if a.signer_regex:
            m = re.search(a.signer_regex, str(rel), flags=re.IGNORECASE)
            if m:
                signer = f"S{m.group(1)}"
        text = clean_text(raw)
        # sentence folders also contain single-word clips (e.g. 'free (2).MP4').
        # Full sentence = name (minus '(n)') equals the sentence, or raw camera file MVI_xxxx.
        stem = p.stem if kind == "video" else p.name
        stem_clean = clean_text(re.sub(r"\s*\(\d+\)\s*$", "", stem))
        is_sentence = (kind == "frames") or stem_clean == text or stem.upper().startswith("MVI_")
        rows.append({"path": str(p), "rel": str(rel), "text": text, "signer": signer,
                     "kind": kind, "stem": stem, "is_sentence": bool(is_sentence)})

    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)

    print(f"\nSaved {a.out}")
    print(f"Distinct sentences: {df['text'].nunique()}")
    print(f"Distinct signers  : {df['signer'].nunique()} -> {sorted(df['signer'].unique())}")
    print("\nFirst rows:")
    print(df[["rel", "text", "signer"]].head(8).to_string(index=False))
       
    n_s = int(df["is_sentence"].sum())
    print(f"\nLooks like full sentences: {n_s} | looks like single-word clips: {len(df) - n_s}")
    per = df[df["is_sentence"]].groupby("text").size()
    print(f"Full-sentence videos per sentence: min {per.min()}, median {int(per.median())}, max {per.max()}")
    missing = sorted(set(df["text"]) - set(per.index))
    if missing:
        print(f"[!] No full-sentence video found for {len(missing)} sentences, e.g. {missing[:3]}")
    
    if df["signer"].nunique() == 1:
        print("\n[!] Only one signer detected. Check file names and pass --signer-regex, "
              "or edit the 'signer' column by hand.")


if __name__ == "__main__":
    main()
