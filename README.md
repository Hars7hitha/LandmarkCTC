# LandmarkCTC

Offline Indian Sign Language (ISL) sentence-recognition prototype using MediaPipe landmarks and a CTC model. The default demo uses three small pretrained checkpoints and runs locally.

> This is a research prototype, not a substitute for a qualified interpreter. It recognizes only a fixed set of sentences and performance varies substantially between signers. Do not rely on it for important communication.

## Run the demo

Use Python 3.10–3.12. From the repository root, create and activate a virtual environment, then install dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Start the local Gradio app:

```powershell
python src\main.py
```

By default, the app loads `runs/fin_s0`, `runs/fin_s1`, and `runs/fin_s2`, and uses `data/splits.csv` for its known sentence list. Open the local URL printed by Gradio. Use a plain background, face the camera, keep both hands and the torso in frame, and sign a complete sentence. Video is processed locally.

The included checkpoints are small pretrained model files. Raw recordings and cached landmarks are intentionally not included; obtain the source corpus through its authorized distribution channel and follow its terms before using or sharing it.

## Train from an authorized dataset copy

The scripts expect a manifest whose `path` column points to each local recording and whose `text` and `signer` columns are correct. Example workflow:

```powershell
python src\make_manifest.py data\raw\YOUR_CORPUS --text-from parent
# Review data\manifest.csv and correct text/signer labels if needed.
python src\extract_landmarks.py --manifest data\manifest.csv --out data\landmarks
python src\make_splits.py --manifest data\manifest_npz.csv --lm-dir data\landmarks
python src\train.py --name my_run
```

Landmark extraction and training can take a long time. The generated recordings, landmark cache, and experiment outputs are ignored by Git; do not commit them by default.

## What is in this repository

- `src/`: app, model, preprocessing, training, and evaluation scripts.
- `data/splits.csv`, `data/vocab.json`: small metadata files used by the included demo and training scripts.
- `runs/fin_s0`, `runs/fin_s1`, `runs/fin_s2`: checkpoints loaded by the default demo.

`data/raw/`, `data/landmarks/`, other `runs/` outputs, local environments, and generated visualizations/results are excluded. The checkpoint files were trained on a third-party corpus; share or reuse them only where the corpus and model terms permit.
