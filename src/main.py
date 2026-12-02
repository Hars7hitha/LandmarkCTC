import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import argparse
import base64
import html as html_lib
import inspect
import io
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image

from demo import load_models, load_sentences, score_sentences
from demo_utils import draw_skeleton, landmarks_from_frames, read_video, resample
from features import speed_raw

MAX_SEC = 15.0
FONT = cv2.FONT_HERSHEY_SIMPLEX

ABOUT = """
### How it works
1. **Video -> landmarks.** MediaPipe finds 21 points per hand and 7 upper-body points per frame. *No pixels, faces or backgrounds reach the model.*
2. **Landmarks -> 3 feature streams:** hand shape, hand movement, body-relative position (287 numbers per frame).
3. **Transformer + CTC** (about 0.66M parameters per model) reads the whole sentence. Three models trained with different seeds are averaged.
4. **Closed-set decoding:** every one of the 99 known sentences is scored and the most likely ones are shown.

Everything runs **offline on the CPU**. Video never leaves this computer.

### Accessibility features
* **Speech output** (text-to-speech) in the browser, using the voices installed on this computer. Works offline with local voices.
* **Large, high-contrast result card** (adjustable size) to show a hearing conversation partner; result is announced to screen readers.
* **Human in the loop:** only confident results are spoken automatically; otherwise the user chooses among suggestions. The spoken text is editable.
* **Type and speak** tab: type or pick a sentence and have it spoken aloud, independent of recognition.
* Status is always shown with words and symbols, never by colour alone. Controls are labelled and keyboard-operable (standard Gradio controls).
* *Not formally audited for accessibility, and not yet tested with Deaf users.*

### Results on signers the model never saw (single model, closed-set, 6 training signers)
| Held-out signer | Top-1 sentence accuracy |
|---|---|
| S2 | 73.7% |
| S4 | 75.5% |
| S6 | 20.0% (about 30% with tempo calibration) |

3-model ensemble on S2: **74.7% top-1, 84.8% top-3, 88.9% top-5.**

### "Not sure" mode (answer only when the score margin is large)
| Signer | Margin | Clips answered | Accuracy on answered clips |
|---|---|---|---|
| S4 (1 model) | 4.21 | 70% | 88.4% |
| S2 (3 models) | 4.21 | 71.7% | 87.3% |
| S2 (3 models) | 8.89 | 52.5% | 96.2% |
| S6 (1 model, hard signer) | 4.21 | 41.1% | 41.0% |
| S6 (1 model, hard signer) | 8.89 | 14.7% (about 14 clips) | 50.0% |

For an unfamiliar signer the system can still be confidently wrong, so **a prototype like this must not replace an interpreter**.

### Limitations (please read)
* **Closed set:** it can only answer with one of the 99 known sentences. It cannot recognise new ones.
* Only 7 signers in one dataset. Accuracy depends strongly on the signer (about 75% for typical signers, 20-30% for the slowest one).
* **Not real-time:** it answers after you stop signing; landmark extraction on CPU is the bottleneck (see the timing panel).
* Scores are *relative* between the shown sentences, not calibrated probabilities.
* Use a plain background, face the camera, keep both hands and the torso in frame, and sign the full sentence.
"""

# Browser-side text-to-speech (Web Speech API). Uses local system voices; no server, no cloud.
_SPEAK_BODY = """
  const synth = window.speechSynthesis;
  if (!synth) { alert('This browser has no speech synthesis. Please use Chrome or Edge.'); return; }
  if (!text || !String(text).trim()) { return; }
  synth.cancel();
  const u = new SpeechSynthesisUtterance(String(text).trim());
  u.rate = rate; u.lang = lang;
  const voices = synth.getVoices();
  const v = voices.find(x => x.lang === lang) || voices.find(x => x.lang.slice(0, 2) === lang.slice(0, 2));
  if (v) { u.voice = v; }
  synth.speak(u);
"""
SPEAK_JS = "(text, rate, lang) => {" + _SPEAK_BODY + "}"
AUTO_JS = "(text, rate, lang, auto) => { if (!auto) { return; }" + _SPEAK_BODY + "}"


def card(title, body, small, size=56, hc=True):
    """Big result card: high contrast option, adjustable text size, announced to screen readers."""
    bg, fg = ("#000000", "#FFD400") if hc else ("#F4F6F8", "#101418")
    return (f'<div role="status" aria-live="polite" style="background:{bg};color:{fg};border:4px solid {fg};'
            f'border-radius:14px;padding:18px 22px;margin:6px 0">'
            f'<div style="font-size:1.15rem;font-weight:700">{html_lib.escape(title)}</div>'
            f'<div style="font-size:{int(size)}px;font-weight:800;line-height:1.15;margin-top:6px">{html_lib.escape(body)}</div>'
            f'<div style="font-size:1rem;margin-top:8px">{html_lib.escape(small)}</div></div>')


def video_component(label):
    """Gradio 4/5 uses mirror_webcam, Gradio 6 uses webcam_options. Mirroring would swap left and right,
    which the models were not trained for, so we switch it off."""
    params = inspect.signature(gr.Video.__init__).parameters
    kw = {"sources": ["webcam", "upload"], "label": label}
    if "webcam_options" in params and hasattr(gr, "WebcamOptions"):
        kw["webcam_options"] = gr.WebcamOptions(mirror=False)
    elif "mirror_webcam" in params:
        kw["mirror_webcam"] = False
    return gr.Video(**kw)


def side_by_side_gif(frames, raw, height=180, step=2):
    """Animated GIF (as an HTML string): input on the left, landmarks-only skeleton on the right."""
    h0, w0 = frames[0].shape[:2]
    w = int(round(w0 * height / h0))
    imgs = []
    for t in range(0, len(frames), step):
        left = cv2.resize(frames[t], (w, height))
        right = np.zeros((height, w, 3), np.uint8)
        draw_skeleton(right, raw["hands"][t], raw["hand_present"][t], raw["pose"][t], raw["pose_present"][t])
        cv2.putText(left, "input video", (6, 16), FONT, 0.5, (255, 255, 255), 1)
        cv2.putText(right, "what the model sees", (6, 16), FONT, 0.5, (0, 255, 0), 1)
        imgs.append(Image.fromarray(cv2.cvtColor(np.hstack([left, right]), cv2.COLOR_BGR2RGB)))
    buf = io.BytesIO()
    imgs[0].save(buf, format="GIF", save_all=True, append_images=imgs[1:], duration=int(1000 * step / 25), loop=0)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f'<img src="data:image/gif;base64,{b64}" style="width:100%;max-width:820px;border-radius:8px"/>'


def pick_examples(n=6):
    try:
        d = pd.read_csv("data/manifest.csv")
        paths = [p for p in d[d.signer == "S2"].path.tolist() if Path(p).exists()]
        return [[p] for p in paths[:: max(1, len(paths) // n)][:n]]
    except Exception:  # noqa: BLE001
        return []


def build_ui(models, sents, cands, run_names):
    empty_radio = lambda: gr.Radio(choices=[], value=None)

    def analyse(video, speed, thr, size, hc):
        def fail(msg):
            return card("Result", msg, "", size, hc), {}, empty_radio(), "", "", ""

        if video is None:
            return fail("Record or upload a clip first.")
        frames, times = read_video(video)
        if len(frames) < 15:
            return fail("Could not read enough video (need at least about 1 second).")
        keep = [i for i, t in enumerate(times) if t - times[0] <= MAX_SEC]
        frames, times = [frames[i] for i in keep], [times[i] for i in keep]
        clip_s = times[-1] - times[0]

        t0 = time.time()
        rs = resample(frames, times)
        raw = landmarks_from_frames(rs)
        t1 = time.time()
        mraw = speed_raw(raw, speed) if abs(speed - 1.0) > 1e-6 else raw
        nll = score_sentences(models, mraw, cands)
        t2 = time.time()

        order = np.argsort(nll)[:3]
        top = [sents[j] for j in order]
        p = np.exp(-(nll[order] - nll[order[0]]))
        p = p / p.sum()
        label = {sents[j]: float(q) for j, q in zip(order, p)}
        margin = float(nll[order[1]] - nll[order[0]])
        confident = (thr <= 0) or (margin >= thr)
        seen = float((raw["hand_present"].sum(1) > 0).mean())

        if confident:
            big = card("RECOGNISED", top[0], f"Score margin {margin:.1f}.",
                       size, hc)
            radio, say = gr.Radio(choices=top, value=top[0]), top[0]
        else:
            big = card("NOT SURE - please choose below or sign again", "?",
                       f"Best guess: {top[0]} (score margin {margin:.1f} is below {thr:.1f}).", size, hc)
            radio, say = gr.Radio(choices=top, value=None), ""
        if seen < 0.4:
            big += f"<p>Hands were visible in only {100 * seen:.0f}% of frames. Check framing and lighting.</p>"

        n = len(rs)
        timing = (f"| | |\n|---|---|\n| Clip length | {clip_s:.1f} s ({n} frames at 25 fps) |\n"
                  f"| Landmark extraction | {1000 * (t1 - t0) / n:.0f} ms/frame ({t1 - t0:.1f} s total) |\n"
                  f"| {len(models)} model(s) + scoring {len(cands)} sentences | {1000 * (t2 - t1):.0f} ms |\n"
                  f"| Total processing | {t2 - t0:.1f} s ({(t2 - t0) / max(clip_s, 1e-6):.1f}x clip length) |\n"
                  f"| Speed adjustment | {speed:.2f}x |")
        return big, label, radio, say, timing, side_by_side_gif(rs, raw)

    with gr.Blocks(title="Offline ISL Sentence Recogniser") as ui:
        gr.Markdown("# LandmarkCTC\n"
                    "Landmarks only - CPU only - no internet - closed set of "
                    f"**{len(sents)}** sentences. Models: {', '.join(run_names)}")
        with gr.Accordion("Voice and display settings", open=False):
            with gr.Row():
                auto = gr.Checkbox(value=True, label="Speak automatically when the system is confident")
                rate = gr.Slider(0.5, 1.5, value=0.9, step=0.05, label="Speech speed")
                lang = gr.Dropdown(["en-IN", "en-US", "en-GB"], value="en-IN", label="Voice language")
            with gr.Row():
                size = gr.Slider(24, 110, value=56, step=2, label="Result text size (px)")
                hc = gr.Checkbox(value=True, label="High-contrast display")
        with gr.Tabs():
            with gr.Tab("Recognise"):
                with gr.Row():
                    with gr.Column():
                        video = video_component("Record with webcam, or upload a clip")
                        with gr.Accordion("Advanced", open=False):
                            speed = gr.Slider(0.7, 1.8, value=1.0, step=0.05,
                                              label="Speed adjustment (1.0 = off; about 1.3 helped the slowest signer)")
                            thr = gr.Slider(0.0, 20.0, value=4.2, step=0.1,
                                            label="'Not sure' threshold on the score margin (0 = always answer; 4.2 = about 70% of clips)")
                        btn = gr.Button("Recognise", variant="primary")
                        ex = pick_examples()
                        if ex:
                            try:
                                gr.Examples(examples=ex, inputs=[video], label="Example clips (signer S2, never seen in training)")
                            except Exception:  # noqa: BLE001
                                pass
                    with gr.Column():
                        big = gr.HTML(card("Result", "Waiting for a clip...", "", 56, True))
                        choices = gr.Radio(choices=[], label="Choose the correct sentence to hear it", interactive=True)
                        say = gr.Textbox(label="Text to speak)", lines=2)
                        speak_btn = gr.Button("Speak aloud")
                        label = gr.Label(num_top_classes=3, label="Top-3 sentences")
                        timing = gr.Markdown()
                skel = gr.HTML()
                run = btn.click(analyse, [video, speed, thr, size, hc], [big, label, choices, say, timing, skel],
                                api_name="recognise")
                run.then(None, [say, rate, lang, auto], None, js=AUTO_JS)
                speak_btn.click(None, [say, rate, lang], None, js=SPEAK_JS)
                choices.input(lambda v: v or "", choices, say).then(None, [say, rate, lang], None, js=SPEAK_JS)
            with gr.Tab("Type and speak"):
                gr.Markdown("Type anything, or pick one of the known sentences, and have it spoken aloud.")
                typed = gr.Textbox(label="Text to speak", lines=3)
                preset = gr.Dropdown(choices=sents, value=None, label="...or choose a known sentence")
                preset.input(lambda v: v or "", preset, typed)
                gr.Button("Speak aloud", variant="primary").click(None, [typed, rate, lang], None, js=SPEAK_JS)
            with gr.Tab("Known sentences"):
                gr.Markdown("The system can only answer with one of these:\n\n" +
                            "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sents)))
            with gr.Tab("About, results and limits"):
                gr.Markdown(ABOUT)
    return ui


def main():
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs/fin_s0", "runs/fin_s1", "runs/fin_s2"])
    ap.add_argument("--splits", default=None)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(4)
    models = load_models(a.runs)
    sents, cands = load_sentences(models, a.splits or models[0]["args"]["splits"])
    print(f"loaded {len(models)} model(s), {len(sents)} sentences")
    ui = build_ui(models, sents, cands, [Path(r).name for r in a.runs])
    ui.launch(server_name="127.0.0.1", server_port=a.port, inbrowser=not a.no_browser)
    #ui.launch(server_name="0.0.0.0", server_port=a.port, inbrowser=False)

if __name__ == "__main__":
    main()