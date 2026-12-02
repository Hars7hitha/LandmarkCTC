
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
CONFIDENCE_THRESHOLD = 4.2
FONT = cv2.FONT_HERSHEY_SIMPLEX


# --------------------------------------------------
# SPEECH OUTPUT
# --------------------------------------------------

SPEAK_JS = """
(text) => {
    const synth = window.speechSynthesis;

    if (!synth || !text || !String(text).trim()) {
        return;
    }

    synth.cancel();

    const utterance = new SpeechSynthesisUtterance(String(text).trim());
    utterance.lang = "en-IN";
    utterance.rate = 0.9;

    const voices = synth.getVoices();

    const voice = voices.find(v => v.lang === "en-IN")
        || voices.find(v => v.lang.startsWith("en"));

    if (voice) {
        utterance.voice = voice;
    }

    synth.speak(utterance);
}
"""

AUTO_JS = """
(text, auto) => {
    if (!auto) return;

    const synth = window.speechSynthesis;

    if (!synth || !text || !String(text).trim()) return;

    synth.cancel();

    const utterance = new SpeechSynthesisUtterance(String(text).trim());
    utterance.lang = "en-IN";
    utterance.rate = 0.9;

    const voices = synth.getVoices();

    const voice = voices.find(v => v.lang === "en-IN")
        || voices.find(v => v.lang.startsWith("en"));

    if (voice) {
        utterance.voice = voice;
    }

    synth.speak(utterance);
}
"""


# --------------------------------------------------
# RESULT CARD
# --------------------------------------------------

def card(title, body, small=""):

    return f"""
    <div role="status" aria-live="polite" style="
        background: #FFFFFF;
        border: 1px solid #DCE5DA;
        border-left: 5px solid #66866B;
        border-radius: 5px;
        padding: 20px;
        margin: 5px 0;
        color: #263D2B;
    ">

        <div style="
            font-size: 13px;
            font-weight: 600;
            letter-spacing: 1px;
            color: #708473;
            margin-bottom: 12px;
        ">
            {html_lib.escape(title)}
        </div>

        <div style="
    font-size: 28px;
    font-weight: 650;
    line-height: 1.4;
    overflow-wrap: anywhere;
    color: #263D2B !important;
">
            {html_lib.escape(body)}
        </div>

        <div style="
            font-size: 13px;
            color: #718071;
            margin-top: 10px;
        ">
            {html_lib.escape(small)}
        </div>

    </div>
    """


# --------------------------------------------------
# VIDEO INPUT
# --------------------------------------------------

def video_component(label):

    params = inspect.signature(gr.Video.__init__).parameters

    kw = {
        "sources": ["webcam", "upload"],
        "label": label
    }

    if "webcam_options" in params and hasattr(gr, "WebcamOptions"):

        kw["webcam_options"] = gr.WebcamOptions(mirror=False)

    elif "mirror_webcam" in params:

        kw["mirror_webcam"] = False

    return gr.Video(**kw)


# --------------------------------------------------
# LANDMARK VISUALISATION
# --------------------------------------------------

def side_by_side_gif(frames, raw, height=180, step=2):

    h0, w0 = frames[0].shape[:2]

    w = int(round(w0 * height / h0))

    imgs = []

    for t in range(0, len(frames), step):

        left = cv2.resize(frames[t], (w, height))

        right = np.zeros((height, w, 3), np.uint8)

        draw_skeleton(
            right,
            raw["hands"][t],
            raw["hand_present"][t],
            raw["pose"][t],
            raw["pose_present"][t]
        )

        cv2.putText(
            left,
            "Input video",
            (6, 16),
            FONT,
            0.5,
            (255, 255, 255),
            1
        )

        cv2.putText(
            right,
            "Extracted landmarks",
            (6, 16),
            FONT,
            0.5,
            (0, 255, 0),
            1
        )

        combined = np.hstack([left, right])

        imgs.append(
            Image.fromarray(
                cv2.cvtColor(combined, cv2.COLOR_BGR2RGB)
            )
        )

    buf = io.BytesIO()

    imgs[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=imgs[1:],
        duration=int(1000 * step / 25),
        loop=0
    )

    b64 = base64.b64encode(buf.getvalue()).decode()

    return (
        '<img src="data:image/gif;base64,'
        + b64
        + '" style="width:100%;max-width:820px;border-radius:4px"/>'
    )


# --------------------------------------------------
# EXAMPLE VIDEO CLIPS
# --------------------------------------------------

def pick_examples(n=6):

    try:

        d = pd.read_csv("data/manifest.csv")

        paths = [
            p for p in d[d.signer == "S2"].path.tolist()
            if Path(p).exists()
        ]

        return [
            [p] for p in paths[::max(1, len(paths) // n)][:n]
        ]

    except Exception:
        return []


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------


def build_ui(models, sents, cands, run_names):

    def analyse(video, auto):
        if video is None:
            return card("RESULT", "Please record or upload a video."), {}, gr.Radio(choices=[]), "", "", ""

        frames, times = read_video(video)

        if len(frames) < 15:
            return card("RESULT", "Please provide at least 1 second of video."), {}, gr.Radio(choices=[]), "", "", ""

        keep = [i for i, t in enumerate(times) if t - times[0] <= MAX_SEC]
        frames = [frames[i] for i in keep]
        times = [times[i] for i in keep]

        t0 = time.time()
        rs = resample(frames, times)
        raw = landmarks_from_frames(rs)
        t1 = time.time()

        nll = score_sentences(models, raw, cands)
        t2 = time.time()

        order = np.argsort(nll)[:3]
        top = [sents[j] for j in order]
        p = np.exp(-(nll[order] - nll[order[0]]))
        p /= p.sum()

        label = {sents[j]: float(q) for j, q in zip(order, p)}
        margin = float(nll[order[1]] - nll[order[0]])
        confident = margin >= CONFIDENCE_THRESHOLD

        if confident:
            result = card("RECOGNISED SENTENCE", top[0], f"Score margin: {margin:.2f}")
            radio = gr.Radio(choices=top, value=top[0])
            say = top[0]
        else:
            result = card("NOT SURE", "Please choose a sentence", f"Best guess: {top[0]}")
            radio = gr.Radio(choices=top, value=None)
            say = ""

        timing = f"""
        | Processing step | Time |
        |---|---:|
        | Clip length | {times[-1] - times[0]:.1f} seconds |
        | Frames processed | {len(rs)} |
        | Landmark extraction | {t1-t0:.2f} seconds |
        | Model inference | {t2-t1:.2f} seconds |
        | Total time | {t2-t0:.2f} seconds |
        """

        skeleton = side_by_side_gif(rs, raw)

        return result, label, radio, say, timing, skeleton

    css = """
    html, body, #root, .gradio-container {
        width: 100% !important;
        max-width: 100% !important;
        min-height: 100vh !important;
        margin: 0 !important;
        padding: 0 !important;
    }

    .gradio-container {
        background: #F5F7F2 !important;
        color: #354C3A !important;
        font-family: Arial, sans-serif !important;
        padding: 20px 3vw !important;
    }

    main, .contain {
        width: 100% !important;
        max-width: 100% !important;
    }

    h1, h2, h3 {
        color: #405B45 !important;
    }

    button.primary {
        background: #66866B !important;
        color: white !important;
        border: none !important;
    }
    """

    with gr.Blocks(title="LandmarkCTC - ISL Recognition", css=css) as ui:

        gr.Markdown("# LandmarkCTC\nContinuous Indian Sign Language Sentence Recognition")

        with gr.Row():
            with gr.Column(scale=1):
                video = video_component("Record or upload signing video")
                auto = gr.Checkbox(label="Speak automatically", value=False)
                recognise = gr.Button("Recognise Sentence", variant="primary")

            with gr.Column(scale=1):
                result = gr.HTML(card("RESULT", "Waiting for video..."))
                label = gr.Label(num_top_classes=3, label="Top 3 predictions")
                choices = gr.Radio(label="Choose a sentence", choices=[])
                say = gr.Textbox(label="Sentence to speak", lines=2)
                speak = gr.Button("Speak aloud")

        gr.Markdown("### Landmark visualisation")
        skeleton = gr.HTML()

        gr.Markdown("### Processing details")
        timing = gr.Markdown()

        run = recognise.click(
            analyse,
            inputs=[video, auto],
            outputs=[result, label, choices, say, timing, skeleton]
        )

        run.then(None, inputs=[say, auto], outputs=None, js=AUTO_JS)

        speak.click(None, inputs=[say], outputs=None, js=SPEAK_JS)

        choices.change(
            lambda v: v or "",
            inputs=choices,
            outputs=say
        ).then(None, inputs=[say], outputs=None, js=SPEAK_JS)

    return ui


# --------------------------------------------------
# APPLICATION ENTRY POINT
# --------------------------------------------------

def main():

    import torch

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--runs",
        nargs="+",
        default=[
            "runs/fin_s0",
            "runs/fin_s1",
            "runs/fin_s2"
        ]
    )

    ap.add_argument("--splits", default=None)

    ap.add_argument("--port", type=int, default=7860)

    ap.add_argument("--no-browser", action="store_true")

    a = ap.parse_args()

    torch.set_num_threads(4)

    models = load_models(a.runs)

    sents, cands = load_sentences(
        models,
        a.splits or models[0]["args"]["splits"]
    )

    print(
        f"Loaded {len(models)} model(s), "
        f"{len(sents)} sentences"
    )

    ui = build_ui(
        models,
        sents,
        cands,
        [Path(r).name for r in a.runs]
    )

    ui.launch(
        server_name="127.0.0.1",
        server_port=a.port,
        inbrowser=not a.no_browser
    )


if __name__ == "__main__":
    main()
