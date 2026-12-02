import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import argparse
import inspect
from pathlib import Path

import gradio as gr
import numpy as np

from demo import load_models, load_sentences, score_sentences
from demo_utils import landmarks_from_frames, read_video, resample
from features import speed_raw


MAX_SEC = 15.0


def video_component(label):
    # Keep webcam input unmirrored, as the models were not trained on mirrored video.
    params = inspect.signature(gr.Video.__init__).parameters
    kw = {"sources": ["webcam", "upload"], "label": label}

    if "webcam_options" in params and hasattr(gr, "WebcamOptions"):
        kw["webcam_options"] = gr.WebcamOptions(mirror=False)
    elif "mirror_webcam" in params:
        kw["mirror_webcam"] = False

    return gr.Video(**kw)


def build_ui(models, sents, cands, run_names):
    def analyse(video):
        if video is None:
            return "", "Please record or upload a video first."

        try:
            frames, times = read_video(video)

            if len(frames) < 15:
                return "", "Video is too short. Please use a clip of at least 1 second."

            keep = [
                i for i, t in enumerate(times)
                if t - times[0] <= MAX_SEC
            ]
            frames = [frames[i] for i in keep]
            times = [times[i] for i in keep]

            sampled_frames = resample(frames, times)
            raw = landmarks_from_frames(sampled_frames)

            # Keep the original feature-processing and sentence-scoring pipeline.
            nll = score_sentences(models, raw, cands)
            best_index = int(np.argmin(nll))

            return sents[best_index], "Recognition completed."

        except Exception as error:
            return "", f"Could not process video: {error}"

    with gr.Blocks(title="LandmarkCTC - ISL Sentence Recognition") as ui:
        gr.Markdown(
            "# LandmarkCTC\n"
            "### Indian Sign Language Sentence Recognition\n"
            "Upload a signing video or record a clip using your webcam."
        )

        video = video_component("Upload a video or record with your webcam")
        recognise_button = gr.Button("Recognise", variant="primary")

        prediction = gr.Textbox(
            label="Recognised sentence",
            lines=2,
            interactive=False,
            placeholder="Your recognised sentence will appear here."
        )

        status = gr.Textbox(
            label="Status",
            interactive=False
        )

        recognise_button.click(
            fn=analyse,
            inputs=video,
            outputs=[prediction, status],
            api_name="recognise"
        )

    return ui


def main():
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--runs",
        nargs="+",
        default=["runs/fin_s0", "runs/fin_s1", "runs/fin_s2"]
    )
    ap.add_argument("--splits", default=None)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(4)

    models = load_models(args.runs)
    sents, cands = load_sentences(
        models,
        args.splits or models[0]["args"]["splits"]
    )

    print(f"loaded {len(models)} model(s), {len(sents)} sentences")

    ui = build_ui(models, sents, cands, [Path(r).name for r in args.runs])
    ui.launch(
        server_name="127.0.0.1",
        server_port=args.port,
        inbrowser=not args.no_browser
    )


if __name__ == "__main__":
    main()
