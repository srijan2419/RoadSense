"""The dashboard handles presentation. Model computation stays behind the local API."""

import base64
import html
import json
from pathlib import Path
import time

import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
API = "http://127.0.0.1:8114"
HEAD = {"X-RoadSense": "1"}
st.set_page_config(page_title="RoadSense", page_icon="🛣️", layout="wide")
st.markdown(
    """<style>
  .block-container{max-width:1450px;padding:2rem 3rem 4rem}
  [data-testid="stHeader"]{background:transparent;pointer-events:none}
  [data-testid="stToolbar"],[data-testid="stDecoration"]{display:none}
  .mast{display:flex;align-items:center;justify-content:space-between;padding-bottom:20px;
        border-bottom:1px solid #2b3d50;gap:12px;margin-bottom:18px}
  .mast strong{font-size:29px;letter-spacing:-1px;line-height:1.4}
  .logo{display:inline-block;width:38px;height:38px;margin-right:10px;vertical-align:middle}
  .status{color:#62e4bf;font:600 13px ui-monospace,monospace}
  .subtitle{color:#a6bacf;font-size:15px}
  .keys{display:flex;gap:20px;flex-wrap:wrap;color:#cbddeb;font-size:14px}
  .keys i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:7px}
  [data-testid="stMetricValue"]{font-size:1.6rem}
  [data-testid="stSegmentedControl"] button{min-height:40px}
  button[kind="primary"] p{color:#0b1522;font-weight:650}
  h2{font-size:1.6rem!important;font-weight:600!important;letter-spacing:-.6px}
  video{border-radius:10px}
  @media(max-width:700px){.block-container{padding:1.3rem 1rem 2rem}.mast{flex-wrap:wrap}
  [data-testid="stButtonGroup"] button{min-width:42%;border-radius:8px!important}}
</style>""",
    unsafe_allow_html=True,
)


def post(route, params=None, data=None):
    response = requests.post(API + route, headers=HEAD, params=params, data=data, timeout=48)
    if response.status_code != 200:
        try:
            msg = response.json()["detail"]
        except Exception:
            msg = "Unable to read source."
        raise RuntimeError(msg)
    return response


def stop():
    token = st.session_state.pop("camera", None)
    if token:
        try:
            post(f"/live/{token}/close")
        except (RuntimeError, requests.RequestException):
            pass


LABELS = ["STOP", "YIELD", "SPEED LIMIT", "NO ENTRY", "PEDESTRIAN CROSSING"]


def legend():
    st.caption(
        "Five sign classes and one forward vehicle. Speed limits are grouped regardless of the number."
    )


def readout(r):
    names = [a for a in r["regions"] if a["kind"] < 5 or a["lead"]]
    line = "   ·   ".join(
        ("LEAD VEHICLE" if a["lead"] else a["name"]) + f"  {a['confidence']:.0%}" for a in names
    )
    st.subheader(line or "No target confirmed")


def compare(r):
    readout(r)
    a, b = st.columns(2)
    a.image(base64.b64decode(r["original"]), caption="Source", width="stretch")
    b.image(base64.b64decode(r["overlay"]), caption="Model prediction", width="stretch")
    legend()
    device = {"cuda": "Laptop GPU", "cpu": "Laptop CPU"}.get(r["device"], r["device"])
    st.caption(f"{device}  ·  {r['inference_ms']:,.1f} ms inference  ·  Checkpoint {r['model'][:12]}")


try:
    health = requests.get(API + "/health", timeout=4).json()
except requests.RequestException:
    st.error("The model service is starting. Refresh in a few seconds.")
    st.stop()
backend = "Laptop GPU" if health["device"] == "cuda" else "Laptop CPU"
st.markdown(
    f"""<div class="mast"><strong>
<svg viewBox="0 0 40 40" class="logo"><rect width="40" height="40" rx="10" fill="#58eabc"/>
<path d="M8 32L16 8H19L14 32ZM26 32L21 8H24L32 32Z" fill="#0b1522"/></svg>RoadSense</strong>
<span class="status">● &nbsp;{backend} ready &nbsp; / &nbsp; {html.escape(health["model"][:12])}</span></div>""",
    unsafe_allow_html=True,
)
pages = ["A   Drive video", "B   Live camera", "Pi inference", "Image upload", "Five signs"]
page = st.segmented_control(
    "Source",
    [pages[4], *pages[:4]],
    default=pages[4],
    selection_mode="single",
    label_visibility="collapsed",
    on_change=stop,
    key="nav",
)
page = page or pages[4]


@st.fragment(run_every=0.14 if st.session_state.get("on_pi", False) else 0.09)
def live():
    if "camera" not in st.session_state:
        return
    try:
        r = post("/live/" + st.session_state.camera + "/frame")
        seq = r.headers["X-Sequence"]
        st.session_state.n += 1
        if st.session_state.n == 1:
            st.session_state.t0 = time.monotonic()
        rate = (st.session_state.n - 1) / max(0.001, time.monotonic() - st.session_state.t0)
        display, stats = st.columns([4.5, 1])
        display.image(r.content, width="stretch")
        pi = st.session_state.on_pi
        source = "Video from Pi" if st.session_state.from_clip else "Pi webcam"
        lab = ("Signs", "Lead vehicle")
        names = json.loads(r.headers["X-Labels"])
        for label, score in names[:4]:
            stats.markdown(f"**{label}**  {score:.0%}")
        for key, val in zip(
            (*lab, "Inference", "Display rate"),
            (
                r.headers["X-Signs"],
                "Yes" if r.headers["X-Lead"] == "1" else "No",
                r.headers["X-Milliseconds"] + " ms",
                f"{rate:.1f} fps",
            ),
        ):
            stats.metric(key, val)
        display.caption(
            f"{source} frame {seq}  ·  {'Pi 3 CPU' if pi else backend} inference  ·  No camera footage saved"
        )
    except (requests.RequestException, RuntimeError) as exc:
        stop()
        st.session_state.problem = str(exc)
        st.rerun()


try:
    if page == pages[4]:
        st.subheader("Traffic sign recognition")
        st.caption(
            "Choose a road photo to run a fresh prediction. Use the Pi to demonstrate inference on the assigned hardware."
        )
        c1, c2 = st.columns([2.7, 1])
        index = c1.radio(
            "Road photo", list(range(1, 6)), format_func=lambda n: f"Scene {n}", horizontal=True
        )
        device = c2.radio(
            "Run on", [backend, "Pi 3 CPU"] if health["ssh_config"] else [backend], horizontal=True
        )
        if device == "Pi 3 CPU":
            with st.spinner("Processing the selected frame on Raspberry Pi..."):
                result = post(
                    "/edge", dict(camera=False, second=(index - 1) * 6 + 2, width=416, signs=True)
                ).json()
        else:
            result = post("/example", dict(index=index)).json()
        compare(result)
        st.caption(
            "Cropped Mapillary Traffic Sign Dataset photographs. The image selector sends no class labels to the detector."
        )
        l, r = st.columns(2)
        l.link_button("Play clean photos for the webcam", API + "/screen", width="stretch")
        if (OUT / "RoadSense-Pi.mp4").exists():
            with st.expander("Watch all five on the Pi"):
                st.video(str(OUT / "RoadSense-Pi.mp4"))
    elif page == pages[0]:
        mode = st.radio(
            "Playback",
            ["Comparison replay", "Inspect a frame", "Clean source"],
            horizontal=True,
            label_visibility="collapsed",
        )
        if mode == "Comparison replay":
            video = OUT / "RoadSense-drive.mp4"
            record = OUT / "replay.json"
            if video.exists() and record.exists():
                report = json.loads(record.read_text())
                if health["model"] not in (report["model_sha256"], report.get("distribution_sha256")):
                    st.warning("This recorded video uses a different checkpoint from the live model.")
                st.video(str(video))
                st.caption(
                    f"Recorded comparison  ·  {report['frames']} frames  ·  {report['duration_s']:.1f} seconds  ·  Inference on {report['device']}"
                )
                cols = st.columns(3)
                for col, label, name in zip(
                    cols,
                    ["Track log", "Frame timing", "Run details"],
                    ["detections.csv", "frames.csv", "replay.json"],
                ):
                    col.download_button(
                        label, (OUT / name).read_bytes(), file_name=name, width="stretch"
                    )
            else:
                st.info("The comparison is rendering. Use Inspect a frame to run the model now.")
                st.video(str(ROOT / "data/drive.mp4"))
        elif mode == "Inspect a frame":
            t = st.slider("Video time (seconds)", 0.0, 62.5, 14.0, 0.1)
            detail = st.checkbox("Scan overlapping tiles for small signs", value=True)
            r = post("/clip", {"second": t, "detail": detail}).json()
            compare(r)
            with st.expander("Regions in this frame"):
                st.dataframe(
                    [
                        {
                            "Class": x["name"],
                            "Confidence": round(x["confidence"], 3),
                            "Box (x, y, w, h)": str(x["box"]),
                        }
                        for x in r["regions"]
                    ],
                    width="stretch",
                    hide_index=True,
                )
        else:
            st.video(str(ROOT / "data/drive.mp4"), muted=True, loop=True)
            st.caption("Use full screen on a separate display for the webcam test.")
        st.caption(
            "Footage by German Korb · [Pexels](https://www.pexels.com/video/dash-cam-footage-in-city-driving-4644521/)"
        )
    elif page == pages[1]:
        st.subheader("Live input from the Pi")
        if not health["ssh_config"]:
            st.info("Run the Windows launcher on the paired laptop to use the Pi camera.")
        else:
            if "problem" in st.session_state:
                st.warning(st.session_state.pop("problem"))
            if "camera" not in st.session_state:
                col1, col2 = st.columns(2)
                clip = (
                    col1.radio(
                        "Input", ["USB webcam", "Replay from Pi"], horizontal=True, key="live_src"
                    )
                    == "Replay from Pi"
                )
                pi = (
                    col2.radio(
                        "Inference device", [backend, "Pi 3 CPU"], horizontal=True, key="live_dev"
                    )
                    == "Pi 3 CPU"
                )
                resolution = 256
                if pi:
                    resolution = st.radio(
                        "Network input",
                        [256, 320, 416],
                        format_func=lambda w: {256: "256 × 160", 320: "320 × 192", 416: "416 × 256"}[w],
                        horizontal=True,
                    )
                    st.caption(
                        "The Pi processes the newest available frame. The larger size updates more slowly."
                    )
                signs = False
                if clip:
                    signs = (
                        st.radio("Replay", ["Five sign photos", "Daytime drive"], horizontal=True)
                        == "Five sign photos"
                    )
                    st.caption("The Pi reads these frames from disk. The USB camera stays closed.")
                else:
                    st.write(
                        "Aim the EMEET webcam at the five sign photos on another display. Fill the view and avoid reflections."
                    )
                    st.link_button("Open clean video for a second screen", API + "/screen")
                    st.link_button("Open daytime drive", API + "/screen?signs=false")
                if st.button("Start replay" if clip else "Start camera", type="primary"):
                    st.session_state.camera = post(
                        "/live/open", {"clip": clip, "on_pi": pi, "width": resolution, "signs": signs}
                    ).json()["token"]
                    st.session_state.n = 0
                    st.session_state.on_pi = pi
                    st.session_state.from_clip = clip
                    st.rerun()
            else:
                left, right = st.columns([1, 4.5], vertical_alignment="center")
                left.button(
                    "Stop replay" if st.session_state.from_clip else "Stop camera",
                    type="primary",
                    on_click=stop,
                )
                title = "Video replay from Pi" if st.session_state.from_clip else "Live USB webcam"
                processor = "Raspberry Pi 3 CPU" if st.session_state.on_pi else backend
                right.markdown(f"**{title}** &nbsp; / &nbsp; {processor} inference")
                live()
                legend()
    elif page == pages[2]:
        st.subheader("Run on Raspberry Pi")
        st.caption(
            "The Pi runs YOLOv8n locally and returns named detections. The laptop displays the result."
        )
        if (OUT / "RoadSense-Pi.mp4").exists() and (OUT / "pi-replay.json").exists():
            proof = json.loads((OUT / "pi-replay.json").read_text())
            if health["model"] in (proof["model_sha256"], proof.get("distribution_sha256")):
                with st.expander("Watch the recorded Pi run"):
                    st.video(str(OUT / "RoadSense-Pi.mp4"))
                    st.caption(
                        "Five road photos played on the Pi at 320 × 192. The recording preserves the actual interval between predictions."
                    )
        if not health["ssh_config"]:
            st.info("Pi inference requires the paired laptop.")
        else:
            source, size = st.columns(2)
            cam = source.radio("Source", ["Drive video", "USB webcam"], horizontal=True) == "USB webcam"
            w = size.radio(
                "Input resolution",
                [320, 416, 256],
                format_func=lambda w: {256: "256 × 160", 320: "320 × 192", 416: "416 × 256"}[w],
                horizontal=True,
            )
            sec = 14.0 if cam else st.slider("Video time (seconds)", 0.0, 62.5, 14.0, 0.1, key="pi_sec")
            if st.button("Run on Pi", type="primary"):
                with st.spinner("Running YOLOv8n on the Pi CPU..."):
                    compare(post("/edge", {"camera": cam, "second": sec, "width": w}).json())
    else:
        st.subheader("Try a road scene")
        detail = st.checkbox("Scan overlapping tiles for small signs", value=True, key="upload-detail")
        f = st.file_uploader("JPEG or PNG, up to 8 MiB", type=["jpg", "jpeg", "png"])
        if f:
            compare(post("/predict", params={"detail": detail}, data=f.getvalue()).json())
        else:
            legend()
    st.divider()
    st.caption(
        "YOLOv8n detects signs on both devices. The laptop also runs the notebook’s DeepLabV3+ vehicle segmentation. Classroom demonstration only."
    )
except (RuntimeError, requests.RequestException) as exc:
    st.error(str(exc))
