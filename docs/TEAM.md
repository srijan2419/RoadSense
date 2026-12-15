# RoadSense team guide

[Complete project ZIP](https://github.com/srijan2419/RoadSense/archive/refs/heads/full-demo.zip) · [Browse the full demo](https://github.com/srijan2419/RoadSense/tree/full-demo) · [Issues](https://github.com/srijan2419/RoadSense/issues) · [Pull requests](https://github.com/srijan2419/RoadSense/pulls)

## Run the demo

1. Extract the complete project ZIP. Open the folder containing `compose.yaml`. The files in this download already include the trained models, recordings and deployment assets.
2. With Docker running, use `docker compose up --build`. Open [the local dashboard](http://127.0.0.1:8514). Choose **Five signs** and click each scene. The container runs inference on CPU.
3. Open **A Drive video** to see continuous footage. The separate Pi recording uses five selected photo crops. Use `docker compose down` when finished.
4. For actual Pi inference and the camera, follow [Windows setup](../README.md#install-or-rebuild) and [Pi pairing](../README.md#pair-a-different-pi-or-update-a-changed-address). A new laptop needs its own SSH key. Use the same detector export on the laptop and the Pi.

## Project files

| What you need | Where to find it |
| --- | --- |
| Project scope and proposed milestones | [Original proposal with team names removed](RoadSense-proposal.pdf) |
| Technical documentation and presentation | [Report PDF](RoadSense-report.pdf), [editable report](RoadSense-report.docx), [slides](RoadSense-presentation.pptx) |
| Original notebook and training scripts | [Notebook](../CaseStudy2_Traffic_Signs_Signals.ipynb), [scripts](../tools/) |
| Trained weights | [YOLOv8n, YOLO11n and TorchScript](https://github.com/srijan2419/RoadSense/tree/full-demo/models/detector), [DeepLabV3+ checkpoint and traced export](https://github.com/srijan2419/RoadSense/tree/full-demo/models) |
| Edge deployment | [Pi application](../pi/), [NCNN detector and probes](https://github.com/srijan2419/RoadSense/tree/full-demo/models/detector), [NCNN segmentation export](https://github.com/srijan2419/RoadSense/tree/full-demo/models/pi) |
| Example photographs and source clips | [Inputs](https://github.com/srijan2419/RoadSense/tree/full-demo/data) |
| Videos with predictions | [Five signs on Pi](https://github.com/srijan2419/RoadSense/releases/download/v1.0.0/RoadSense-Pi.mp4), [daytime drive on laptop](https://github.com/srijan2419/RoadSense/releases/download/v1.0.0/RoadSense-drive.mp4) |
| Toronto webcam vs. direct video | [Video](https://raw.githubusercontent.com/srijan2419/RoadSense/full-demo/data/toronto-five.mp4), [comparison and examples](results/toronto-comparison/), [summary CSV](results/toronto-comparison/summary.csv) |
| Earlier drive test | [Side-by-side results](results/drive-comparison/), [summary CSV](results/drive-comparison/summary.csv) |
| Experiments and test evidence | [Training records](results/sign_training/), [seven evaluation runs](results/sign_tests/), [five full scenes](results/full_scenes/), [eight stream logs](results/stream-sessions/), [all outputs](https://github.com/srijan2419/RoadSense/tree/full-demo/output) |
| File checks | [Export comparison](model-exports.json), [complete runtime checksums](https://github.com/srijan2419/RoadSense/blob/full-demo/docs/full-demo.sha256) |

The eight session logs contain 348 event rows. Their timestamps start at zero for each run. A frame may have multiple predictions. Webcam rows record timing and detections only. No webcam images are included.

## Course handoff

The original proposal included stereo distance and time to collision. The instructor removed the depth sensor. The current build uses the available Raspberry Pi 3 and RGB webcam. It recognizes STOP, YIELD, SPEED LIMIT, NO ENTRY and PEDESTRIAN CROSSING and marks a lead vehicle by image position. It groups all speed limits without reading the number.

| Course requirement | Evidence or remaining work |
| --- | --- |
| Explain the objective, hardware and scope | Use the proposal for the original plan and the report for the actual build. |
| Document training, optimization and deployment | Show the class mapping, dataset split, both training runs, model export checks and measurements. The project ran locally on the laptop and Pi. |
| Demonstrate the application and API | Use the five scenes, the drive and the live input. Show the [test plan](../README.md#test-plan), [API checks](results/checks.json) and [container test](results/container-check.json). |
| Repeat the physical demo | Point the webcam at the screen playing the unlabelled loop. Check framing and reflections, start the USB feed on the Pi and stop it afterward. |
| Discuss results and individual work | Each student should interpret the raw measurements independently and confirm their actual contributions. Keep the personal AI reflection and prompt record in the private course submission. |

## Coordinate changes

Use **main** as the base for changes. Fork it if you do not have write access. Open a pull request against **main** and link the relevant issue. Record the input, processor, model version and test command. The **full-demo** branch is the packaged demonstration snapshot. Keep credentials, personal course records and camera footage out of public issues and commits.

Training dataset archives, local Python environments and temporary build caches are excluded. See [reproduction steps](../README.md#reproduce-the-experiments) for the download scripts, model training and evaluation commands.
