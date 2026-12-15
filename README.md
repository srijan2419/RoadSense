# RoadSense

RoadSense recognizes **STOP**, **YIELD**, **SPEED LIMIT**, **NO ENTRY** and **PEDESTRIAN CROSSING** signs on a Raspberry Pi 3. It draws the sign boxes, displays confidence and tracks the lead vehicle in an RGB camera feed. This is a classroom project for COSC 41001 and INFT 41000.

[Download everything (ZIP)](https://github.com/srijan2419/RoadSense/archive/refs/heads/full-demo.zip) · [Browse all files](https://github.com/srijan2419/RoadSense/tree/full-demo) · [Toronto results](docs/results/toronto-comparison/) · [Toronto video](https://raw.githubusercontent.com/srijan2419/RoadSense/full-demo/data/toronto-five.mp4) · [Team guide](docs/TEAM.md) · [Report](docs/RoadSense-report.pdf) · [Slides](docs/RoadSense-presentation.pptx)

The **full-demo** branch includes the [trained models](https://github.com/srijan2419/RoadSense/tree/full-demo/models), [sample inputs](https://github.com/srijan2419/RoadSense/tree/full-demo/data) and [recordings and test results](https://github.com/srijan2419/RoadSense/tree/full-demo/output). The **main** branch is for development and team pull requests.

## Toronto webcam and video comparison

[See the measurements and sign timestamps](docs/results/toronto-comparison/). At 256 x 160, neither Pi run reported signs in the normal street views. On the slow close-ups, the Pi reported all five expected sign classes from the file and three through the webcam.

![Direct-file detections during the Toronto close-up replays](docs/results/toronto-comparison/Pi-replay-detections.jpg)

## Full-resolution still image

![The Raspberry Pi detects two No Entry signs and tracks a vehicle in GTSDB frame 00096](docs/results/full_scenes/frame4.jpg)

*Full-resolution still from the German Traffic Sign Detection Benchmark. The Pi scanned overlapping sections for this result. Live video uses one pass per frame.*

## Run a copy

**For the complete demo**, extract the ZIP above and open the extracted folder, or clone it directly. All weights and videos are included. No separate model download or retraining is needed.

```sh
git clone --single-branch --branch full-demo https://github.com/srijan2419/RoadSense.git RoadSense-demo
cd RoadSense-demo
```

**For development on main**, start in a separate folder with Git and Python 3.11 or newer. The installer downloads only the release needed to restore the runtime files. It does not install the optional traced DeepLab export.

```sh
git clone --single-branch --branch main https://github.com/srijan2419/RoadSense.git
cd RoadSense
python tools/download_demo.py
```

The script checks [SHA-256 hashes](docs/demo-files.sha256) before installing the files. It leaves existing files intact. For an offline checkout, use `python tools/download_demo.py --archive path/to/RoadSense-demo.zip`.

For a CPU demo on a computer with Docker, run `docker compose up --build` and open [RoadSense](http://127.0.0.1:8514). Select **Five signs** and switch between Scenes 1–5. Stop the container with `docker compose down`. The desktop application supports the paired Pi, webcam and laptop GPU. See [Windows setup](#install-or-rebuild).

## Team workflow

Check [open issues](https://github.com/srijan2419/RoadSense/issues) before starting work. Open an issue for a change or test, identify the device and input, and link the results in a [pull request](https://github.com/srijan2419/RoadSense/pulls). Contributors without write access can fork the repo and submit a pull request from their fork. Keep SSH keys, local addresses, webcam recordings and private class materials out of issues and commits.

The [recorded measurements](docs/results/) are a snapshot. The Pi at 320 × 192 recorded 0.032 mAP50 and 0.019 mean recall on 313 uncropped Mapillary images. The five selected photo crops used for the demonstration are separate. The 40-frame webcam check measured 5.74 warm FPS at 256 × 160 with a stationary camera. The [earlier paired drive test](docs/results/drive-comparison/) measured 3.115 FPS from the file and 6.085 FPS through the webcam filming the laptop screen.

## Start on the paired laptop

1. Double-click **Run-RoadSense.cmd** or [open the running app](http://127.0.0.1:8514). The laptop loads both local checkpoints. **Stop-RoadSense.cmd** closes the services.
2. Open **Five signs**, choose **Pi 3 CPU** and click through Scenes 1–5. The Pi reads a frame, runs YOLOv8n through NCNN and returns the sign name, confidence and box. The same photos run on **Laptop GPU** with the notebook's DeepLabV3+ assisting vehicle detection. Each button selects an image. The network receives pixels, and the detector determines the label.
3. In **B Live camera**, select **Replay from Pi**, **Pi 3 CPU**, **Five sign photos** and **Start replay**. The Pi processes a 30-second loop of five real road photographs. Switch to **Daytime drive** for continuous street footage. Stop a stream before changing inputs.
4. To demonstrate the physical camera, open the [clean sign loop](http://127.0.0.1:8114/screen) or [clean drive](http://127.0.0.1:8114/screen?signs=false) in a second window on the laptop. Move that window to the screen facing the Pi webcam. Select **Full screen**. Use **USB webcam**, **Pi 3 CPU**, **256 × 160** and **Start camera**. Move or pause the source so the audience can see the view respond. Check that all four screen corners are in view. Use **Stop camera** afterward.
5. **A Drive video** shows a frame-by-frame replay and provides CSV downloads. **Inspect a frame** runs a new forward pass. **Pi inference** processes a single drive frame or webcam shot on the Pi. **Image upload** accepts a JPEG or PNG up to 8 MiB. For a small sign, leave **Scan overlapping tiles for small signs** on. This uses an additional high-resolution pass on each section of the image. The live stream uses a single pass per frame.
6. For an offline backup, play the [recorded five-sign Pi run](https://github.com/srijan2419/RoadSense/releases/download/v1.0.0/RoadSense-Pi.mp4) or [continuous drive](https://github.com/srijan2419/RoadSense/releases/download/v1.0.0/RoadSense-drive.mp4). The first uses five classroom photos and preserves on-device update timing. The second uses all 940 frames of a separate daytime drive with laptop inference. Encoded playback FPS differs from throughput.

### Course materials

[Original proposal](docs/RoadSense-proposal.pdf) · [Presentation](docs/RoadSense-presentation.pptx) · [Technical report](docs/RoadSense-report.pdf) · [Editable report](docs/RoadSense-report.docx) · [Test session logs](docs/results/stream-sessions/). The proposal records the original depth-camera plan. The final system uses RGB only. The public copies omit student names and the private prompt appendix.

[STOP](docs/results/full_scenes/frame1.jpg) · [YIELD](docs/results/full_scenes/frame2.jpg) · [SPEED LIMIT](docs/results/full_scenes/frame3.jpg) · [NO ENTRY](docs/results/full_scenes/frame4.jpg) · [PEDESTRIAN CROSSING](docs/results/full_scenes/frame5.jpg). These are the first full GTSDB street images in filename order bearing each annotation. The Pi made the overlays from the original 1360 × 800 pixels using overlapping tiles with no ground truth passed to the model. [Timing, predictions and reference boxes](docs/results/full_scenes/pi_examples.json) include additional detections. Each scan took 14–15.1 seconds. Keep this experiment separate from the camera timing and the photo replay.

## Scope and model

The core classes are STOP, YIELD, SPEED LIMIT and NO ENTRY. The proposal's fifth class is PEDESTRIAN CROSSING. SPEED LIMIT groups numeric values. The USB camera supplies RGB only. No range, closing speed or time to collision is inferred. This is a supervised classroom prototype.

YOLOv8n supplies the five sign classes plus a grouped car, bus and truck class. The laptop also runs the original DeepLabV3+ notebook model to add vehicle regions. Only the supervised detector can supply a sign name. Confidence is the detector score. Each stream matches same-class boxes by overlap, confirms new tracks after two observations unless their first score reaches 0.64, and retains missed tracks for three frames. A central forward region selects at most one lead vehicle. The CSV records all visible tracked vehicles and the lead flag. The lead label describes image position and carries no claim about physical distance.

| Component | Configuration |
| --- | --- |
| Edge | Raspberry Pi 3 Model B Rev 1.2, 32-bit Raspbian Bookworm, 920 MiB visible RAM, Python 3.11.2 and NCNN 1.0.20260526. EMEET SmartCam Nova 4K at `/dev/video0`. |
| Training | Laptop RTX 4090, PyTorch 2.5.0+cu121, CUDA torchvision 0.20.0, Ultralytics 8.3.135. Fine-tune YOLOv8n and YOLO11n for 18 epochs each at 448 pixels. The proposal baseline YOLOv8n is the deployed model. |
| Detector | PNNX export with FP16 weight storage, four ARM threads and three output scales. Decode the six classes and distance distributions in shared code. Suppress overlapping boxes. Check sampled PyTorch logits on the Pi at four input sizes before deployment. |
| Segmentation | The unchanged notebook supplies the DeepLabV3+ architecture and training functions. A six-epoch run uses an ImageNet ResNet-34 encoder, weighted cross entropy plus Dice loss, mixed precision and one frozen encoder epoch. The original BDD100K split has 7,000 training, 500 validation and 500 reserved test images. |
| Interface | Streamlit connects to [FastAPI](http://127.0.0.1:8114/docs) on loopback. POST requests require the `X-RoadSense` header set to 1. SSH transports camera data and Pi commands. The Pi exposes no additional service port. |

**Privacy and recovery.** The app stores time-stamped event rows in `output/sessions/`. It does not save live webcam images. Idle sessions release their camera. A capture process stops after at most 905 seconds and can be restarted. For a busy camera, close earlier sessions. For SSH errors, check power, Wi-Fi and the pairing below. A different checkpoint hash requires redeployment.

## Data preparation and experiment records

The detector uses nine training shards from Mapillary and separate shards for validation and test. Original MTSD annotations identify categories by the image key and box coordinates because the mirror's standalone label dictionary uses a different ordering. [The mapping](docs/results/sign_training/mapping.json) records evidence for each verified ID. Unmapped categories are ignored. The [scene manifest](docs/results/sign_training/records.json) records source images and hashes. The build rejects duplicate Mapillary photo hashes. Source imagery does not establish disjoint driving sessions where sequence IDs are unavailable.

The training set contains 2,383 cropped Mapillary scenes and 750 BDD100K backgrounds. In 550 training backgrounds, two real GTSRB or LISA sign crops augment each scene. COCO predictions provide auxiliary vehicle labels for Mapillary training photos. BDD100K segmentation supplies approximate vehicle boxes on its backgrounds. The 316 validation photos and 313 scored test photos contain no pasted signs. Five demonstration photos come from a third shard. The driving clip is separate from all model training. The named-sign evaluation excludes the vehicle class. The grouped vehicle labels have no independent vehicle AP measurement.

- [Five-sign results on the Pi](docs/results/sign_tests/pi320/detection.csv), [YOLOv8n on CUDA](docs/results/sign_tests/v8_960/detection.csv), [YOLO11n on CUDA](docs/results/sign_tests/v11_960/detection.csv), [tiled YOLOv8n on CUDA](docs/results/sign_tests/v8_tiles/detection.csv). Each directory also contains the confusion matrix, raw detections, size and luminance subsets, and settings. The subset split uses image brightness as a proxy and does not establish recording time.
- The German Traffic Sign Detection Benchmark supplies a separate 900-scene experiment. Its 560 relevant boxes use IDs 14 for STOP, 13 for YIELD, 0–5 and 7–8 for SPEED LIMIT, 17 for NO ENTRY and 27 for PEDESTRIAN CROSSING. The scorer uses the archive's annotations, including only three pedestrian crossing boxes. All 900 photos are evaluated on the laptop using the exported YOLOv8n at [416 × 416](docs/results/sign_tests/gtsdb416/detection.csv), [640 × 640](docs/results/sign_tests/gtsdb640/detection.csv) and [overlapping tiles](docs/results/sign_tests/gtsdb_tiles/detection.csv). The primary 313-image Mapillary set remains separate. A tiled run combines a 960 × 576 frame with 640 × 640 network inputs from overlapping crops.
- [Notebook training history](docs/results/training/history.json), [test pixel counts](docs/results/test_pixels.json), [component counts](docs/results/object_results.json) and [sign detector training](docs/results/sign_training/). These are separate tasks.
- [Hardware checks](docs/results/checks.json), [browser checks](docs/results/ui-checks.json), [unit checks](docs/results/unit-tests.txt), [NCNN checks](docs/results/detector_deploy.json), [track log](docs/results/detections.csv) and [timing](docs/results/frames.csv). The course reserves interpretation for students.

## Install or rebuild

Use Windows Python 3.12, FFmpeg and FFprobe on PATH, Microsoft Edge, and Windows OpenSSH. First download the complete demo or restore its files using the command above. The existing launcher checks `.venv` first, then the prepared laptop environment in `%LOCALAPPDATA%\RoadSense\training-venv`.

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.5.0 torchvision==0.20.0
& $py -m pip install -r requirements-training.txt
.\Run-RoadSense.cmd
```

### Pair a different Pi or update a changed address

On the Pi, open Terminal with **Ctrl+Alt+T** and run these four lines.

```bash
sudo systemctl start ssh
whoami
hostname -I
ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub
```

On the Windows laptop, open this folder in File Explorer and double-click **Connect-RoadSense.cmd**. Enter the Pi username and Wi-Fi IPv4 address. If several addresses appear, use the one for Wi-Fi. On the Pi, `ip -4 addr show wlan0` usually identifies it. Omit any suffix such as `/24`.

Check the full `SHA256` fingerprint against the Pi screen. If they match, type `yes` at the first connection prompt. If they differ, cancel. Type the Pi account password at the OpenSSH prompt on the laptop. It stays hidden while you type. Keep passwords and private keys out of chat and Git.

Wait for **CONNECTED**. The helper checks a second login using only the project key, then lists the Pi user, hostname, CPU architecture and video device paths. It leaves the camera closed. You can close the window. The following PowerShell command checks the saved connection later.

```powershell
ssh -F "$HOME\.ssh\roadsense_pi.conf" roadsense-pi "hostname && uname -m"
```

The helper needs Windows OpenSSH and the Python 3 launcher. It creates a dedicated Ed25519 key without a passphrase in the Windows user's `.ssh` folder. Anyone with access to that private key can sign in as the selected Pi user. The helper appends its public key to the Pi's authorized keys and keeps existing entries. Use it on a trusted network. No router changes are needed.

- **After a reboot** run `sudo systemctl start ssh` again if SSH was previously disabled at boot. If the address changes, rerun Connect-RoadSense.cmd.
- **Connection refused or timed out** check `systemctl is-active ssh`, the Wi-Fi address and whether the network isolates clients. If SSH is disabled, Raspberry Pi OS also offers **Preferences → Control Centre → Interfaces → SSH**.
- **Permission denied (publickey)** indicates the initial login may require an existing key. Use the Pi keyboard to append the contents of the laptop's `%USERPROFILE%\.ssh\roadsense_pi_ed25519.pub` as a new line in `~/.ssh/authorized_keys` for the chosen account. Only copy the file ending in `.pub`. Rerun the launcher.
- **To revoke access** open `nano ~/.ssh/authorized_keys` on the Pi, remove only the line matching this laptop's public key ending in `roadsense-pi`, save and close existing sessions. If SSH was started solely for the project, you can then run `sudo systemctl stop ssh` at the Pi.

See the [Raspberry Pi remote access guide](https://www.raspberrypi.com/documentation/computers/remote-access.html) and [Windows OpenSSH key management guide](https://learn.microsoft.com/en-us/windows-server/administration/openssh/openssh_keymanagement).

### Deploy the packaged weights

The paired Pi already has the runtime. For a fresh 32-bit Bookworm Pi, install Python 3.11, pip, NumPy, Pillow and FFmpeg, then verify camera access. Run from the project directory.

```powershell
& $py tools/deploy_pi.py models/pi --reuse --prepare
& $py tools/install_signs.py models/detector
```

The first command installs NCNN into an isolated Pi folder and prepares the drive clip and segmentation reference. The second checks the detector against PyTorch and installs the Pi application. Run these commands in this order. A standalone Pi terminal check is available without the dashboard.

```bash
cd ~/roadsense/demo
PYTHONPATH=../bench/runtime OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python3 edge.py --signs --second 2 --width 320
```

### Reproduce the experiments

Use a clean workspace and fresh cache for a new experiment. Keep the release weights unchanged. The trainer checks the notebook and archive hashes. The supplied notebook's original output cells refer to another run. The new scripts reuse the reviewed model and loss cells and adapt archive reading and prefetching for Windows. Use `--resume` for the notebook trainer after interruption.

```powershell
$cache = "$env:LOCALAPPDATA\RoadSense"
$d = "$cache\signs"
$run = "$cache\run01"
$archive = "$cache\bdd100k_seg_2018.zip"
New-Item -ItemType Directory -Force models,output | Out-Null
& $py tools/fetch.py --training
& $py tools/train.py $archive $run
Copy-Item "$run\scene_deeplabv3plus.pt" models
Copy-Item "$run\scene_meta.json" .
& $py tools/measure.py $archive $run
& $py tools/fetch_signs.py --train 9 --val 2
& $py tools/map_signs.py
& $py tools/sign_data.py
& $py tools/fetch_signs.py --train 9 --val 3
& $py tools/demo_photos.py 4 4 0 0 3
& $py tools/train_signs.py --teacher --name rs8 --epochs 18
& $py tools/train_signs.py --model yolo11n --name rs11 --epochs 18
& $py tools/export_signs.py "$d\runs\rs8\weights\best.pt" "$d\export-final"
& $py tools/deploy_pi.py "$cache\edge-build-final" --prepare
& $py tools/install_signs.py "$d\export-final"
& $py render.py
& $py tools/record_pi.py
& $py pi/score_signs.py "$d\scenes" output/sign_tests/v8_960 --width 960 --weights "$d\runs\rs8\weights\best.pt"
& $py pi/score_signs.py "$d\scenes" output/sign_tests/v11_960 --width 960 --weights "$d\runs\rs11\weights\best.pt"
& $py pi/score_signs.py "$d\scenes" output/sign_tests/v8_tiles --width 960 --weights "$d\runs\rs8\weights\best.pt" --tiles
& $py tools/gtsdb.py
& $py tools/pi_examples.py
```

For the native test, transfer `scenes/images/test` and `scenes/labels/test` to the matching directories in `~/roadsense/eval`. From the Pi demo directory run `PYTHONPATH=../bench/runtime OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python3 score_signs.py ../eval ../eval/pi320`. Hold the operating confidence at 0.36 and match at IoU 0.50. The AP sweep starts at confidence 0.001 and uses 101-point interpolation from IoU 0.50 through 0.95.

### Test plan

Start the app and leave the camera free. The API and browser checks briefly use the Pi webcam. Unit tests use controlled arrays and mocked failure cases.

```powershell
& $py -B -m pytest tests -q -p no:cacheprovider
& $py -B tools/verify.py --pi --out output/checks.json
& $py -B tools/verify_ui.py
```

| Test | Expected behavior |
| --- | --- |
| Unit | Decode the right class, preserve RGB and padding, select one forward vehicle, expire old tracks. |
| Functional | Five separate road photos return the expected named signs with bounded scores. A JPEG upload yields an overlay. |
| System | Start the paired services and run USB and video on the Pi. Verify camera release. |
| Integration | Exercise Streamlit, FastAPI, SSH, NCNN and model identity. |
| Error handling | Reject malformed or oversized images, invalid times, stale sessions and a busy camera. |
| Regression | Compare exported samples and repeated overlay digests. |
| Performance | Log processing time, request latency, frame sequence and warm FPS for each mode. |
| Bounded load | Complete 16 requests at concurrency four and continue to process frames. |

### Packaging and course records

The Dockerfile packages CPU inference, API, dashboard and media for x86-64 Linux. Stop the local dashboard first. Use `docker compose config --quiet`, `docker compose up --build` and `docker compose down`. SSH credentials stay on the paired installation. The image built locally. With Docker Desktop running, use `docker compose --project-name roadsense build` and `python tools/verify_container.py` to reproduce the [offline CPU test](docs/results/container-check.json). The test creates a temporary container with no external network, checks both services, runs each example and removes the test container. The physical USB and second-screen checks use the paired Windows installation. Training took place locally. The [export record](docs/model-exports.json) pairs the original and published detector hashes. The public files omit machine-specific path metadata. All stored tensors matched byte for byte, and each model produced identical outputs on the five demo images in CPU checks. The original measurements retain their recorded identifiers. Pair a fresh installation with the model from the same release.

### Sources and attribution

This release is for classroom study. Third-party materials retain their own terms. The sign crops and overlays adapt the Mapillary Traffic Sign Dataset for this educational demonstration. See its linked dataset notice, the [Pexels license](https://www.pexels.com/license/) for the driving clip and the [Ultralytics license](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) for the detector framework.

- The team's proposal, course brief and [original notebook](CaseStudy2_Traffic_Signs_Signals.ipynb).
- [Mapillary Traffic Sign Dataset images](https://huggingface.co/datasets/ThankGod/mapillary_traffic_sign_dataset) and [original annotation mirror](https://huggingface.co/datasets/NgTMDuc/cl_dataset/tree/main/MTSD/annotations). The demo uses five cropped and resized photographs for educational use. [Source identifiers](docs/results/demo-sources.json) and [dataset notice](https://huggingface.co/datasets/NgTMDuc/cl_dataset/blob/main/MTSD/annotations/LICENSE.txt).
- S. Houben et al. (2013), [German Traffic Sign Detection Benchmark](https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/published-archive.html). The full-scene overlays preserve the original image extents.
- [GTSRB](https://benchmark.ini.rub.de/gtsrb_dataset.html), [GTSRB mirror](https://huggingface.co/datasets/bazyl/GTSRB), [LISA-C](https://www.kaggle.com/datasets/mmontiel/lisac-traffic-sign-classification-dataset) and [BDD100K](https://huggingface.co/datasets/dronefreak/BDD100K-Semantic-Segmentation).
- [Ultralytics release weights](https://github.com/ultralytics/assets/releases/tag/v8.3.0). [Daytime driving video by German Korb on Pexels](https://www.pexels.com/video/dash-cam-footage-in-city-driving-4644521/).
