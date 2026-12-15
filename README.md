# RoadSense

RoadSense segments street scenes using the 19-class DeepLabV3+ model in [the supplied notebook](CaseStudy2_Traffic_Signs_Signals.ipynb). The Raspberry Pi can run the network on its own CPU, or send images from its USB camera to the laptop for GPU inference. The dashboard identifies the selected processor.

## Start the demonstration

1. On the paired laptop, double-click **Run-RoadSense.cmd**. Keep its window open. [Open the dashboard](http://127.0.0.1:8514) if it is already running.
2. Under **A Drive video**, play the [recorded comparison](output/RoadSense-drive.mp4). Use **Inspect a frame** to change the timestamp and run a new prediction on the laptop. The recorded comparison processes all 940 frames at 1280 × 720 and preserves 15 fps playback. This playback rate describes the video file.
3. Open **Pi inference** and press **Run on Pi** for a new 320 × 192 prediction. The Pi returns the original image, class mask and overlay. The [Pi recording](output/RoadSense-Pi.mp4) shows the on-device run at 160 × 96. Each result stays visible until the next Pi prediction, with a one-second hold at the end.
4. Under **B Live camera**, choose **Replay from Pi** to exercise the video pipeline without moving the webcam. Choose **Pi 3 CPU** for inference on the assigned hardware. Choose **Laptop GPU** to use the Pi as the capture device. Select **Start replay**. Stop it before changing modes.
5. For the physical screen test, open the [clean looping video](http://127.0.0.1:8114/screen) on a second display attached to the laptop and select **Full screen**. Point the EMEET camera at the screen so the road fills the view. Choose **USB webcam** and **Start camera**. Pause the clean video and resume to demonstrate that the camera input is live. The physical alignment and view through the screen remain to be checked in person.
6. Select **Stop camera** before leaving. Double-click **Stop-RoadSense.cmd** to shut down the app. On a normal foreground launch, Ctrl+C in the launcher also works. Offline recordings play without the Pi, Python or a GPU.

The dashboard also accepts JPEG and PNG images up to 8 MiB. The app stays on this computer. A second computer cannot open its loopback links. For a display on another computer, play a local copy of `data/drive.mp4` there.

**Scope.** Gold identifies traffic signs, green identifies traffic lights, blue marks vehicles and road, and pink marks pedestrians and riders. The network has one class for signs and one for lights. It does not read speed limits, name sign subtypes or determine signal state. Track numbers come from region overlap across frames. They are local to a session and can change after occlusion. The Pi shows pixel counts, while the laptop video shows confirmed region tracks. The instructor removed depth sensing from scope. Use this prototype for classroom demonstrations only.

## How it runs

| Component | Implementation |
| --- | --- |
| Training | A new local run using the notebook's DeepLabV3+, ImageNet ResNet-34 encoder, weighted cross-entropy and Dice loss, AdamW, mixed precision and one encoder warm-up epoch. GPU hardware and parameters are in [config.json](output/training/config.json). |
| Data | BDD100K semantic segmentation, 7,000 training pairs. Shuffle the official validation split with seed 42, use 500 for validation and reserve 500 for test. The test data does not select checkpoints. |
| Checkpoint | Save the state dictionary with the highest notebook validation score, calculated as 0.5 × mean IoU + 0.25 × traffic sign IoU + 0.25 × traffic light IoU. The checkpoint in `models/` belongs to this run. The original notebook output cells refer to an earlier experiment. |
| Laptop | PyTorch, RGB normalization, aspect-preserving resize, bottom and right padding. Still images and the recorded replay use a 1280 × 736 input box. Live processing uses a 960 × 544 box. The laptop groups connected regions and confirms a track after two matches at intersection over union of at least 0.30. It tolerates four absent frames. |
| Edge | Raspberry Pi 3 Model B Rev 1.2, 32-bit Raspbian Bookworm, 920 MiB visible RAM, Python 3.11.2 and NCNN 1.0.20260526 with four CPU threads. The EMEET SmartCam Nova 4K uses `/dev/video0`. The Pi decodes 640 × 360 locally or streams 1280 × 720 MJPEG to the laptop. Each consumer takes the latest available frame. |
| Export | PNNX converts a batch of one to NCNN with FP16 weight storage. A fixed 256 × 1 × 1 reshape and nearest replication of the single pooled value avoid a dynamic reshape failure and nonfinite interpolation. Other interpolation steps are preserved. Test sampled logits on synthetic inputs at both shapes before switching the Pi to the new files. |
| Interface | Streamlit calls [FastAPI](http://127.0.0.1:8114/docs) locally. The laptop reaches the Pi through SSH. The camera stream stays in memory, releases on stop or inactivity and has a 905-second upper limit. A replay session can be restarted. |

The app checks the Pi checkpoint identity against the local SHA-256. The Pi also verifies the exported weights and graph. Missing devices, a busy camera and a stale checkpoint have distinct recovery paths. Check that the Pi is powered, on the same network and paired. Close other camera sessions. Redeploy when the checkpoint changes.

## Installation on another Windows machine

Use Python 3.12, FFmpeg and FFprobe on PATH, Windows OpenSSH, and the demo files. Run the commands from the project root in PowerShell. A fresh source checkout needs the model and media described below. The demo archive includes these files.

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.5.0 torchvision==0.20.0
& $py -m pip install -r requirements-training.txt
.\Run-RoadSense.cmd
```

Use the PyTorch CPU index in place of `cu121` for CPU-only playback and inference. The launcher's first choice is the project virtual environment. On the prepared laptop it also recognizes the existing `%LOCALAPPDATA%\RoadSense\training-venv` environment. The browser test uses installed Microsoft Edge.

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

- **After a reboot** run `sudo systemctl start ssh` again if SSH was previously disabled at boot. If the address changes, rerun the launcher.
- **Connection refused or timed out** check `systemctl is-active ssh`, the Wi-Fi address and whether the network isolates clients. If SSH is disabled, Raspberry Pi OS also offers **Preferences → Control Centre → Interfaces → SSH**.
- **Permission denied (publickey)** indicates the initial login may require an existing key. Use the Pi keyboard to append the contents of the laptop's `%USERPROFILE%\.ssh\roadsense_pi_ed25519.pub` as a new line in `~/.ssh/authorized_keys` for the chosen account. Only copy the file ending in `.pub`. Rerun the launcher.
- **To revoke access** open `nano ~/.ssh/authorized_keys` on the Pi, remove only the line matching this laptop's public key ending in `roadsense-pi`, save and close existing sessions. If SSH was started solely for the project, you can then run `sudo systemctl stop ssh` at the Pi.

See the [Raspberry Pi remote access guide](https://www.raspberrypi.com/documentation/computers/remote-access.html) and [Windows OpenSSH key management guide](https://learn.microsoft.com/en-us/windows-server/administration/openssh/openssh_keymanagement).

### Reproduce training and deploy

The launcher uses `models/scene_deeplabv3plus.pt` and `scene_meta.json`. Preserve the selected weights and reports before replacing a release. Use a fresh workspace and stop any earlier instance first. The trainer checks the original notebook and archive hashes before executing reviewed cells. It adapts archive access and prefetching for Windows. Thread-local augmentation and seeded shuffling keep the run repeatable. GPU execution may vary between runs.

```powershell
$py = ".\.venv\Scripts\python.exe"
$cache = "$env:LOCALAPPDATA\RoadSense"
$run = "$cache\run02"
$archive = "$cache\bdd100k_seg_2018.zip"
& $py tools/fetch.py --training
& $py -u tools/train.py $archive $run
New-Item -ItemType Directory -Force models,output | Out-Null
Copy-Item "$run\scene_deeplabv3plus.pt" models
Copy-Item "$run\scene_meta.json" .
& $py -u tools/measure.py $archive $run
& $py -u render.py
& $py -u tools/deploy_pi.py "$cache\pi-build" --prepare
& $py -u tools/record_pi.py
```

Use `--resume` on the same training command after interruption. The full optimizer state stays in `last.pt` in the run directory. Keep that file private to the training machine. The run records both the selected weights and the latest epoch. The original notebook must retain its exact bytes, including line endings. The external extended evaluation script from the notebook was absent. The measurement script reproduces its built-in pixel and component procedures.

A fresh Pi needs Python 3.11, pip, NumPy, Pillow, FFmpeg, camera access and the armv7l Bookworm runtime. `--prepare` stages the NCNN wheel in a project-specific folder and creates the downscaled clip. Omit the flag when replacing a model on the prepared Pi. The demo archive also supports `& $py tools/deploy_pi.py models/pi --reuse --prepare` to install the included export on a newly paired Pi. No Pi service listens on a new network port. To test a single prediction from the Pi terminal, run

```bash
cd ~/roadsense/demo
PYTHONPATH=../bench/runtime OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python3 edge.py --second 17
```

### Test plan and evidence

Run unit checks from the project root. For the API and browser suites, leave the app running with no other live session. Both suites open the USB camera briefly. Camera images are excluded from the evidence files.

```powershell
& $py -B -m pytest tests -q -p no:cacheprovider
& $py -B tools/verify.py --pi --out output/checks.json
& $py -B tools/verify_ui.py
```

| Test | Input and expected behavior | Evidence |
| --- | --- | --- |
| Unit | Verify class order, RGB, padding, masks, threshold counts, track expiry and frame parsing. | [Unit test log](output/unit-tests.txt) |
| Functional | Upload a valid JPEG, select a video timestamp, view matched source and overlay. | [Frame inspection](output/Inspect.png) |
| Integration | Check the API, active checkpoint, camera release, live Pi stream and browser controls. | [Browser checks](output/ui-checks.json) |
| System | Launch the app, send a clip and USB frame to the Pi, verify that the Pi reports the same model as the laptop. | [Deployment](output/deployment.json) and [Pi screen](output/Pi-inference.png) |
| Error handling | Reject invalid inputs and stale sessions. Simulate camera unavailability, release it and retry. | [Tests](tests/test_pipeline.py) and [API checks](output/checks.json) |
| Regression | Compare both exported shapes to PyTorch, require finite outputs and relative mean error at most 0.03 on sampled logits. Compare repeated overlay digests. | [Export checks](output/deployment.json) |
| Performance | Record inference times and warm client rates, distinguish inference, request and encoded playback times. | [Frame log](output/frames.csv) and [Pi timing](output/pi-replay.json) |
| Bounded load | Send 16 requests with concurrency four. Verify every response, continue streaming and close the session. | [Checks](output/checks.json) |

[Training history](output/training/history.json), [data split](output/training/split.json), [pixel measurements](output/test_pixels.csv), [confusion counts](output/test_pixels.json), [component counts](output/object_results.json) and [track log](output/detections.csv) are raw records. Pixel evaluation uses flip averaging, ignores ID 255 and resizes misaligned masks. Component counts omit mismatched pairs and use a single forward pass. These are segmentation measures. Detection mAP requires a separate detection evaluation. Students must perform all interpretation independently.

### Packaging and project records

The Dockerfile packages a CPU dashboard, model, local API and recordings for an x86-64 Linux container. Stop the Windows dashboard before using the same port. Run `docker compose config --quiet`, `docker compose up --build` and then `docker compose down`. The image excludes SSH keys. Camera and native Pi sessions use the paired laptop installation. The Docker daemon was unavailable during setup, so the image build and container launch are unverified.

Git tracks source, tests, the unchanged notebook and configuration. Checkpoint, video, logs, private keys and personal materials stay outside source control. The release is local. No cloud service or GitHub publication is configured. Keep human contribution records, code reviews and the team's AI Assistance Reflection with the course submission. The private prompt log is in `AI_ASSISTANCE.md` on the project laptop. The physical screen test, team analysis and any instructor-required external deployment remain separate.

### Sources

- [Original training and video notebook](CaseStudy2_Traffic_Signs_Signals.ipynb) supplied by the team.
- [BDD100K semantic segmentation archive](https://huggingface.co/datasets/dronefreak/BDD100K-Semantic-Segmentation/tree/233ec2560094bc5fa8f3b52c05becee98a1cbbd0/legacy). The training archive stays outside the release.
- [Dash Cam Footage in City Driving by German Korb on Pexels](https://www.pexels.com/video/dash-cam-footage-in-city-driving-4644521/). The demo uses a silent, resized copy for repeatable playback.
