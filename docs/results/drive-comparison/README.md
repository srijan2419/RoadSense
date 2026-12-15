# Raspberry Pi 3 drive comparison

On December 15, 2026, the Pi ran the same detector on the same [62.67-second drive clip](https://github.com/srijan2419/RoadSense/blob/full-demo/data/drive-pi.mp4) twice. It first read the file directly, then processed the USB webcam feed while the laptop played the clip.

| Measurement | Direct file | Webcam filming the screen |
| --- | ---: | ---: |
| Processed frames per second | 3.115 | 6.085 |
| Median processing time (ms) | 289.0 | 149.3 |
| 95th percentile processing time (ms) | 405.94 | 166.30 |
| Frames measured | 189 | 369 |
| Frames with a lead vehicle detection | 183 | 66 |
| Frames with a traffic sign detection | 0 | 0 |

Both runs used the Pi CPU, four NCNN threads, 640 x 360 source frames and 256 x 160 detector input. Timing markers confirmed screen playback. The laptop displayed all 940 frames at 15 FPS. Both measurements excluded the first and last second.

The Pi sampled the file at 10 Hz and requested webcam frames at 30 Hz. Each run processed the newest available frame. Output FPS measures completed predictions per second. Processing time includes preprocessing, inference, tracking and drawing. This clip has no ground-truth labels for accuracy scoring.

[Summary CSV](summary.csv) | [Direct file log](file.csv) | [Webcam log](camera.csv) | [Timing and settings](report.json) | [Download all four files](https://raw.githubusercontent.com/srijan2419/RoadSense/main/docs/results/drive-comparison/RoadSense-comparison.zip)
