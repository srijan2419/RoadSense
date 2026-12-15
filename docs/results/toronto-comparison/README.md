# Toronto street test on Raspberry Pi 3

[Download the 90-second video](https://raw.githubusercontent.com/srijan2419/RoadSense/full-demo/data/toronto-five.mp4) (42 MB) | [Summary CSV](summary.csv) | [Sign counts by replay](target-windows.csv) | [Timing and model details](report.json)

The same Pi processed the video directly and through a USB webcam pointed at the laptop screen. All five signs are visible in the street footage. Neither run reported a sign during the scored street interval. During the cropped replays, the direct run reported all five expected labels. The webcam reported pedestrian crossing, no entry and stop.

| Section | Input | Frames processed | Output FPS | Median processing time | Frames with a sign label |
| --- | --- | ---: | ---: | ---: | ---: |
| Normal driving | File | 167 | 2.867 | 310.2 ms | 0 |
| Normal driving | Webcam | 332 | 5.715 | 159.45 ms | 0 |
| Slow close-ups | File | 102 | 3.670 | 245.5 ms | 97 |
| Slow close-ups | Webcam | 153 | 5.493 | 164.6 ms | 16 |

![Five examples of Pi detections during the direct-file close-up replays](Pi-replay-detections.jpg)

Each example shows a logged detection from the replay. The percentage is the model's confidence in that box. The counts above include repeated detections and any false positives.

## Video source

A. Rasouli, I. Kotseruba, T. Kunic and J. K. Tsotsos. [PIE, York University](https://data.nvision2.eecs.yorku.ca/PIE_dataset/), ICCV 2019. [Set 04, video 0004](https://data.nvision2.eecs.yorku.ca/PIE_dataset/PIE_clips/set04/video_0004.mp4). See the [PIE license](LICENSE-PIE.txt). The complete demo stores the tested file at `data/toronto-five.mp4`.

The first 60 seconds are full-width daytime driving excerpts at normal speed, with cuts between source intervals 0-12, 24-48, 56-68 and 383-395 seconds. The final 30 seconds replay five moving crops at quarter speed. Each replay uses 1.5 seconds from that same recording. No signs, text or prediction boxes were added to the test video. Both Pi runs used the same 640 x 360 video at 15 FPS.

![Five signs with street and replay timestamps](Toronto-signs.jpg)

| Sign visually confirmed | Street view | Replay | Detail |
| --- | --- | --- | --- |
| Pedestrian crossing | 00:05.53 | 01:05 | Yellow pedestrian sign on the right beside MAXIMUM 40 |
| Speed limit | 00:21 | 01:11 | MAXIMUM 30 on the right |
| No entry | 00:32 | 01:17 | Red disk with white bar on the left at Augusta Ave and Wales Ave |
| Stop | 00:45.53 | 01:21 | STOP on both sides of the street |
| Yield | 00:58 | 01:29 | Small inverted red and white triangle on the left |

## Measurements

The Pi 3 ran the same NCNN model at 256 x 160 in both modes. For each section the summary omits a second at each edge, giving time windows [1,59) and [61,89) seconds. The Pi used the latest available frame, so the two runs sampled different instants. The file decoder supplied 10 Hz. The USB webcam was set to 30 Hz.

The class columns in the summary count processed frames containing a reported label. Multiple signs may appear in one frame. Counts include any false positives. The model labels speed limits as a category. The numbers 30 and 40 are visual observations. The selected footage is a targeted demo without exhaustive ground-truth annotation.

[file.csv](file.csv) and [camera.csv](camera.csv) record the individual outputs. [sign-boxes.csv](sign-boxes.csv) lists the sign predictions in the scored intervals. [report.json](report.json) retains timing, hashes, synchronization, and aggregate measurements. No webcam imagery is included.

## Additional checks

[The target window table](target-windows.csv) counts the frames carrying each expected label inside its own close-up replay only. The summary also counts predictions made outside that sign's replay. Predictions can repeat or be incorrect. [Pi replay examples](Pi-replay-detections.jpg) show actual logged direct-file boxes drawn on the corresponding video frames. Their percentages are model confidence scores.

[Individual checks](full-frame-check.json) used five selected uncropped frames on the Pi at 640 x 384 without temporal tracking. These were independent still-image checks outside both timed runs. At 00:32 the detector reported the speed limit on the right and missed the no-entry sign on the left.

[Earlier drive comparison](../drive-comparison/)
