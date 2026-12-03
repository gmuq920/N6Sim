# N6Sim — an STM32N6 NPU emulator on your Android phone

**Prototype edge-AI vision apps for the STM32N6 without owning the board.**

N6Sim runs ST model-zoo models on an Android phone's camera, but makes the phone
*behave like an STM32N6570-DK*: the same model, the same inference latency the real
NPU achieves, the same RAM limit, and a fixed camera frame rate. You get a live,
hand-held demo of what the board would do, with numbers you can trust.

<p align="center">
  <img src="docs/n6sim_demo.gif" width="300" alt="N6Sim running person detection on a street">
</p>

*Person detection (ST YOLOX-nano, 256×256) on a Motorola razr 50s, emulating the N6 at 30 fps.
Board latency 9.42 ms (ST measured), phone 7–8 ms, padded to ~9.6 ms.*

---

## Why

The STM32N6 brings a 600 GOPS NPU to a microcontroller, but development boards are
expensive and hard to get. Cloud benchmarks (ST Edge AI Developer Cloud) give you a
latency number, but you can't point a cloud benchmark at a person and watch it react.

Almost everyone has an Android phone with a camera, an IMU and a microphone.
N6Sim uses the phone as a **behavioural stand-in** for the board.

## How it works

The phone runs the model on its own CPU (LiteRT), then enforces the board's limits:

| Rule | What it does |
|---|---|
| **1. RAM budget** | Models whose activation RAM exceeds the board's 4.2 MB are refused. |
| **2. Latency padding** | The phone never answers faster than the board. If the phone takes 7 ms and the N6 takes 9.42 ms, the result is held back until 9.42 ms. |
| **3. Frame-rate cap** | Camera locked to 30 fps; frames the board's pipeline couldn't deliver are dropped (using sensor timestamps). |

Latency numbers come from ST's published benchmarks
(STM32N6570-DK, NPU/MCU, ST Edge AI Core 4.0.0).

Things the board does in dedicated hardware (camera ISP, resizing) are timed
separately and **excluded**. Post-processing (box decoding, NMS), which runs on the
board's Cortex-M55 rather than the NPU, is also shown separately.

## Measured on a Motorola razr 50s (Dimensity 7300X)

| Model | Input | N6 latency (ST) | Phone inference | Emulated | FPS |
|---|---|---|---|---|---|
| MobileNetV2 0.35 (classification) | 224×224 | 8.68 ms | ~5 ms | ~8.9 ms | 30 |
| ST YOLOX-nano d033 w025 (person detection) | 256×256 | 9.42 ms | ~7 ms | ~9.6 ms | 30 |

The ~0.2 ms gap between "N6 latency" and "Emulated" is `Thread.sleep` overshoot.

## What it can and can't emulate

| Aspect | Fidelity |
|---|---|
| Model outputs, user-perceived latency, frame rate | ✅ Matches the board |
| RAM limit, int8 models | ✅ Enforced |
| Camera image quality (noise, dynamic range) | ⚠️ Phone camera is better than a cheap module; accuracy will look optimistic |
| Power consumption, heat | ❌ Not emulated (can only be estimated from ST's 3 TOPS/W figure) |
| Interrupts, DMA, peripheral timing, firmware | ❌ Not emulated |

**N6Sim is for prototyping and demos. Final performance validation still needs a real
board (or ST Edge AI Developer Cloud).**

## Using the app

- **Model button (top):** switch between person detection and classification.
- **− / +:** adjust the detection confidence threshold live (default 0.90).
- **White square:** the center crop the board actually sees.
- **Tap the stats panel:** switch phone threads (1 / 2 / 4) to compare.

Panel fields:

| Field | Meaning |
|---|---|
| Board | Inference time on the real N6 (ST measured) |
| Phone (pre / infer) | Time the phone actually spent |
| Emulated | What the user experiences (padded to the board latency) |
| Post-proc | Decoding + NMS (board CPU, not padded) |
| Camera | Frames actually delivered by the camera |

## Build

1. Open the project in Android Studio (Panda 4 or newer), compileSdk 37, minSdk 26.
2. Connect an Android phone with USB debugging enabled.
3. Press ▶ Run.

## Project structure

```
app/src/main/java/com/michael/n6sim/
  DeviceProfile.kt   Board profiles and model specs (latency, RAM, input size)
  N6Emulator.kt      Runs a model and enforces the board's limits; YOLOX decoding + NMS
  MainActivity.kt    CameraX pipeline, frame-rate cap, overlay and stats panel
app/src/main/assets/ Models and labels
```

To add a board, add a `DeviceProfile`. To add a model, add a `ModelSpec` with the
latency and RAM figures from ST's benchmark tables.

## Roadmap

- [ ] Camera degradation (noise, low dynamic range) to match real camera modules
- [ ] IMU and microphone inputs (activity recognition, audio events)
- [ ] Operator whitelist check against the N6 NPU
- [ ] Import latency/RAM from ST Edge AI Developer Cloud results
- [ ] Validation: compare emulated vs. real-board results on several models

## Models and licenses

| File | Source | License |
|---|---|---|
| `mobilenetv2_a035_224_int8.tflite` | [ST model zoo](https://github.com/STMicroelectronics/stm32ai-modelzoo) (public pretrained, ImageNet) | Apache 2.0 |
| `st_yoloxn_d033_w025_256_int8.tflite` | ST model zoo (ST pretrained, COCO person) | ST SLA0044 |
| `imagenet_labels.txt` | [pytorch/hub](https://github.com/pytorch/hub) | BSD-3-Clause |

Each model file keeps its own license, listed above. ST-pretrained models are covered
by ST's [SLA0044](https://github.com/STMicroelectronics/stm32ai-modelzoo/blob/main/object_detection/LICENSE.md);
please read it before reusing them.

## License

The source code of this project is released under the [MIT License](LICENSE).
The MIT license applies to the code only, not to the model files.

STM32 and STM32N6 are trademarks of STMicroelectronics. This project is not
affiliated with or endorsed by STMicroelectronics.

## Author

Muqi Gong
