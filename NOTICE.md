# Notices

TalkingPortraitMLX is MIT-licensed. It will adapt and/or vendor code and
model-loading logic from the following projects. Those copyrights and licenses
remain in force. Later phases will copy provenance comments into adapted files.

## Code

| Source | License | Role |
| --- | --- | --- |
| [ivanfioravanti/fasterliveportrait-mlx](https://github.com/ivanfioravanti/fasterliveportrait-mlx) | MIT | LivePortrait / JoyVASA MLX motion stage |
| [warmshao/FasterLivePortrait](https://github.com/warmshao/FasterLivePortrait) | MIT | Upstream LivePortrait pipeline |
| [KwaiVGI/LivePortrait](https://github.com/KwaiVGI/LivePortrait) | MIT | Original LivePortrait research code |
| [dahai80/musetalk-mlx](https://github.com/dahai80/musetalk-mlx) | Apache-2.0 | Face crop, paste-back, offline infer patterns |
| [dahai80/fusion-mlx](https://github.com/dahai80/fusion-mlx) `fusion_mlx/video/musetalk_mlx` | Apache-2.0 | UNet / VAE / Whisper MLX neural core (vendored in `lipsync/neural`) |
| [TMElyralab/MuseTalk](https://github.com/TMElyralab/MuseTalk) | MIT | Original MuseTalk blending and crop conventions |

This repository does **not** vendor LiveKit, fusion-mlx video-generation
(PuLID / LatentSync), or a full PyTorch runtime.

## Models

Model files are **not** shipped in this git tree. They are downloaded locally
from Hugging Face into the machine cache:

| Repo | Notes |
| --- | --- |
| `ivanfioravanti/FasterLivePortrait-MLX-weights` | LivePortrait + JoyVASA MLX `.npz` |
| `mlx-community/MuseTalk-1.5-fp16` (or q4 / q8) | MuseTalk UNet, VAE, Whisper encoder |

Model licenses may differ from this repository's MIT license. Check each
Hugging Face model card and the original research releases before commercial
use.

## Apache-2.0 notice

Portions adapted from dahai80/musetalk-mlx and dahai80/fusion-mlx are licensed
under the Apache License, Version 2.0. You may obtain a copy of the License at
http://www.apache.org/licenses/LICENSE-2.0
