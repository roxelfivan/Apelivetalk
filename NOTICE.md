# Notices

TalkingPortraitMLX is MIT-licensed. It adapts and/or depends on the following
projects. Those copyrights and licenses remain in force.

## Code

| Source | License | Role |
| --- | --- | --- |
| [Ampixa/talkinghead](https://github.com/Ampixa/talkinghead) | Apache-2.0 | Primary speech talking-head (`Avatar` / Core ML) |
| [ivanfioravanti/fasterliveportrait-mlx](https://github.com/ivanfioravanti/fasterliveportrait-mlx) | MIT | Optional LivePortrait head-only motion stage |
| [warmshao/FasterLivePortrait](https://github.com/warmshao/FasterLivePortrait) | MIT | Upstream LivePortrait pipeline |
| [KwaiVGI/LivePortrait](https://github.com/KwaiVGI/LivePortrait) | MIT | Original LivePortrait research code |

Ampixa talkinghead is derived from Ditto (Apache-2.0) and LivePortrait / S2G-MDDiffusion (MIT); see Ampixa’s `NOTICE`.

## Models

Model files are **not** shipped in this git tree. Prefetch locally:

| Repo | Notes |
| --- | --- |
| `ampixa/talkinghead` | `common/` + `coreml/` + desktop `web/*.onnx` (~284 MB Apple silicon) |
| `ivanfioravanti/FasterLivePortrait-MLX-weights` | LivePortrait + JoyVASA MLX (head-only mode) |

Model licenses may differ from this repository's MIT license. Check each
Hugging Face model card before commercial use.

## Apache-2.0 notice

Ampixa talkinghead is licensed under the Apache License, Version 2.0.
http://www.apache.org/licenses/LICENSE-2.0
