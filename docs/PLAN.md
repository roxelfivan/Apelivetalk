# TalkingPortraitMLX

Local talking portrait: Ampixa talkinghead for speech modes; FasterLivePortrait-MLX for head-only.

## Architecture

```mermaid
flowchart TD
  src["source photo"]
  audio["speech WAV"]
  driving["driving video"]
  orch["TalkingPortraitPipeline"]
  avatar["TalkingHeadStage Avatar Core ML"]
  flp["MotionStage LivePortrait"]
  out["output.mp4"]

  src --> orch
  audio --> orch
  driving --> orch
  orch -->|"motion_lip or lip_only"| avatar
  orch -->|"motion"| flp
  avatar --> out
  flp --> out
```

| Mode | Engine |
| --- | --- |
| `motion_lip` | `Avatar(photo).speak(audio, head_motion=cfg)` |
| `lip_only` | `Avatar(photo).speak(audio, head_motion=0)` |
| `motion` | LivePortrait from driving video |

Weights: `checkpoints/talkinghead/` (`AMPIXA_TH_WEIGHTS`) + optional `liveportrait_mlx/`.

## Out of scope

Video dubbing via `Avatar(video)` until Ampixa marks it ready.
