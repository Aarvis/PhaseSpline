# FrameLine: local episode annotation workflow

Inspect source-frame video, mark checkpoint/transition segments, edit progress
inside a segment, and save checkpoint JSON for downstream training.
This component lives inside the PhaseSpline repository; it is not an independent
Git repository. Local changes to the viewer and helper remain separate from training code.

## Input and output contract

| Input | Where supplied | Output |
| --- | --- | --- |
| Local episode MP4 | Open video / drag and drop | Browser view without changing source frames |
| Ordered labels or saved checkpoints | Load JSON | Editable labeled segments |
| Origami episode tree | FRAMELINE_ROBOT_ORIGAMI_DATASET_ROOT | Origami catalog and persistent annotation session |
| Segment bounds and progress edits | Timeline/editor | checkpoints.json with source-frame intervals and progress |
| Session state | Local helper | .frameline_sessions; not a model checkpoint |

The origami helper uses head-left video and episode meta.json. Manual mode can
load one already annotated episode without starting a new dataset sampling session.

## 1. Install

Requires Node >=22.13.0 as specified in package.json, npm, and FFmpeg/ffprobe on PATH.

~~~text
npm ci
~~~

Use the lockfile; do not regenerate it merely to start the viewer.

## 2. Select the dataset and start

PowerShell:

~~~powershell
$env:FRAMELINE_ROBOT_ORIGAMI_DATASET_ROOT = "E:/Robot-Origami-Challenge/Competition_Paper_Reprocessed_Dataset"
$env:FRAMELINE_ROBOT_ORIGAMI_EPISODES_PER_SEASON = "5"
npm run dev
~~~

Unix shell:

~~~bash
FRAMELINE_ROBOT_ORIGAMI_DATASET_ROOT=/path/to/episodes-parent npm run dev
~~~

Open http://localhost:3000 in Chrome. The npm launcher starts the app and local
media/session helper. Opening a different port can break the helper's configured
localhost:3000 CORS contract. start-viewer.bat is a convenience wrapper on Windows.
Do not run a second copy on the same ports.

## 3. Load an existing origami episode

Use the origami workflow on the opening screen for the configured episode catalog,
or Open video and select episodes/<uid>/videos/head_left.mp4 in manual mode.
Load its labels/checkpoints.json or labels/transfer_checkpoints.json with Load JSON.
Use the file matching the episode and source frame count; do not load another
episode's boundaries just because its fold sequence is similar.

The optional public/origami-segment-labels.json contains the local origami label
template. It must be present when the selected UI path requests it. The LeHome
sampling session and FRAMELINE_DATASET_ROOT belong to the separate garment workflow.

## 4. Annotate checkpoints and transitions

1. Load the ordered label vocabulary.
2. Choose Annotate mode and select a segment.
3. Scrub to the segment's exclusive end and press Enter to commit.
4. Continue through contiguous progress and transition segments.
5. Inspect completed boundaries and their associated image frames.
6. Save checkpoints.json and confirm the destination before leaving the episode.

Source frames are zero-based. Saved segments use start_frame and
end_frame_exclusive, avoiding gaps/overlaps between adjacent segments.
The file also contains video/frame metadata and progress information.

## 5. Edit progress inside a segment

Use Progress Edit for piecewise progress changes and retries. Select the completed
segment, add/drag its progress control points, and commit with Enter. Inspect how
the direction changes relate to the video before exporting a training target.
This does not alter the source video or robot trajectory.

## Main controls

| Control | Purpose |
| --- | --- |
| Left/Right | Source-frame step; holding accelerates navigation |
| Jump to frame | Exact frame selection |
| S / A / P | Scrub / Annotate / Progress Edit |
| Space | Playback in Scrub; progress direction behavior in annotation mode |
| Enter | Commit current boundary/progress edit |
| Ctrl+Z / Ctrl+Y | Undo/redo |
| Shift / Ctrl while dragging a progress point | Constrain vertical/horizontal edits |

## 6. Verify and hand off

Check frame count/FPS, label order, full episode coverage, exclusive endpoints and
progress at retries. Save labels/checkpoints.json under the correct processed episode.
Use manual references for DTW; keep transferred labels distinguishable from manual
ground truth. This tool does not run DTW or train a planner.

## Development and troubleshooting

~~~text
npm run build
npm test
npm run lint
~~~

- Blank video: check FFmpeg and codec support; the helper may prepare a compatible copy.
- UI loads but no dataset: inspect the helper terminal and configured dataset root.
- JSON fails: compare its frame count and labels with the loaded video.
- Local-file privacy: manual files are handled locally, while helper dataset mode
  deliberately persists annotations/session state on this machine.
- A port conflict is not fixed by changing the UI URL alone; stop the duplicate
  process and keep app/helper configuration aligned.

## How to use this guide

Run the workflow in order, not every Python file. All example paths in angle brackets
are placeholders. Run commands from this component's root unless stated otherwise.
Python commands with slash-separated relative paths work in PowerShell and a Unix shell.

- [Script/module reference](docs/SCRIPT_REFERENCE.md): source entry points, purpose, CLI arguments and top-level APIs.
- [Config reference](docs/CONFIG_REFERENCE.md): every included configuration and its actual current keys/values.
- [Previous README](docs/README_BEFORE_WORKFLOW.md): preserved original setup and historical notes.

Commands were checked against source and parsers. Full training, full dataset builds,
model restoration and robot services were not executed to write this documentation.
