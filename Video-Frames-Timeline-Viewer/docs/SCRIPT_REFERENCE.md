# Script and module reference

Read statically from the current local source. This catalog does not execute commands or load weights. Source defaults are not recovered historical run configurations. Internal modules are not commands to run one after another.

## app/chatgpt-auth.ts

[Source](../app/chatgpt-auth.ts)

Application support source; follow its imports from the UI or local helper.

## app/globals.css

[Source](../app/globals.css)

Viewer and timeline presentation styles.

## app/layout.tsx

[Source](../app/layout.tsx)

Application support source; follow its imports from the UI or local helper.

## app/page.tsx

[Source](../app/page.tsx)

Video viewer UI, checkpoint segments, timeline and progress editing.

## db/index.ts

[Source](../db/index.ts)

Application support source; follow its imports from the UI or local helper.

## db/schema.ts

[Source](../db/schema.ts)

Application support source; follow its imports from the UI or local helper.

## drizzle.config.ts

[Source](../drizzle.config.ts)

Application support source; follow its imports from the UI or local helper.

## eslint.config.mjs

[Source](../eslint.config.mjs)

Application support source; follow its imports from the UI or local helper.

## examples/d1/app/api/notes/route.ts

[Source](../examples/d1/app/api/notes/route.ts)

Application support source; follow its imports from the UI or local helper.

## examples/d1/db/schema.ts

[Source](../examples/d1/db/schema.ts)

Application support source; follow its imports from the UI or local helper.

## next.config.ts

[Source](../next.config.ts)

Application support source; follow its imports from the UI or local helper.

## postcss.config.mjs

[Source](../postcss.config.mjs)

Application support source; follow its imports from the UI or local helper.

## scripts/export_random_checkpoint_snips.py

[Source](../scripts/export_random_checkpoint_snips.py)

Export top-view MP4 snippets for one random checkpointed human and sim episode.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** episode_stem, episode_chunk, sanitize, load_fps, find_checkpoint_files, episode_index_from_checkpoint, parquet_path, validate_segments, write_segment_mp4, export_dataset, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| json.load(handle) |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| json.dump(summary, handle, indent=2) |
| json.dump(summaries, handle, indent=2) |

| Argument | Behavior / source default |
| --- | --- |
| --output | required=True; type=Path |
| --seed | type=int; default=None |

## scripts/extract-episode-video.py

[Source](../scripts/extract-episode-video.py)

Support implementation. The top-level APIs below identify its responsibilities; see the workflow README for when it is used.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** inspect_episode, extract_video, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

No direct file/model read site was identified statically. This module receives its tensors/configuration from its caller; see the top-level API and workflow.

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

No direct artifact write site was identified statically. Follow the workflow entry point for checkpoint/export destinations; delegated helpers may perform the writes.

## scripts/run-local.mjs

[Source](../scripts/run-local.mjs)

Local helper and app launcher: media conversion, dataset catalog, annotation sessions and file persistence.

**Environment inputs:** FRAMELINE_DATASET_ROOT, FRAMELINE_HUMAN_DATASET_ROOT, FRAMELINE_ROBOT_ORIGAMI_DATASET_ROOT, FRAMELINE_ROBOT_ORIGAMI_EPISODES_PER_SEASON, FRAMELINE_SESSION_ROOT, FRAMELINE_SIM_DATASET_ROOT.

## tests/rendered-html.test.mjs

[Source](../tests/rendered-html.test.mjs)

Viewer behavior/rendering verification.

## vite.config.ts

[Source](../vite.config.ts)

Application support source; follow its imports from the UI or local helper.

**Environment inputs:** CODEX_SANDBOX, MINIFLARE_REGISTRY_PATH, WRANGLER_LOG_PATH, WRANGLER_WRITE_LOGS.

## worker/index.ts

[Source](../worker/index.ts)

Application support source; follow its imports from the UI or local helper.
