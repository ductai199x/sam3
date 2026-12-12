# Optimized video tracking (SAM 3.1) in this fork

Status 2026-12-11. Branch `optimized-video-tracking` (made from `merge-local-fixes`), merged into `main` and pushed.
This is the working prototype, moved into the package `sam3` as a library with a settings API.
SAM 3.1's weights and thresholds are not changed. All thresholds are read from the built model, or are the
values that SAM 3.1's builder sets (detection score 0.4, NMS 0.1 in `cached_image_model.py`).

## 0. Failures and limits first

A. Full run (section 11): 142.2 video frames per second end to end on 8 H200, the target was 150. NOT reached.
B. The same frames give slightly different detections from run to run of the full streaming run (camera 1:
   1,039,417 and 1,039,307 detections with the same job plan). Cause not found. The 8 x 64 test of section 4 is
   bit-equal from run to run.
C. The retry after an out-of-memory error (smaller jobs, fewer streams) is in the code but was not forced in a test.

1. The cached front with the cache policy `most_changed` (all numbers of sections 3 to 7) finds an object that
   comes into view LATE: 20 to 52 frames after the original front in the case of section 6, and one prompt
   ("child foot") not at all in 95 frames. Cause and fix: section 10 (2026-12-11). The default policy is now
   `presence_and_candidate_refresh`: on 8 windows of 600 frames it misses 1.87 % of the object-frames that the
   same tracker finds on the original front (`most_changed`: 3.93 %; our front without cache: 0.68 %), and the
   front takes 25.6 ms per frame in place of 20.5 ms. The numbers of sections 3 to 7 are NOT measured again
   with the new policy. The 0.38 % of section 4 has the cached front in its reference, so it does not show
   this error.
2. The ids that start at segment borders (12 in the test of section 5) are this effect, not an error of the join:
   a new segment computes all tokens on its first frame and finds the objects that the running segment did not
   find yet. No join rule makes the output closer to one continuous segment (section 6: the tested rules and a
   longer overlap are worse or not better). The join is not changed.
3. ERROR in the first version, fixed: the two workers of `VideoMasks` for GPUs 0 and 3 ran both on GPU 0 (seen
   in nvidia-smi). The GPU was set inside the worker function and that had no effect (the exact reason is not
   checked). Now the GPU is set in the environment that the worker process starts with. The "GPUs 0 and 3"
   times of section 5 are two workers on GPU 0. Checked after the fix with the GPU id of each worker (section 7).
4. An object that the earlier segment has and the later segment does not find ends at the border (3 objects in
   the test of section 6: 1 person, 2 hands). A new segment starts an object only from detection score 0.65; the
   running segment keeps it from memory. The join cannot give masks that no segment has.
5. Mask output at video size and polygons: one smoke test only (section 5). The video-size masks are made at
   1008 x 1008 (SAM 3.1's overlap rule) and then resized to the video size (bilinear, threshold 0.5). This path
   has no comparison with SAM 3.1's own output at video size.
6. Preset "original" (SAM 3.1's own sessions): one smoke test only (1 segment, 16 frames, 14 prompts: it runs,
   979 ms per video frame with the start-up of each session in it). Its result is not compared with a reference.
7. `decord` (the NVDEC build) and `kernels` are NOT in this fork's pyproject. They come from the environment
   (the RAISE-AI research env has both). Not added, because this fork is not a uv project.
8. Replaced (section 11): workers write one polygon file per segment, the join reads them; masks are traced at
   1008 x 1008 and stored as polygons with points in source video pixels (4K), about 0.9 KB per detection.
9. The prototype's equality checks (CHECK_MEMORY, CHECK_EXACT_FIXES) are not in the library. The library results
   are bit-equal to the prototype's saved results (section 4), so the prototype's checks hold for this code.
10. Cut from the library (they failed or gave no gain in the prototype): refresh tile, stored keys, staggered full
   passes, compiled fuser, memory per object, CUDA graphs, memory every 2nd frame, fewer memory frames, output
   at 288 only, the session / cheap-tracker / detection-tracker modes of the front file.
11. Sections 3 to 10: GPUs 0, 3, 7 of h200-1. Section 11: all 8 GPUs (Tai's permission for the full run).

## 1. What is where

| File | What |
|---|---|
| `sam3/cached_image_model.py` | The front. `CachedImageModel`: SAM 3.1's image model one time per frame for all streams and prompts. Front "original" = exactly as SAM 3.1 runs it. Front "cached" = token cache (trunk blocks, fusion encoder), geometry encoder one time per frame, mask head for the best queries, compiled heads. Output: detections, masks, the two necks for the tracker. |
| `sam3/batched_tracker.py` | `BatchedTracker`: SAM 3.1's tracker network (memory attention, mask decoder, memory encoder, interactive mask head) for all buckets in one step. Region memory attention, memory encoder on tiles, used-length attention (FlashAttention 3 from the kernels hub cache), channels-last, batched reconditioning, the exact fixes. |
| `sam3/batched_tracking_rules.py` | `BatchedTrackingRules`: SAM 3.1's rules (association, hotstart, reconditioning, occlusion suppression, confirmation, output) as tensor operations for all (stream, prompt) pairs. |
| `sam3/video_masks.py` | `Settings` (every knob, 4 presets), `GpuRunner` (one GPU), `VideoMasks` (segments over many GPUs, one persistent worker process per GPU, GPU decode, id join, output file), `test_segments` (the 8 x 64 test). |
| `scripts/test_video_segments.py` | Runs `test_segments` for a preset; `--same a.pt b.pt` compares two saved results bit by bit. |
| `scripts/test_video_masks_on_gpus.py` | The short multi-GPU test of `VideoMasks`: throughput, stage times (`--stage-times`), borders. |
| `scripts/save_segment_runs.py` | Saves one continuous segment and the same frames as segments (before the join), for the test of the join. |
| `scripts/compare_join_with_continuous_run.py` | Joins the saved segments and compares them with the continuous segment (no GPU). |
| `scripts/trace_segment_start.py` | Per frame: the front's best score and the objects of the rules, for streams with different first frames. |

The front file changes the forward functions of the detector's modules of the video model it gets. One video
model serves one `CachedImageModel`.

## 2. API

```python
from sam3.video_masks import Settings, VideoMasks

settings = Settings.preset("fast", checkpoint="/path/sam3.1_multiplex.pt")
masks = VideoMasks(settings, gpus=[0, 3], prompts=["person", "hand", "table"])   # loads the models one time
result = masks.run("video.mp4", output="video_masks.pt")                         # all frames
result = masks.run("video.mp4", frames=range(3000, 3300))                        # some frames
masks.close()

result["masks"][(frame, "person", object_id)]     # packed bits uint8 (288, 36), or polygons
result["scores"][(frame, "person", object_id)]    # SAM 3.1's score of the object
result["borders"]                                 # per segment border: objects, ids that end, ids that start
result["frames_per_second"]
result["stage_seconds"]                           # main process: workers, results to this process, join, tables, write
masks.gpu_uuid                                    # the GPU each worker is on (compare with nvidia-smi)
```

More options of `run`: `segments=` (number of segments), `overlap=` (shared frames, default
`Settings.segment_overlap`), `keep_segments=True` (the result has the segments before the join),
`stage_times=True` (the workers time decode, front and tracker).

Unpack a mask: `sam3.video_masks.unpack_masks(packed[None], width)[0]` (bool, height x width).

Change one knob: `Settings.preset("fast", full_pass_every=24, mask_size="video", mask_format="polygons")`.

One GPU, frames already on the GPU: `GpuRunner(settings, prompts).track(chunks, steps, stream_count)`.

The 8 x 64 test:

```
CUDA_VISIBLE_DEVICES=0 python scripts/test_video_segments.py --video <video> --prompts "person,head,..." \
    --preset fast --checkpoint <sam3.1_multiplex.pt> --save result.pt
python scripts/test_video_segments.py --same result.pt other_result.pt
```

Presets:

| Preset | Front | Tracker |
|---|---|---|
| `original` | SAM 3.1's own | SAM 3.1's own video predictor and sessions (upstream code path, `use_fa3=False`) |
| `exact` | original | batched tracker, full memory attention, no other option |
| `fast` | cached, token share 0.25 | final tracker, full pass every 16 |
| `fastest` | cached, token share 0.25 | final tracker, full pass every 32 |

## 3. Knobs and their measured numbers

Test for all numbers: camera 1 of the pilot session, 8 segments x 64 frames x 14 prompts, one H200, ms per video
frame for all 14 prompts, mean of frames 16 to 63. "missed" / "extra" = against SAM 3.1's own tracker on the same
front. The numbers per knob are from the prototype's reports (the knob was added to the state before it).
The run-to-run spread of "missed" is not known (0.02 points = 3 object-frames).

| Knob (`Settings`) | Values | What it does | Measured |
|---|---|---|---|
| `front` | "original", "cached" | image model as SAM 3.1 runs it, or with the token cache | 72.0 ms; cached at share 0.25: 19.9 ms |
| `token_share` | 0 to 1 | cached front: share of the tokens computed again per frame | 0.25: final tracker 0.38 % missed, 55 extra (reference: SAM 3.1's tracker on the same cached front) |
| `queries_kept` | 8 | cached front: masks for this many best queries per (frame, prompt) | not measured alone |
| `compile_heads` | True | cached front: torch.compile of encoder, decoder, mask head | not measured alone |
| `tracker` | "batched", "sam31_sessions" | batched tracker, or SAM 3.1's own sessions | - |
| `memory_attention` | "full", "region" | full = SAM 3.1's attention on all tokens; region = tokens near the objects | full: 151.5 ms, 0.12 % missed, 16 extra. region: 77 ms, 0.29 %, 51 |
| `region_margin` | 4 | tokens added around the objects' masks | 4 is the tested value |
| `full_pass_every` | 16, 32 | frames between two full passes of a bucket | 16: 34.2 ms, 0.31 %, 57. 32: 31.5 ms, 0.32 %, 53 |
| `region_call_sizes` | tiers | query tokens and buckets per network call | no time change (40.1 against 40.2 ms) |
| `memory_on_tiles` | True | memory encoder's mask work on tiles near the objects (36 % of the tiles) | stage 41.2 -> 11.3 ms; maps differ 0.0625 at most; missed / extra not changed |
| `new_object_in_region`, `detections_in_region` | True | no full pass for a new object; detections join the region | together: 0.29 -> 0.34 % missed, 51 -> 56 extra; no time gain alone |
| `used_length_attention` | True | FlashAttention 3 with used lengths | tracker 56.3 -> 40.1 ms; 0.32 %, 56 |
| `channels_last` | True | channels-last convolution weights | 40.1 -> 39.0 ms |
| `batched_reconditioning` | True | interactive mask head one time per stream | 38.4 -> 37.1 ms; result not changed |
| `exact_fixes` | True | 11 exact fixes (`sam3.batched_tracker.EXACT_FIXES`) | 37.6 -> 35.6 ms; missed / extra not changed |
| `output_only_existing_objects` | True | output masks only for objects that exist | 35.6 -> 34.2 ms; same output |
| `candidates` | 16 | detections per pair that enter the rules | the test needed 7 |
| `spare_buckets` | 16 | tracker buckets above one per pair | the test used 92 of 128 |
| `streams_per_gpu` | 8 | segments per GPU batch | 8 in the 8 x 64 test |
| `segment_overlap` | 16 | frames two neighbour segments share | 16: 148 missed, 334 extra against one continuous segment; 32: 155, 260; 48: 424, 255 (section 6) |
| `shortest_segment` | 64 | no segment shorter than this | - |
| `decode_frames` | 16 | frames per stream per decode call | not measured |
| `mask_size` | "288", "video" | output mask size | smoke test only for "video" |
| `mask_format` | "packed_bits", "polygons" | output mask store | smoke test only for "polygons" |
| `checkpoint` | path | sam3.1_multiplex.pt | - |

## 4. Check: the library reproduces the prototype

Runs through the new library (`scripts/test_video_segments.py`), 8 x 64 test, each run alone on its GPU (GPU 0,
3 or 7 of h200-1, beside Tai's holder or server process). Compare: the prototype's `sam3_flicker_compare.py` with the
reference of the same front. "Equal to the prototype" = `--same` against the prototype's saved result: object ids
and masks of all 7,168 pair-frames.

| Run (library) | Reference | missed | extra | front ms | tracker ms | total ms | prototype | equal to the prototype's saved result |
|---|---|---|---|---|---|---|---|---|
| final tracker on the original front (`fast` + `front=original`, `token_share=1.0`) | SAM 3.1's tracker, original front | 0.31 % | 57 | 72.9 | 34.1 | 107.0 | 0.31 % / 57, tracker 34.2 | yes, 0 pixels differ |
| `exact` | SAM 3.1's tracker, original front | 0.12 % | 16 | 71.9 | 151.5 | 223.4 | 0.12 % / 16, tracker 151.5 | yes, 0 pixels differ |
| `fast` | SAM 3.1's tracker, cached front 0.25 | 0.38 % | 55 | 20.0 | 28.4 | 48.5 | 0.38 % / 55, total 48.1 | yes, 0 pixels differ |
| `fastest` | SAM 3.1's tracker, cached front 0.25 | 0.41 % | 61 | 19.8 | 26.1 | 45.9 | 0.41 % / 61, total 46.2 | yes, 0 pixels differ |

Counters equal to the prototype's logs in all runs (new objects, removed, reconditioned, buckets, tiles computed).

Stage times of the library runs, ms per video frame:

| Stage | final, original front | `fast` | `fastest` | `exact` |
|---|---|---|---|---|
| propagate | 20.5 | 15.6 | 13.4 | 101.9 |
| rules on the GPU | 0.7 | 0.6 | 0.6 | 0.9 |
| host read and reconditioning | 1.4 | 1.1 | 1.1 | 2.4 |
| memory encoding | 8.6 | 8.2 | 8.3 | 41.2 |
| new and removed objects, tables | 0.7 | 0.6 | 0.5 | 0.7 |
| output masks | 1.6 | 1.6 | 1.5 | 3.3 |

References: `sam31_cached_camera_1_share_1.0_original_front.pt`, `sam31_cached_camera_1_share_0.25.pt`.
Result files and logs: section 8.

## 5. Multi-GPU test of `VideoMasks`

Preset `fast`, GPUs 0 and 3, 2 streams per GPU, frames 3000 to 3299 of camera 1 (300 frames), 14 prompts, masks at
288 as packed bits. 4 segments of 87 frames, first frame places 0, 71, 142, 213 (16 shared frames).

| | run 1 (with compiling) | run 2 (same workers) |
|---|---|---|
| seconds | 57.4 | 24.0 |
| video frames per second (all 14 prompts, decode included) | 5.2 | 12.5 |

Model load: 24 s per worker (one time). Result: 6,697 masks, 60 objects (prompt, id). Run 1 and run 2 give the
same counts.

Borders (last shared frame; objects of all 14 prompts on that frame):

| Border after frame place | objects, earlier segment | objects, later segment | ids that end | ids that start |
|---|---|---|---|---|
| 86 | 15 | 14 | 1 | 0 |
| 157 | 20 | 20 | 0 | 0 |
| 228 | 24 | 34 | 1 | 11 |

Border 228: the 11 ids that start are prompts "child foot" (2), "feet" (3), "foot" (1), "shoe" (3), "sneaker" (2).
For "child foot", "feet", "shoe" and "sneaker" these are the first ids of the prompt in the whole run: the earlier
segments have no object of these prompts. They live 50 to 71 frames after the border. The cause: section 6.

Correction 2026-12-11: in this test both workers ran on GPU 0 (section 0, item 3). The times above are for two
workers with 2 streams each on ONE GPU. After the fix (one worker on GPU 0, one on GPU 3) the same 300 frames
with 2 streams per GPU take 16.2 s on warm workers (4 segments of 99 frames, overlap 32) = 18.5 video frames per
second. The join numbers of section 6 are the same in the runs before and after the fix.

Smoke test, masks at video size as polygons (GPUs 0 and 3, 2 streams per GPU, 128 frames, 1 run with compiling):
it runs. 2 segments of 72 frames, 2,188 masks at 1080 x 1920, 35 objects, 52.7 s; border: 15 / 15 objects, 1 id
ends, 1 id starts. I did not look at the polygons as pictures.

## 6. The join at segment borders: cause, test, result (2026-12-11)

### The test

Reference = ONE continuous segment over frames 3000 to 3299 of camera 1: the same preset `fast`, the same front,
the same tracker, no borders. Compared with it: the same frames cut into 4 segments (2 streams per worker). The
two runs differ only in the cut. Rules of the compare (as `sam3_flicker_compare.py`): per prompt and frame, an
object-frame is "missed" when the continuous run has an object and no joined object has IoU > 0.5 with it;
"extra" is the reverse. "id switch" = an object of the continuous run that maps to 2 or more joined ids. "merged
id" = a joined id that maps to 2 or more objects of the continuous run.

Tools: `scripts/save_segment_runs.py` (the continuous run and the segment runs, saved before the join),
`scripts/compare_join_with_continuous_run.py` (joins and compares, no GPU, 16 s),
`scripts/trace_segment_start.py` (per frame: the front's best score and the objects of the rules, for streams
with different first frames).

Checks of the test itself:
- Two continuous runs give the same result (0 missed, 0 extra).
- Segment 0 has the same first frame as the continuous run. On its frames (places 0 to 86): 3 missed, 2 extra of
  1,472 object-frames. This is the size of the difference from the batch (2 streams against 1).

### The cause (measured)

The cached front (token share 0.25) finds objects that come into view late. A new segment computes all tokens on
its first frame, so it finds them at once. The feet come into view at about frame place 204.

Frame place of the first object of the prompt:

| Prompt | original front, continuous | cached front, continuous | cached front, segment that starts at 213 |
|---|---|---|---|
| foot | 204 | 224 | 213 |
| feet | 204 | 236 | 213 |
| shoe | 204 | 244 | 213 |
| sneaker | 204 | 256 | 213 |
| child foot | 204 | none to the end (299) | 213 |

Best detection score of the cached front on frame place 213, the same video frame in two streams: the stream
that runs from place 142 gives foot 0.46, feet 0, shoe 0, sneaker 0, child foot 0 (0 = no detection). The stream
that starts on 213 gives 0.87, 0.86, 0.88, 0.88, 0.78. SAM 3.1 starts an object from 0.65. With the original
front the two streams give the same scores on that frame (0.87, 0.87, 0.88, 0.88, 0.78), and the running
stream has the objects.

Checked and not the cause:
- Tracker memory, hotstart, confirmation: the objects that a new segment has on its first frame are confirmed
  from its 2nd to 4th frame. That is inside the 16 shared frames. The running segment has no object because
  its front gives no detection above 0.65, not because of a rule.
- The mask match and its IoU threshold: on the 3 borders, each object on the shared frames that has an object
  of the other segment at the same place is joined. The objects with no partner have no mask overlap with any
  object of the other segment (best IoU 0): 11 of the later segment at border 3 (the feet prompts), 3 of the
  earlier segments (1 person at border 1, best IoM 0.19; 1 hand at border 2 and 1 hand at border 3, IoM 0).

### Results against the continuous run (6,511 object-frames)

| Segments | Rule for a later object with no partner | frames tracked for 300 | missed | extra | id switches | merged ids | ids that start / end at borders |
|---|---|---|---|---|---|---|---|
| overlap 16 | new id after the shared frames (the join before and now) | 348 (+16 %) | 148 (2.27 %) | 334 | 6 | 7 | 12 / 2 |
| overlap 16 | dropped when it is on the last shared frame | 348 | 587 (9.02 %) | 90 | 3 | 4 | 1 / 2 |
| overlap 16 | dropped when it is on a shared frame | 348 | 587 (9.02 %) | 90 | 3 | 4 | 1 / 2 |
| overlap 32 | new id after the shared frames | 396 (+32 %) | 155 (2.38 %) | 260 | 4 | 4 | 7 / 3 |
| overlap 32 | dropped (the two rules give the same) | 396 | 371 (5.70 %) | 192 | 4 | 4 | 2 / 3 |
| overlap 48 | new id after the shared frames | 444 (+48 %) | 424 (6.51 %) | 255 | 7 | 1 | 1 / 11 |
| overlap 48 | dropped (the two rules give the same) | 444 | 424 (6.51 %) | 255 | 7 | 1 | 1 / 11 |

The continuous run has 1 id that starts on these frame places (2 for overlap 48) and 0 that end.
Of the 334 extra object-frames at overlap 16, 247 are the feet prompts (the objects of the table above: the
joined output has them from place 229, the continuous run from places 224 to 256 or not at all). Of the 148
missed, 74 are hands, 28 face, 27 person (the person of border 1: the new segment finds it at place 118, with a
new id).

The same runs against the same tracker on the ORIGINAL front, one continuous segment (7,086 object-frames):

| Run (cached front) | missed | extra | id switches | merged ids |
|---|---|---|---|---|
| continuous | 726 (10.25 %) | 151 | 6 | 9 |
| overlap 16, new id | 520 (7.34 %) | 131 | 4 | 5 |
| overlap 16, dropped | 1,201 (16.95 %) | 129 | 4 | 5 |
| overlap 32, new id | 692 (9.77 %) | 222 | 9 | 8 |
| overlap 48, new id | 905 (12.77 %) | 161 | 15 | 7 |

### Result

- The join is not the cause and is not changed: the earlier segment gives the shared frames, the ids are joined
  by the sum of the mask IoU over all shared frames, and a later object with no partner gets a new id on the
  first frame after the shared frames.
- The rule "drop a later object with no partner" removes most ids that start at borders (12 -> 1). It makes the
  output worse: 148 -> 587 missed against the continuous run, because the continuous run finds the same objects
  some frames later. It is in `join_segments(new_ids_not_on=...)` for the test only. Default: off.
- A longer overlap is not better: 32 gives 155 missed / 260 extra, 48 gives 424 / 255 (16: 148 / 334). Cost:
  the overlap frames of each border are tracked two times (348, 396, 444 tracked frames for 300 in this test;
  with long segments an overlap of 16 costs 16 frames per segment). The result changes with the frame on which
  a segment starts, because that frame gets a full front pass. `segment_overlap` stays 16.
- The segment run is nearer to the original front than the continuous run is (520 against 726 missed), for the
  same reason.
- Open, Tai's decision: the late detection of the cached front. Not tested: a full front pass every N frames, a
  larger token share.

## 7. Throughput: `fast`, 8 streams per GPU, GPUs 0 and 3 (2026-12-11)

Preset `fast`, through `VideoMasks`, one worker per GPU (checked: the GPU id each worker reports is the id that
nvidia-smi gives for GPU 0 and GPU 3), 8 streams per GPU, frames 3000 to 4023 of camera 1 (1,024 video frames),
14 prompts, masks at 288 as packed bits, decode on the GPU included. 16 segments of 79 frames (16 shared
frames), so 1,264 frames are tracked for 1,024 video frames. Each GPU also holds Tai's 31 GB holder process (it
shows 0 % load). `scripts/test_video_masks_on_gpus.py --streams-per-gpu 8 --frames 1024 --runs 2 --stage-times`.

| | run 1 (with compiling) | run 2 (same workers) | run 3 (with stage times and file write) |
|---|---|---|---|
| seconds, tasks sent to all results back | 48.4 | 35.0 | 37.0 |
| video frames per second, 2 GPUs | 21.2 | 29.2 | 27.7 |
| seconds with join, result tables, file write | 49.6 (no write) | 36.1 (no write) | 39.6 |
| video frames per second with these | 20.7 | 28.4 | 25.9 |
| GPU 0: tracked frames per second (632 frames) | 13.2 | 18.4 | 17.4 |
| GPU 3: tracked frames per second (632 frames) | 15.0 | 20.6 | 18.9 |

Model load: 27.5 s (GPU 0) and 27.3 s (GPU 3), one time, the two workers load at the same time.
Result: 22,497 masks, 105 objects (prompt, id), the same in the 3 runs.

Stage times, run 3 (the workers wait for the GPU after each stage, so this run is 2 s slower than run 2):

| Stage | GPU 0, seconds | GPU 3, seconds | share of the worker (GPU 0 / GPU 3) |
|---|---|---|---|
| decode (opens 8 readers, seeks to the first frame of each segment, decodes to 1008 x 1008) | 9.0 | 8.8 | 25 % / 26 % |
| front | 13.1 | 13.0 | 36 % / 39 % |
| tracker with rules and output masks | 13.2 | 11.1 | 36 % / 33 % |
| other (the rest of the worker's time, not split) | 1.0 | 0.6 | 3 % / 2 % |
| worker in all | 36.4 | 33.5 | |

Main process, run 3: open the video 0.29 s, wait for the slowest worker 36.4 s, results from the workers to the
main process 0.64 s, join 0.66 s, result tables 0.03 s, file write 1.62 s (`.pt`, 22,497 masks).

What limits it:
- The workers are 92 % of the run (36.4 of 39.6 s). The run ends with the slowest worker: GPU 0 has the
  segments with more objects (256 new objects against 195).
- In a worker no single stage limits: front 36 to 39 %, tracker 33 to 36 %, decode 25 to 26 %. Per tracked
  frame: front 20.7 ms, tracker 17.6 to 20.9 ms, decode 13.9 to 14.2 ms.
- The decode time has the opening of the readers and the seek in it. I did not measure these apart. With 79
  frames per segment they count more than they will with long segments.
- Join and file write are 2.3 s (6 %). They run in the main process after the workers.
- The overlap costs 23 % here (1,264 tracked frames for 1,024), because the segments are short. With long
  segments it is 16 frames per segment.

For the record, the same test before the GPU fix (two workers with 8 streams each, both on GPU 0): 61.1 s,
16.7 video frames per second in run 2.

## 8. Files of the check (temporary, h200-1)

All files of this section were DELETED at the clean-up of 2026-12-11. The text stays as the record of what was run.

- Results: `/dev/shm/raiseai_room/tmp/sam3_flicker/sam31_cached_camera_1_share_1.0_library_final_tracker_original_front.pt`,
  `..._share_1.0_library_exact_original_front.pt`, `..._share_0.25_library_fast.pt`, `..._share_0.25_library_fastest.pt`,
  `library_two_gpus_300_frames.pt`. Note: the 4 library files match the compare script's file pattern. Give the
  compare script the file names, or it reads them with all other runs (two runs with the same label hide each other).
- Logs: `/dev/shm/raiseai_room/tmp/library_*.log`.
- Start scripts: `/dev/shm/raiseai_room/tmp/run_library_test.sh`, `run_library_gpus_test.sh` (they read the video
  path and the prompts from the RAISE-AI config).
- Sections 6 and 7: `/dev/shm/raiseai_room/tmp/sam3_stitch/`: `segment_runs.pt` (the runs with the two workers
  on GPU 0), `segment_runs_one_worker_per_gpu.pt` (the same runs after the fix; the same join numbers),
  `trace.pt`, `trace_original_front.pt`, `two_gpus_8_streams_1024_frames.pt`, `throughput.log`,
  `throughput_two_workers_on_gpu_0.log`, the other logs, `read_*.py` (temporary scripts that print the trace,
  the objects with no partner, the id switches and the differences per segment). Start script
  `/dev/shm/raiseai_room/tmp/run_stitch_test.sh`.

## 9. Not done

- 150 video frames per second end to end (section 11: 142.2).
- Repeatable detections of the streaming run (failure B).
- The rest of the difference to the front without cache (section 10, "What is left"): the trunk cache makes the
  tracker lose objects that the detections still have (quantity not traced); objects at the limit of SAM 3.1's
  thresholds.
- Sections 3 to 7 measured again with the cache policy `presence_and_candidate_refresh`.
- The join test on more than one 300-frame window, and with long segments (about 2,300 frames per segment for a
  full video on 16 streams).
- A rule that gives the old id to an object that the later segment finds again some frames after the border
  (2 of the 6 id switches in section 6).
- `decord` and `kernels` as declared dependencies of the fork.
- A comparison of the full-run masks with SAM 3.1's own output over a long stretch.

## 10. Cache policy of the cached front: cause of the late detection, and the fix (2026-12-11)

Setting: `Settings.cache_policy` (names in `CACHE_POLICIES`, `sam3/cached_image_model.py`). The old policy is
`most_changed`. SAM 3.1's weights and thresholds are not changed.

### The cause (measured)

Conditions: camera 1, frames 3000 to 3299, ONE continuous stream, 14 prompts, token share 0.25, policy
`most_changed`. The cached front is compared with a full pass of our front on the SAME frame
(`scripts/trace_cache_error.py`: the full pass has its own cache and does not change the running cache).

1. SAM 3's detection score = query score x presence score. The presence score is one number per prompt and frame
   ("is this thing in the image?"). The decoder makes it with a presence token that reads ALL fusion-encoder
   tokens of the prompt.
2. When the feet come into view (frame place 204), the cached front has the correct query score at once. Its
   presence score rises slowly:

   | Frame | "foot" presence cached / full | query score cached / full | detection score cached / full |
   |---|---|---|---|
   | 200 | 0.09 / 0.11 | none | 0 / 0 |
   | 204 | 0.20 / 0.98 | none / 0.87 | 0 / 0.85 |
   | 213 | 0.49 / 0.99 | 0.87 / 0.88 | 0.42 / 0.87 |
   | 222 | 0.65 / 0.99 | 0.91 / 0.91 | 0.59 / 0.91 |
   | 240 | 0.85 / 1.00 | 0.90 / 0.89 | 0.76 / 0.89 |
   | 260 | 0.92 / 0.99 | 0.88 / 0.87 | 0.81 / 0.87 |

   "sneaker": presence cached 0.03 (204), 0.14 (213), 0.56 (240); full 0.98 to 1.00.
3. Prompts with objects on all frames (person, head, face, hair, hand, table, chair): largest presence difference
   0.00 to 0.03 in 299 frames. The feet prompts: difference above 0.1 on 55 to 103 frames.
4. Which cache (same tracker, against the original front, 7,086 object-frames): trunk cached + encoder in full
   2.64 % missed; trunk in full + encoder cached 14.55 %; both cached 10.25 %; no cache 2.24 %.
5. It is not starvation of the feet region. The region is computed again on almost every frame, in the trunk and
   in all 6 encoder layers (frames 216 to 221: 100 % of the region, age 1 frame; change rank 24 to 46 against the
   cut 81 in the trunk, 109 to 479 against the cut 1,296 in the encoder).
6. No small token set brings the score back (frame 213, foot score; policy set 0.42, all tokens 0.88): + all
   tokens up to 8 around the feet 0.47; up to 24 around (41 % of the tokens) 0.67; + all tokens older than 20
   frames (55 %) 0.84; + the same number of random tokens 0.68.
7. The policy's change measure does not tell the error of a token that is not computed: correlation of the error
   (against the full pass) with the change measure 0.02 at the trunk output; in encoder layer 5 the change is 0
   for all these tokens. Correlation with the frames since computed: 0.12 (trunk), 0.38 (encoder layer 5).

Reading of 1 to 7 (the reason is not measured directly): each encoder token holds, per prompt, the answer to "is
this thing in the image". It gets it from the encoder's global self-attention, not from its own input. The 75 %
of the tokens that are not computed again keep the old answer.

### The policies

- `most_changed` (old): trunk = the 25 % of the 4 x 4 token blocks whose patch-embedding input changed most since
  they were computed; fusion encoder = per layer the 25 % of the tokens whose layer input changed most.
- `presence_refresh`: `most_changed`, and after the cached pass of the last encoder layer the front measures,
  per (stream, prompt) row, how far the outputs of the tokens computed on this frame moved TOGETHER against their
  cached outputs (`encoder_output_drift`: norm of the mean change / mean norm). A row above the tolerance 0.15
  gets a full encoder pass on the SAME frame (all 5,184 tokens, 6 layers), in one batched call for all such rows,
  and its cache is made new. The decoder reads the new tokens.
  Tolerance: on the 300 frames with full passes as truth, 0.15 is the 99 % point of the drift on (frame, prompt)
  pairs with presence error <= 0.1. The feet prompts have 0.19 to 0.29 on the frame the feet come into view
  (frame place 203). With the refresh on: frames with presence error > 0.1: foot 55 -> 4, feet 56 -> 3, shoe
  79 -> 5, sneaker 103 -> 3, child foot 80 -> 28, sock 51 -> 34, white sock 23 -> 12. Rows made new: 75 in 299
  frames x 14 rows (1.8 %). All but the first rows of an event are refreshes with no presence error (false
  triggers); each costs one row.
- `presence_and_candidate_refresh` (the default, preset `fast`): `presence_refresh`, and a row that had, on the
  frame before, a detection between SAM 3.1's detection score (0.4) and its new-object score (0.65) also gets
  the full encoder pass. Cause it answers: the cache's score error on a detection (|full - cached|: 90 % point
  0.02 to 0.05, 99 % point 0.10 to 0.15, largest 0.29 to 0.39, on 3 windows) decides if and when an object
  starts when the score is near 0.65. Examples: window 21000 "shoe", full pass 0.55 to 0.78 frame by frame,
  cached 0.45 to 0.71: first object 312 frames late; window 3000 "sneaker", third object, presence 0.99 in
  both, full 0.59 to 0.71, cached 0.46 to 0.52: never started.
- `most_changed_and_oldest`: `most_changed` with 10 % of the encoder tokens taken by age. Kept for comparison.

### The test and the results table

Conditions of every row: camera 1, 8 windows of 600 frames (first frames 3000, 7500, 12000, 16500, 21000, 25500,
30000, 34500), each window ONE continuous stream (a full pass on its first frame only), the 8 streams as one
batch on one H200, 14 prompts, token share 0.25, preset `fast`. Reference = the same tracker on SAM 3.1's
ORIGINAL front, the same frames: 140,778 object-frames, 131 late objects (first frame at place 16 or later, 8
frames or more). "missed" = object-frames of the reference with no object at IoU > 0.5; "extra" = the reverse.
Delay = frames from the first frame of a late object to the first frame the run has it. Front ms = per video
frame, mean of the frames from 16 on, with a wait for the GPU after the front. Host load: the runs of rounds 0
and "age slice" ran 3 at a time on 3 GPUs; a second run of `most_changed` with 2 at a time gave 20.45 ms.
`scripts/run_cache_policies.py`, `scripts/compare_cache_policies.py`.

| Round | Mechanism | Change | missed | extra | late objects: mean delay / more than 5 frames / never | rows made new per step (of 112): mean / largest | front ms: mean / largest |
|---|---|---|---|---|---|---|---|
| floor | - | no cache (token share 1.0) | 953 (0.68 %) | 740 | 0.1 / 1 / 2 | - | 50.73 / not recorded |
| 0 | - | `most_changed` (the policy before) | 5,530 (3.93 %) | 627 | 16.9 / 34 / 18 | - | 20.46 / 102.0 |
| 1 | presence score late (stale tokens keep the old answer) | `presence_refresh`, tolerance 0.15 | 4,363 (3.10 %) | 779 | 9.2 / 21 / 14 | 0.24 / 7 | 20.86 / 83.6 |
| 2 | score error of the cache near SAM 3.1's new-object score | `presence_and_candidate_refresh` (KEPT, default) | 2,629 (1.87 %) | 809 | 2.9 / 14 / 7 | 20.1 / 33 | 25.64 / 114.4 |
| 3 | rows with nothing kept and a best score just under the detection score ("sock", window 25500) | round 2 + rows with a best score 0.25 to 0.4 | 2,625 (1.86 %) | 809 | 2.8 / 14 / 7 | 21.8 / 34 | 25.91 / 105.4 |
| 4 | a trunk token computed again has a smaller error when the tokens around it are also computed again (see below) | round 2 + a trunk block gets the largest change of the 3 x 3 blocks around it | 3,281 (2.33 %) | 2,225 | 1.8 / 8 / 10 | 23.3 / 36 | 25.88 / 101.1 |
| 5 | the same | round 2 + 75 % of the trunk blocks by change, 25 % around them | 3,131 (2.22 %) | 809 | 4.0 / 14 / 10 | 21.3 / 35 | 25.76 / 84.4 |
| age slice | (run before the diagnosis) | `most_changed` + 10 % oldest encoder tokens (`most_changed_and_oldest`) | 3,708 (2.63 %) | 944 | 4.6 / 21 / 10 | - | 23.21 / not recorded |
| age slice | (run before the diagnosis) | `most_changed` + 5 % oldest in trunk and encoder | 3,495 (2.48 %) | 723 | 6.4 / 31 / 9 | - | 20.17 / not recorded |
| age slice | (one run) | `presence_refresh` + 10 % oldest encoder tokens | 3,655 (2.60 %) | 1,053 | 4.4 / 21 / 10 | 0.19 / 7 | 20.67 / 83.5 |
| diagnosis | what the trunk cache costs with the round 2 encoder policy | round 2 with the trunk computed in full | 2,175 (1.54 %) | 765 | 2.3 / 9 / 7 | 13.3 / 27 | 39.21 / 72.4 |

Round 3 is not kept: 4 object-frames less for 0.27 ms more. Its code is removed.
Rounds 4 and 5 are not kept; their code is removed. Measured before round 4 (frames 3016 to 3299, old choice,
368,064 trunk tokens computed on their frame): the error of such a token against a full pass falls with the
share of the tokens up to 6 places around it that are computed on the same frame: median 0.17 (share up to
33 %), 0.14, 0.10, 0.08, 0.06 (share above 84 %). Round 4 by type: never started 952 -> 256, started late
418 -> 264 ("sock" of window 25500 is found; 6 of 8 windows have fewer misses), but lost early 912 -> 1,120,
gaps 76 -> 807, mask IoU <= 0.5 271 -> 834, extra 809 -> 2,225: in window 3000 the tracker loses one foot at
place 295 for 4 prompts, and window 12000 has 300 object-frames with a different mask. Why: not traced (the
trace run failed on a script error, fixed after it). Round 5 by window is worse than round 2 in 6 of 8 windows.
So groups in the trunk help the start of objects and hurt objects that exist; no form that keeps both is found.
The largest front times (72 to 114 ms on one step) are in all runs, also with no row made new; their cause is
not measured.
Frames 3000 to 3299 (the window of section 6): the feet prompts' first objects come on the same frame as with
the original front (delay 0 for foot, feet, shoe, sneaker, child foot at place 204 and 214; before: 20 to 52
frames, "child foot" never).

### What is left (round 2 against the floor)

Missed by type, round 2 / no cache: never started 952 / 28; started late 418 / 18; lost early 912 / 89; gap with
no object 76 / 527; object there with mask IoU <= 0.5 271 / 291. By window, round 2 / no cache: 3000: 690 / 152;
7500: 79 / 78; 12000: 375 / 142; 16500: 59 / 12; 21000: 140 / 36; 25500: 694 / 50; 30000: 569 / 460; 34500:
23 / 23.

1. "sock", window 25500, one object, 590 object-frames, never started. Traced against full passes: nothing
   changes in the image (drift 0.006 to 0.03). The full pass's presence score moves from frame to frame between
   0.35 and 0.84, and its detection score passes 0.65 on single frames (0.60 to 0.73). The cached front's
   presence stays at 0.39 to 0.51. With the trunk in full the object starts at place 49 and is lost at 59. This
   object is at the limit of SAM 3.1's own thresholds. No cache rule is derived for it.
2. "hand", lost early: 803 object-frames in 2 objects. Window 30000 (491): our front without cache also misses
   this object on 396 frames (as gaps). Window 3000 (308, lost at place 287): the cached front's hand detections
   are equal to the full pass's (scores within 0.02, mask IoU 0.9 to 1.0), and the trunk blocks under the hands
   are computed again on 72 to 100 % of the frames (age 1 to 2). With the trunk computed in full (diagnosis row)
   "hand, lost early" goes from 803 to 17. So the trunk cache changes something the tracker reads (the necks),
   not the detections. Which quantity: NOT traced. No policy is derived yet.
3. "child foot", window 3000, 246 object-frames, never started: the full pass has 0.64 on the first frame and
   0.50 to 0.55 after it, the cached front 0.42. Also never started with the encoder in full and the trunk
   cached. Same class as 1.

### What the test cannot show

- One camera, one session, 4,800 frames. No second camera, no other session.
- The reference is our final tracker on the original front, not SAM 3.1's own tracker and not a human check.
- The tolerance 0.15 comes from ONE window (frames 3000 to 3299) with one presence event.
- The floor (0.68 %) shows that part of the difference to the original front is our front's other changes
  (8 best queries, mask head), not the cache.
- Segment borders and the join (section 6) are not tested again with the new policy.
- Front times with 8 streams on one GPU and other jobs on the host; no clean time run on an idle host.

## 11. Full run: both cameras of the pilot session, every frame, 8 GPUs (2026-12-11)

Held fixed: preset `fast` (cache policy `presence_and_candidate_refresh`), 14 prompts, one worker per GPU on all
8 H200 of h200-1, 8 streams per worker, 16 frames of overlap between segments, NVDEC decode of the 1080p proxies
to 1008 x 1008, masks traced at 1008 x 1008 to polygons with points in 4K source video pixels.
Frames: camera 1 37,118 + camera 2 36,983 = 74,101.

Run: `raiseai-tracked-masks run --gpus 0,1,2,3,4,5,6,7` in the RAISE-AI repo (research). Output:
`<session>/derived/tracked_masks/camera_1.pt` and `camera_2.pt`, read with `raiseai_research.frame_masks.FrameMasks`.

| Run (EST) | Varies | End to end | GPUs done | Steady tracked frames/s |
|---|---|---|---|---|
| 15:11 | equal segments, join after the run | 123.8 video frames/s, 599 s | 579 s | 171.2 |
| 15:47 | 4 shrinking rounds (40/30/20/10 %), borders matched during the run | 141.8, 523 s | 518 s | 169.6 |
| 15:57 | 6 shrinking rounds (32/24/18/12/8/6 %), no look-ahead job at the end | 137.8, 538 s | 533 s | 171.2 |
| 16:07 | 4 rounds, no look-ahead job at the end (the files) | 142.2, 521 s | 516 s | 170.3 |

Output of the 16:07 run: camera 1 1,039,307 detections, 1,104 tracks, 0.94 GB; camera 2 634,542 detections,
1,752 tracks, 0.48 GB. Join and camera write after the GPUs: 16 s and 5 s (they run beside each other).

Where the time goes (GPU log of the 15:47 run, 4 samples per second): start 8 to 11 s (model load from the
compile cache), 2 to 4 s at each job change, and at the end 5 of 8 GPUs idle 27 to 40 s (the last jobs are not
equal in length). Pure tracking: 77,157 tracked frames (with overlaps) / 171 per second = 451 s of the 516 s.
More rounds (15:57) give a more even end but more job starts, and were slower.

Review video: `raiseai-tracked-masks video --start-seconds 300 --seconds 60 --gpu 4` writes both cameras side by side
on the same clock, each mask filled and outlined in the colour of its track (1,798 frames in 53 s).

## 12. Speed of the full run with the identity design (2026-12-12)

Held fixed: the same video, prompts, GPUs and worker layout as in section 11; preset `fast` with the identity design
(second conditioning frame, re-acquire of lost objects, eviction of empty objects). End to end = from the moment the
8 workers are ready (about 10 s after the command starts) to the last camera file written, as in section 11.

| Run (EST) | Change against the row above | End to end | GPUs done | Steady tracked frames/s |
|---|---|---|---|---|
| 02:52 | identity design (start) | 135.3 video frames/s, 548 s | | 164.2 |
| 03:17 | model built on the GPU, checkpoint memory-mapped (worker ready 26 -> 10 s) | 135.5, 547 s | 542 s | 164.1 |
| 04:14 | `fused_channel_norm` and `front_flash_attention_3` (two changes; each timed alone below) | 145.2, 510 s | 505 s | 179.2 |
| 04:25 | `even_end` (last 10 % cut during the run) | 148.6, 499 s | 488 s | 178.7 |
| 04:37 | the tail plan counts the join time of each video | 146.5, 506 s | 485 s | 178.9 |
| 04:48 | camera file from slices (the same file content, row by row) | 151.4, 489 s | 485 s | 178.7 |
| 05:02 | `round_shares` (0.5, 0.35, 0.15): 3 rounds | 146.3, 507 s | 503 s | 177.3 |
| 05:11 | mixed job order (the videos alternate; a GPU's two held jobs are of different videos) | 152.4, 486 s | 484 s | 177.7 |

Single changes, one GPU, 8 streams of camera 1, 96 steps after 24 warm-up steps (the same frames per pair):
- `fused_channel_norm`: SAM 3.1's LayerNorm2d of the tracker (memory encoder, mask decoder) was about 8 eager GPU
  operations; one compiled function with eager rounding: 468 -> 442 ms per step. 10 objects of 96 x 8 x 14 pair-frames
  differ against the code without it; two runs of the code without it differ in 27.
- `front_flash_attention_3`: the fusion encoder's self-attention (8 heads x 32) through the FlashAttention 3 hub kernel
  instead of cuDNN: 2.6-2.8 ms against 3.6-3.9 ms per call, 407 -> 393 ms per step. 8 x 64 test against SAM 3.1 as
  published: missed 232 of 13,420 object-frames (1.73 %), 518 extra; with cuDNN 235 (1.75 %), 519 extra.
- GPU kernel time per step (profiler, parts one after the other): 424 -> 384 ms with both.

Why the 04:37 row is slower: both joins ran beside the GPU work and beside each other in threads of one process, and
the camera file copied all 221 M points twice through index arrays (camera 1: 22 s). The 04:48 change takes each
segment's kept rows, rings and points as slices and sorts only the row columns: 21.5 -> 2.1 s on the same segment
files; all detection columns, boxes and points in row order equal to the old file.

Why the 05:02 row is slower: each worker holds two jobs from the start, and the queue had all camera 1 jobs of a round
before the camera 2 jobs. GPUs 0-3 held only camera 1 jobs (more objects, slower), and the GPUs became free 0-214 s
apart, more than the 15 % tail could even out. With the mixed order (05:11) they became free 0-79 s apart.

Where the time goes now (05:11 run): every GPU is idle about 17 s at the start (compile of 23 graphs, about 14 s of
CPU; the dynamo precompile cache fails on this code with "check_fn.guards_state must not be None"), 2-4 s at each job
change, and a few seconds at the end. Tried without gain: compiled memory-attention layer of the tracker (propagate
101 -> 115 ms per step: the compiled rotary product of the keys is slower), cached weight casts (466 against 468 ms),
10 streams per GPU (20.0 against 19.6 video frames/s per GPU, 56 against 46 GiB; 12 streams do not fit next to the
31 GB holders).
