# Optimized video tracking (SAM 3.1) in this fork

Status 2026-12-11. Branch `optimized-video-tracking` (made from `merge-local-fixes`). Local commit, not pushed.
This is the working prototype, moved into the package `sam3` as a library with a settings API.
SAM 3.1's weights and thresholds are not changed. All thresholds are read from the built model, or are the
values that SAM 3.1's builder sets (detection score 0.4, NMS 0.1 in `cached_image_model.py`).

## 0. Failures and limits first

1. The cached front (token share 0.25) finds an object that comes into view LATE: 20 to 52 frames after the
   original front in the one case that is measured, and one prompt ("child foot") not at all in 95 frames
   (section 6). Against the same tracker on the original front, the `fast` preset misses 10.25 % of the
   object-frames on frames 3000 to 3299 of camera 1. The 0.38 % of section 4 has the cached front in its
   reference, so it does not show this. No fix is made: a change of the front is Tai's decision.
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
8. The whole result of a run is held in host memory and saved as one .pt file. A full video with packed bits at
   288 is about 10 KB per object and frame. Not tested on a full video.
9. The prototype's equality checks (CHECK_MEMORY, CHECK_EXACT_FIXES) are not in the library. The library results
   are bit-equal to the prototype's saved results (section 4), so the prototype's checks hold for this code.
10. Cut from the library (they failed or gave no gain in the prototype): refresh tile, stored keys, staggered full
   passes, compiled fuser, memory per object, CUDA graphs, memory every 2nd frame, fewer memory frames, output
   at 288 only, the session / cheap-tracker / detection-tracker modes of the front file.
11. GPUs 4, 5, 6 were not used (a guard on the work machine reserves them). All runs: GPUs 0, 3, 7 of h200-1.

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

- A full-video run and its memory use.
- 8 streams per GPU through `VideoMasks` on more than 2 GPUs.
- A fix for the late detection of the cached front (section 6). It needs Tai's decision.
- The join test on more than one 300-frame window, and with long segments (about 2,300 frames per segment for a
  full video on 16 streams).
- A rule that gives the old id to an object that the later segment finds again some frames after the border
  (2 of the 6 id switches in section 6).
- Results written to disk per segment (now: one file at the end).
- `decord` and `kernels` as declared dependencies of the fork.
- Camera 2.
