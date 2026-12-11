# Optimized video tracking (SAM 3.1) in this fork

Status 2026-12-11. Branch `optimized-video-tracking` (made from `merge-local-fixes`). Local commit, not pushed.
This is the working prototype, moved into the package `sam3` as a library with a settings API.
SAM 3.1's weights and thresholds are not changed. All thresholds are read from the built model, or are the
values that SAM 3.1's builder sets (detection score 0.4, NMS 0.1 in `cached_image_model.py`).

## 0. Failures and limits first

1. The join of object ids at segment borders is new code. It has one short test (section 5). In that test 12 ids
   start at the 3 borders and 2 ids end. 11 of the 12 are at one border: foot-type prompts that have no object in
   the earlier segment on that frame. The cause is not measured. It is not a mask-match failure of the join (the
   earlier segment has no object to join to).
2. The throughput number of the multi-GPU test is for 2 streams per GPU (the test that was asked). 8 streams per
   GPU through `VideoMasks` is NOT measured. The 8 x 64 test measures 8 streams on one GPU without decode.
3. Mask output at video size and polygons: one smoke test only (section 5). The video-size masks are made at
   1008 x 1008 (SAM 3.1's overlap rule) and then resized to the video size (bilinear, threshold 0.5). This path
   has no comparison with SAM 3.1's own output at video size.
4. Preset "original" (SAM 3.1's own sessions): one smoke test only (1 segment, 16 frames, 14 prompts: it runs,
   979 ms per video frame with the start-up of each session in it). Its result is not compared with a reference.
5. `decord` (the NVDEC build) and `kernels` are NOT in this fork's pyproject. They come from the environment
   (the RAISE-AI research env has both). Not added, because this fork is not a uv project.
6. The whole result of a run is held in host memory and saved as one .pt file. A full video with packed bits at
   288 is about 10 KB per object and frame. Not tested on a full video.
7. The prototype's equality checks (CHECK_MEMORY, CHECK_EXACT_FIXES) are not in the library. The library results
   are bit-equal to the prototype's saved results (section 4), so the prototype's checks hold for this code.
8. Cut from the library (they failed or gave no gain in the prototype): refresh tile, stored keys, staggered full
   passes, compiled fuser, memory per object, CUDA graphs, memory every 2nd frame, fewer memory frames, output
   at 288 only, the session / cheap-tracker / detection-tracker modes of the front file.
9. GPUs 4, 5, 6 were not used (a guard on the work machine reserves them). All runs: GPUs 0, 3, 7 of h200-1.

## 1. What is where

| File | What |
|---|---|
| `sam3/cached_image_model.py` | The front. `CachedImageModel`: SAM 3.1's image model one time per frame for all streams and prompts. Front "original" = exactly as SAM 3.1 runs it. Front "cached" = token cache (trunk blocks, fusion encoder), geometry encoder one time per frame, mask head for the best queries, compiled heads. Output: detections, masks, the two necks for the tracker. |
| `sam3/batched_tracker.py` | `BatchedTracker`: SAM 3.1's tracker network (memory attention, mask decoder, memory encoder, interactive mask head) for all buckets in one step. Region memory attention, memory encoder on tiles, used-length attention (FlashAttention 3 from the kernels hub cache), channels-last, batched reconditioning, the exact fixes. |
| `sam3/batched_tracking_rules.py` | `BatchedTrackingRules`: SAM 3.1's rules (association, hotstart, reconditioning, occlusion suppression, confirmation, output) as tensor operations for all (stream, prompt) pairs. |
| `sam3/video_masks.py` | `Settings` (every knob, 4 presets), `GpuRunner` (one GPU), `VideoMasks` (segments over many GPUs, one persistent worker process per GPU, GPU decode, id join, output file), `test_segments` (the 8 x 64 test). |
| `scripts/test_video_segments.py` | Runs `test_segments` for a preset; `--same a.pt b.pt` compares two saved results bit by bit. |
| `scripts/test_video_masks_on_gpus.py` | The short multi-GPU test of `VideoMasks`. |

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
```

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
| `segment_overlap` | 16 | frames two neighbour segments share | section 5 |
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
Result files and logs: section 6.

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
segments have no object of these prompts. They live 50 to 71 frames after the border. I did not measure why the
segment that starts at place 213 finds them and the segment that starts at place 142 does not.

Smoke test, masks at video size as polygons (GPUs 0 and 3, 2 streams per GPU, 128 frames, 1 run with compiling):
it runs. 2 segments of 72 frames, 2,188 masks at 1080 x 1920, 35 objects, 52.7 s; border: 15 / 15 objects, 1 id
ends, 1 id starts. I did not look at the polygons as pictures.

## 6. Files of the check (temporary, h200-1)

- Results: `/dev/shm/raiseai_room/tmp/sam3_flicker/sam31_cached_camera_1_share_1.0_library_final_tracker_original_front.pt`,
  `..._share_1.0_library_exact_original_front.pt`, `..._share_0.25_library_fast.pt`, `..._share_0.25_library_fastest.pt`,
  `library_two_gpus_300_frames.pt`. Note: the 4 library files match the compare script's file pattern. Give the
  compare script the file names, or it reads them with all other runs (two runs with the same label hide each other).
- Logs: `/dev/shm/raiseai_room/tmp/library_*.log`.
- Start scripts: `/dev/shm/raiseai_room/tmp/run_library_test.sh`, `run_library_gpus_test.sh` (they read the video
  path and the prompts from the RAISE-AI config).

## 7. Not done

- A full-video run and its memory use.
- 8 streams per GPU through `VideoMasks` on more than 2 GPUs.
- The cause of the ids that start at a border; a test of a larger `segment_overlap`.
- Results written to disk per segment (now: one file at the end).
- `decord` and `kernels` as declared dependencies of the fork.
- Camera 2.
