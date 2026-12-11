"""Masks with object ids for every frame of a video and many text prompts: SAM 3.1 video tracking, optimized.

  from sam3.video_masks import Settings, VideoMasks
  masks = VideoMasks(Settings.preset("fast"), gpus=[0, 3], prompts=["person", "hand"])
  summary = masks.run("video.mp4", output="video_masks.pt")
  masks.close()

Parts:
  sam3/cached_image_model.py      the front: SAM 3.1's image model once per frame for all streams and prompts
  sam3/batched_tracker.py         SAM 3.1's tracker network for all (stream, prompt) pairs in one step
  sam3/batched_tracking_rules.py  SAM 3.1's tracking rules as tensor operations
  this file                       Settings (every knob), the per-GPU runner, VideoMasks (many GPUs), test_segments

How VideoMasks works: the frames are cut into segments with an overlap. Each GPU has one worker process that loads
the models one time and tracks its segments as one batch of streams (default 8). The video is decoded on the GPU
(decord + NVDEC) straight to SAM 3.1's input size. The object ids of a segment are joined to the ids of the segment
before it by mask IoU on the overlap frames.

All numbers in the knob descriptions are measured on one test: camera 1 of the pilot session, 8 segments x 64
frames x 14 prompts, one H200, ms per video frame for all 14 prompts. "missed" and "extra" compare with SAM 3.1's
own tracker on the same front (13,407 object-frames). See OPTIMIZED_VIDEO_TRACKING.md.
"""
import dataclasses
import multiprocessing
import os
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

IMAGE_SIZE = 1008                              # SAM 3.1's input size; frames are decoded to this size
PRESETS = ("original", "exact", "fast", "fastest")


@dataclasses.dataclass
class Settings:
    """Every knob of the video masks. Use Settings.preset(name) and change single knobs with keywords."""

    # --- front (the image model)
    front: str = "cached"
    """"original" = SAM 3.1's image model exactly as SAM 3.1 runs it: 72.0 ms. "cached" = token cache: 19.9 ms at
    token_share 0.25."""
    token_share: float = 0.25
    """Cached front: share of the image tokens computed again on each frame (the tokens that moved most). 0.25 with
    the final tracker: 0.38 % missed, 55 extra against SAM 3.1's own tracker on the same cached front."""
    cache_policy: str = "presence_and_candidate_refresh"
    """Cached front: which tokens are computed again on a frame (CACHE_POLICIES in cached_image_model.py).
    "most_changed" = the tokens whose input changed most. "presence_refresh" = the same, and the fusion encoder
    runs in full for a (stream, prompt) row on the frame on which the row's output drifts (a thing of the prompt
    comes into the image or leaves it). "presence_and_candidate_refresh" = the same, and also for a row that had
    a detection between SAM 3.1's detection score and its new-object score on the frame before. See
    OPTIMIZED_VIDEO_TRACKING.md section 10."""
    queries_kept: int = 8
    """Cached front: the mask head makes masks for this many best queries per (frame, prompt)."""
    compile_heads: bool = True
    """Cached front: torch.compile of the fusion encoder, decoder and mask head. The first steps are slow."""

    # --- tracker
    tracker: str = "batched"
    """"batched" = one batched tracker for all streams and prompts (sam3/batched_tracker.py).
    "sam31_sessions" = SAM 3.1's own video predictor, one session per segment and one propagation per prompt (the
    published code path; the front and all tracker knobs are not used)."""
    memory_attention: str = "region"
    """"full" = SAM 3.1's memory attention on all 5,184 tokens on every frame: tracker 151.5 ms, 0.12 % missed,
    16 extra. "region" = only the tokens near the objects are computed again, with a full pass every
    `full_pass_every` frames: tracker 77 ms, 0.29 % missed, 51 extra (before the other knobs)."""
    region_margin: int = 4
    """Region attention: tokens added around the objects' last masks (72 x 72 grid). Margin 8 was tested on an
    earlier front only."""
    full_pass_every: int = 16
    """Region attention: a full memory-attention pass every this many frames per bucket. 16: tracker 34.2 ms,
    0.31 % missed, 57 extra. 32: tracker 31.5 ms, 0.32 % missed, 53 extra."""
    region_call_sizes: tuple = ((1024, 128), (2560, 32), (5184, 28))
    """Region attention: (query tokens, buckets per network call), small to large; the last one has 5,184 tokens.
    These tiers gave the same time as the smaller default tiers with the used-length attention (40.1 against
    40.2 ms)."""
    memory_on_tiles: bool = True
    """The memory encoder's mask work only on 8 x 8 token tiles near the objects (36 % of the tiles). Stage "memory
    encoding" 41.2 -> 11.3 ms; memory maps differ by 0.0625 at most (mean 0.000001); missed and extra not changed."""
    new_object_in_region: bool = True
    """A new object joins the region of the next frame; False = a full pass when the object count of a bucket
    changes. Together with detections_in_region: 0.29 -> 0.34 % missed, 51 -> 56 extra, no time change alone."""
    detections_in_region: bool = True
    """The current detections of the bucket's prompt are added to the query region."""
    used_length_attention: bool = True
    """FlashAttention 3 (kernels hub cache, kernels-community/flash-attn3) with used lengths: no work for padded
    queries and keys. Stage "propagate" 31.3 -> 20.6 ms; tracker 56.3 -> 40.1 ms; 0.32 % missed, 56 extra.
    False = torch attention with padding."""
    channels_last: bool = True
    """Convolution weights of the memory encoder and mask decoder in the channels-last layout (same arithmetic).
    Tracker 40.1 -> 39.0 ms."""
    batched_reconditioning: bool = True
    """Reconditioning (every 16th frame): the interactive mask head one time per stream, not one time per bucket.
    Tracker 38.4 -> 37.1 ms; result not changed."""
    exact_fixes: bool = True
    """The 11 exact fixes of sam3.batched_tracker.EXACT_FIXES (same arithmetic, less work). Tracker 37.6 ->
    35.6 ms; missed and extra not changed. Needs used_length_attention."""
    output_only_existing_objects: bool = True
    """The output masks are made only for the objects that exist (the same output). Tracker 35.6 -> 34.2 ms."""
    candidates: int = 16
    """Detections per (stream, prompt) that enter the rules on one frame (the test needed 7)."""
    spare_buckets: int = 16
    """Tracker buckets above one per (stream, prompt). A pair needs a new bucket when it removed objects and later
    got new ones. About 65 MB of GPU memory per bucket. The run stops with "no free bucket" when it is too low."""

    # --- segments and GPUs
    streams_per_gpu: int = 8
    """Segments tracked as one batch on a GPU."""
    segment_overlap: int = 16
    """Frames that two neighbour segments share. The object ids are joined on these frames."""
    shortest_segment: int = 64
    """A video is not cut into segments shorter than this many frames."""
    decode_frames: int = 16
    """Frames per stream decoded in one call (GPU memory: streams x this x 3 MB)."""

    # --- output
    mask_size: str = "288"
    """"288" = SAM 3's own mask size (288 x 288). "video" = the size of the video (needs
    output_only_existing_objects; about 12 times the mask bytes at 1008 x 1008)."""
    mask_format: str = "packed_bits"
    """"packed_bits" = uint8 (height, width / 8), 8 pixels per byte, first pixel in the highest bit.
    "polygons" = list of (points (k, 2) int32 as x, y; hole flag) per mask, from cv2.findContours."""

    # --- model
    checkpoint: str = None
    """Path of sam3.1_multiplex.pt. None = SAM 3.1's builder gets it from the Hugging Face hub."""

    @staticmethod
    def preset(name, **changes):
        """
        "original"  SAM 3.1 exactly as published: its own video predictor and sessions (the upstream code path).
        "exact"     batched tracker with SAM 3.1's full memory attention on the original front: 0.12 % missed,
                    16 extra, tracker 151.5 ms, front 72.0 ms.
        "fast"      cached front (25 % of the tokens) + the final tracker, full pass every 16: 48.1 ms in all.
        "fastest"   the same with a full pass every 32: 46.2 ms in all.
        """
        assert name in PRESETS, f"preset {name!r} is not one of {PRESETS}"
        if name == "original":
            values = dict(tracker="sam31_sessions", front="original", token_share=1.0)
        elif name == "exact":
            values = dict(front="original", token_share=1.0, memory_attention="full", memory_on_tiles=False,
                          new_object_in_region=False, detections_in_region=False, used_length_attention=False,
                          channels_last=False, batched_reconditioning=False, exact_fixes=False,
                          output_only_existing_objects=False, region_call_sizes=None)
        else:
            values = dict(full_pass_every=16 if name == "fast" else 32)
        values.update(changes)
        return Settings(**values)

    def check(self):
        assert self.front in ("original", "cached") and self.tracker in ("batched", "sam31_sessions")
        assert self.memory_attention in ("full", "region")
        assert self.mask_size in ("288", "video") and self.mask_format in ("packed_bits", "polygons")
        assert self.used_length_attention or not self.exact_fixes, "exact_fixes needs used_length_attention"
        assert self.mask_size == "288" or self.output_only_existing_objects or self.tracker == "sam31_sessions"

    def tracker_options(self):
        """the keyword arguments of BatchedTracker for these settings"""
        from sam3.batched_tracker import EXACT_FIXES
        region = self.memory_attention == "region"
        return dict(region_attention=region, region_margin=self.region_margin, full_pass_every=self.full_pass_every,
                    region_tiers=tuple(self.region_call_sizes) if region and self.region_call_sizes else None,
                    full_on_object_count_change=not self.new_object_in_region,
                    detections_in_region=self.detections_in_region, used_length_attention=self.used_length_attention,
                    exact_fixes=EXACT_FIXES if self.exact_fixes else ())


# ---------------------------------------------------------------------------------------------- one GPU
class GpuRunner:
    """The models of one GPU (loaded one time) and the tracking of one batch of streams on it."""

    def __init__(self, settings, prompts):
        from sam3.model_builder import build_sam3_multiplex_video_predictor
        settings.check()
        self.settings, self.prompts = settings, list(prompts)
        sessions = settings.tracker == "sam31_sessions"
        # use_fa3=False: SAM 3.1's own FlashAttention 3 path needs the flash_attn_interface package
        self.predictor = build_sam3_multiplex_video_predictor(
            checkpoint_path=settings.checkpoint, use_fa3=False,
            use_rope_real=sessions or settings.front == "original")
        self.video_model = self.predictor.model
        self.image_model = None
        if sessions:
            init_state = self.video_model.init_state

            def init_state_without_offload(**kw):
                """the base predictor passes offload_state_to_cpu, which the SAM 3.1 model's init_state does not take"""
                assert not kw.pop("offload_state_to_cpu", False)
                return init_state(**kw)
            self.video_model.init_state = init_state_without_offload
        else:
            from sam3.cached_image_model import CachedImageModel
            self.image_model = CachedImageModel(self.video_model, self.prompts, settings.front, settings.token_share,
                                                settings.queries_kept, settings.compile_heads,
                                                settings.cache_policy)
            if settings.channels_last:
                from sam3.batched_tracker import set_convolution_layout
                set_convolution_layout(self.video_model.tracker, True)

    def track(self, chunks, steps, stream_count, output_size=None, measure_time=False, stage_times=False):
        """Track `stream_count` streams of `steps` frames.

        chunks: iterable of uint8 GPU tensors (frames, stream_count, 1008, 1008, 3), the frames in order.
        output_size: None = masks at 288 x 288; (height, width) = masks at this size.
        measure_time: True = wait for the GPU after the front and after the tracker of every step (as the test).
        Returns (results, report). results[(stream, prompt)][frame] = (object ids int64 (n), scores float32 (n),
        packed masks uint8 (n, height, width / 8), (n, height, width)). report: ms per video frame of the front
        and of the tracker (mean of the frames from 16 on, as the test), tracker counters, stage times."""
        if self.settings.tracker == "sam31_sessions":
            return self._track_with_sam31_sessions(chunks, steps, stream_count, output_size)
        from sam3.batched_tracking_rules import BatchedTrackingRules
        settings, P = self.settings, len(self.prompts)
        rules = BatchedTrackingRules(self.video_model, stream_count, P, steps, IMAGE_SIZE,
                                     candidates=settings.candidates, spare_buckets=settings.spare_buckets,
                                     memory_on_tiles=settings.memory_on_tiles, **settings.tracker_options())
        rules.batched_reconditioning = settings.batched_reconditioning
        rules.output_objects_that_exist = settings.output_only_existing_objects
        rules.output_size = output_size
        front_ms, tracker_ms, tracker_ms_of_step = [], [], []
        front_seconds = tracker_seconds = 0.0
        f = 0
        for chunk in chunks:
            for frames in chunk:
                if measure_time:
                    torch.cuda.synchronize()
                start = time.perf_counter()
                found = self.image_model.step(frames, first=f == 0)
                if measure_time:
                    torch.cuda.synchronize()
                middle = time.perf_counter()
                for _ in range(2 if f == 0 else 1):               # SAM 3.1 visits its first frame twice
                    rules.step(f, found["scores"], found["boxes"], found["masks"], found["propagation_maps"],
                               found["propagation_position"], found["interactive_maps"])
                if stage_times and f == 16:
                    rules.stage_ms = {}
                if measure_time:
                    torch.cuda.synchronize()
                    end = time.perf_counter()
                    tracker_ms_of_step.append(round(1000 * (end - middle) / stream_count, 1))
                    front_seconds += middle - start
                    tracker_seconds += end - middle
                    if f >= 16:
                        front_ms.append(1000 * (middle - start) / stream_count)
                        tracker_ms.append(1000 * (end - middle) / stream_count)
                f += 1
        assert f == steps, (f, steps)
        start = time.perf_counter()
        results = rules.finish()
        report = dict(stats=rules.stats, tiles_computed=rules.tiles_computed, tiles_in_all=rules.tiles_in_all,
                      buckets_in_use=len(rules.tracker.live_buckets()))
        if measure_time:                                  # all frames, the output of the last frames included
            torch.cuda.synchronize()
            report.update(front_seconds=front_seconds,
                          tracker_seconds=tracker_seconds + time.perf_counter() - start)
        if front_ms:
            report.update(front_ms=float(np.mean(front_ms)), tracker_ms=float(np.mean(tracker_ms)),
                          front_ms_largest=float(np.max(front_ms)),
                          tracker_ms_of_step=tracker_ms_of_step)
        if rules.stage_ms:
            report["stage_ms"] = {name: ms / (steps - 17) / stream_count for name, ms in rules.stage_ms.items()}
        return results, report

    def _track_with_sam31_sessions(self, chunks, steps, stream_count, output_size):
        """SAM 3.1 as published: per stream one session of its video predictor; per prompt: the text prompt on
        frame 0, forward propagation, reset. All frames of a stream go to the host as images (as SAM 3.1 loads
        them)."""
        from PIL import Image
        video = torch.cat(list(chunks))                                              # (steps, streams, H, W, 3)
        predictor, results = self.predictor, {}
        start = time.perf_counter()
        for stream in range(stream_count):
            frames = video[:, stream].cpu().numpy()  # guard-ok: SAM 3.1 own predictor takes host images
            session = predictor.handle_request(dict(
                type="start_session", resource_path=[Image.fromarray(frame) for frame in frames]))["session_id"]
            for p, prompt in enumerate(self.prompts):
                predictor.handle_request(dict(type="add_prompt", session_id=session, frame_index=0, text=prompt))
                per_frame = [None] * steps
                for answer in predictor.handle_stream_request(dict(type="propagate_in_video", session_id=session,
                                                                   propagation_direction="forward")):
                    out = answer["outputs"]
                    masks = torch.from_numpy(out["out_binary_masks"]).cuda()
                    if output_size is None:                                          # SAM 3's own mask size by area
                        masks = (F.interpolate(masks[:, None].float(), size=(288, 288), mode="area")[:, 0] > 0.5
                                 if len(masks) else masks[:, :288, :288])
                    elif len(masks) and tuple(masks.shape[-2:]) != tuple(output_size):
                        masks = F.interpolate(masks[:, None].float(), size=tuple(output_size), mode="bilinear",
                                              align_corners=False)[:, 0] > 0.5
                    masks = F.pad(masks, (0, -masks.shape[-1] % 8)).cpu().numpy()  # guard-ok: SAM 3.1 own predictor gives host arrays
                    height, width = output_size or (288, 288)
                    per_frame[answer["frame_index"]] = (
                        torch.from_numpy(out["out_obj_ids"]), torch.from_numpy(out["out_probs"]),
                        np.packbits(masks, axis=-1).reshape(len(masks), height, -(-width // 8)), (len(masks), height, width))
                predictor.handle_request(dict(type="reset_session", session_id=session))
                results[(stream, p)] = per_frame
            predictor.handle_request(dict(type="close_session", session_id=session))
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        return results, dict(total_ms=1000 * seconds / (steps * stream_count))


def decode_chunks(video_path, frames_of_stream, frames_per_call):
    """The frames of all streams, decoded on the GPU (decord + NVDEC) to 1008 x 1008: yields uint8 tensors
    (frames, streams, 1008, 1008, 3). One reader per stream, so each one reads forward."""
    import decord
    decord.bridge.set_bridge("torch")
    readers = [decord.VideoReader(str(video_path), ctx=decord.gpu(0), width=IMAGE_SIZE, height=IMAGE_SIZE)
               for _ in frames_of_stream]
    steps = len(frames_of_stream[0])
    assert all(len(frames) == steps for frames in frames_of_stream)
    for start in range(0, steps, frames_per_call):
        yield torch.stack([reader.get_batch(list(frames[start:start + frames_per_call]))
                           for reader, frames in zip(readers, frames_of_stream)], 1)


def _gpu_worker(gpu, settings, prompts, tasks, answers):
    """One persistent worker process: the models of one GPU, loaded one time; one task = one batch of streams."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    try:
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(gpu) and torch.cuda.device_count() == 1, (
            f"the worker of GPU {gpu} sees CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r} and "
            f"{torch.cuda.device_count()} GPUs")
        start = time.perf_counter()
        runner = GpuRunner(settings, prompts)
        answers.put(("ready", gpu, time.perf_counter() - start, f"GPU-{torch.cuda.get_device_properties(0).uuid}"))
        while True:
            task = tasks.get()
            if task is None:
                return
            start = time.perf_counter()
            decode_seconds = [0.0]

            def timed_chunks():
                """the decoded chunks; with stage times: the seconds the decode takes (waits for the GPU)"""
                chunks = decode_chunks(task["video_path"], task["frames_of_stream"], settings.decode_frames)
                while True:
                    begin = time.perf_counter()
                    chunk = next(chunks, None)
                    if chunk is None:
                        return
                    if task.get("stage_times"):
                        torch.cuda.synchronize()
                    decode_seconds[0] += time.perf_counter() - begin
                    yield chunk

            results, report = runner.track(timed_chunks(), len(task["frames_of_stream"][0]),
                                           len(task["frames_of_stream"]), output_size=task["output_size"],
                                           measure_time=bool(task.get("stage_times")))
            torch.cuda.synchronize()
            report["seconds"] = time.perf_counter() - start
            report.pop("tracker_ms_of_step", None)
            if task.get("stage_times"):
                report["decode_seconds"] = decode_seconds[0]
            host = {key: [(ids.numpy(), scores.numpy(), packed) for ids, scores, packed, _ in frames]
                    for key, frames in results.items()}
            answers.put(("done", gpu, host, report))
    except Exception:
        answers.put(("failed", gpu, traceback.format_exc()))


# ---------------------------------------------------------------------------------------------- segments
def plan_segments(frame_count, segment_count, overlap):
    """Cut frame_count frames into segment_count segments of the same length that share at least `overlap` frames
    with the next one. Returns (first frame place of each segment, frames per segment)."""
    if segment_count == 1:
        return [0], frame_count
    steps = -(-(frame_count + (segment_count - 1) * overlap) // segment_count)
    return [round(i * (frame_count - steps) / (segment_count - 1)) for i in range(segment_count)], steps


def unpack_masks(packed, width):
    """packed bits (n, height, bytes) uint8 -> bool (n, height, width)"""
    return np.unpackbits(packed, axis=-1, count=width).astype(bool)


def mask_polygons(mask):
    """bool (height, width) -> list of (points (k, 2) int32 as x, y; True for a hole)"""
    import cv2
    contours, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    return [(contour[:, 0].astype(np.int32), bool(parent >= 0)) for contour, (_, _, _, parent) in
            zip(contours, hierarchy[0])]


DROPPED = -1                                   # join_segments: the joined id of an object that is not in the output


def join_segments(segments, starts, steps, prompt_count, width, match_iou=0.5, new_ids_not_on="all"):
    """Join the object ids of the segments (in video order) by mask IoU on the frames two neighbours share.

    segments[i][prompt][frame of the segment] = (ids, scores, packed masks). Each shared frame gives every pair
    (object of the earlier segment, object of the later segment) with IoU above match_iou a vote of its IoU; the
    pairs with the most votes are joined first, one to one. An object of the later segment with no partner gets a
    new id on the first frame after the shared frames. The frames two segments share are taken from the earlier
    segment (its tracks have memory, and the later segment's first objects are not confirmed yet).
    new_ids_not_on: "all" = as above. "last_shared_frame" / "shared_frames" = a later object with no partner that
    is on the last shared frame / on any shared frame is dropped from the output. Measured against one continuous
    segment (300 frames, 4 segments, overlap 16): "all" 148 missed, 334 extra object-frames; the two others 587
    missed, 90 extra, because the objects with no partner are real objects that the running segment finds later
    (OPTIMIZED_VIDEO_TRACKING.md section 6). Keep "all".
    Returns (frames, borders): frames[frame place][prompt] = (ids, scores, packed masks) with the joined ids;
    borders = per border a dict: frame place of the last shared frame, objects of the earlier and of the later
    segment on it, ids that end there (earlier object with no joined partner on that frame), ids that start there
    (later object not joined to an earlier object on that frame)."""
    frame_count = starts[-1] + steps
    frames = [[None] * prompt_count for _ in range(frame_count)]
    next_id = [0] * prompt_count
    earlier_ids = None                                    # per prompt: id of the segment -> joined id
    borders = []
    for i, segment in enumerate(segments):
        ids_of_prompt = []
        border = dict(frame_place=starts[i - 1] + steps - 1, earlier_objects=0, later_objects=0, ids_ended=0,
                      ids_started=0) if i else None
        for p in range(prompt_count):
            joined = {}
            if i:
                votes = {}
                for place in range(starts[i], starts[i - 1] + steps):
                    a_ids, _, a_packed = segments[i - 1][p][place - starts[i - 1]]
                    b_ids, _, b_packed = segment[p][place - starts[i]]
                    if not len(a_ids) or not len(b_ids):
                        continue
                    a = unpack_masks(a_packed, width).reshape(len(a_ids), -1).astype(np.float32)
                    b = unpack_masks(b_packed, width).reshape(len(b_ids), -1).astype(np.float32)
                    shared = a @ b.T
                    iou = shared / np.maximum(a.sum(1)[:, None] + b.sum(1)[None] - shared, 1)
                    for x, y in zip(*np.nonzero(iou > match_iou)):
                        key = (earlier_ids[p][int(a_ids[x])], int(b_ids[y]))
                        if key[0] != DROPPED:
                            votes[key] = votes.get(key, 0.0) + float(iou[x, y])
                taken = set()
                for (earlier, later), _ in sorted(votes.items(), key=lambda item: -item[1]):
                    if later not in joined and earlier not in taken:
                        joined[later] = earlier
                        taken.add(earlier)
                last = starts[i - 1] + steps - 1
                on_earlier = {earlier_ids[p][int(x)] for x in segments[i - 1][p][last - starts[i - 1]][0]}
                on_later = [joined.get(int(x)) for x in segment[p][last - starts[i]][0]]
                on_earlier.discard(DROPPED)
                border["earlier_objects"] += len(on_earlier)
                border["later_objects"] += len(on_later)
                border["ids_ended"] += len(on_earlier - set(on_later))
                border["ids_started"] += sum(1 for x in on_later if x not in on_earlier)
            first_own = 0 if i == 0 else starts[i - 1] + steps - starts[i]
            checked = dict(all=range(0), last_shared_frame=range(first_own - 1, first_own),
                           shared_frames=range(first_own))[new_ids_not_on if i else "all"]
            for local in checked:                         # objects the earlier segment did not have on these frames
                for x in segment[p][local][0]:
                    joined.setdefault(int(x), DROPPED)
            for local in range(first_own, steps):
                ids, scores, packed = segment[p][local]
                for x in ids:
                    if int(x) not in joined:
                        joined[int(x)] = next_id[p]
                        next_id[p] += 1
                new = np.array([joined[int(x)] for x in ids], np.int64)
                keep = new != DROPPED
                frames[starts[i] + local][p] = (new[keep], scores[keep], packed[keep])
            ids_of_prompt.append(joined)
        earlier_ids = ids_of_prompt
        if border:
            borders.append(border)
    return frames, borders


class VideoMasks:
    """Video masks on one or more GPUs. One worker process per GPU; the models are loaded one time.

    settings: Settings (Settings.preset("fast") ...).   gpus: list of GPU numbers.
    prompts: the text prompts. They are fixed for the workers (the text is encoded one time).
    """

    def __init__(self, settings, gpus, prompts):
        settings.check()
        self.settings, self.gpus, self.prompts = settings, list(gpus), list(prompts)
        context = multiprocessing.get_context("spawn")
        self.answers = context.Queue()
        self.tasks = {gpu: context.Queue() for gpu in self.gpus}
        self.workers = {gpu: context.Process(target=_gpu_worker, args=(gpu, settings, self.prompts, self.tasks[gpu],
                                                                       self.answers), daemon=True)
                        for gpu in self.gpus}
        # The GPU of a worker is set in the environment the worker process starts with. Setting it inside the
        # worker function had no effect (measured 2026-12-11: both workers of "GPUs 0 and 3" were on GPU 0;
        # probably an import in the new process reads the GPUs before the function runs, not checked).
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        try:
            for gpu, worker in self.workers.items():
                os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
                worker.start()
        finally:
            if visible is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = visible
        self.load_seconds, self.gpu_uuid = {}, {}
        for _ in self.gpus:
            answer = self._answer()
            self.load_seconds[answer[1]] = answer[2]
            self.gpu_uuid[answer[1]] = answer[3]              # compare with nvidia-smi --query-gpu=index,uuid

    def _answer(self):
        while True:
            try:
                answer = self.answers.get(timeout=5)
            except Exception:                                  # queue.Empty: is a worker dead?
                dead = [gpu for gpu, worker in self.workers.items() if not worker.is_alive()]
                assert not dead, f"the worker of GPU {dead} stopped"
                continue
            if answer[0] == "failed":
                self.close()
                raise RuntimeError(f"worker of GPU {answer[1]} failed:\n{answer[2]}")
            return answer

    def run(self, video_path, frames=None, output=None, segments=None, overlap=None, keep_segments=False,
            stage_times=False):
        """Track the prompts through the video.

        frames: None = all frames; or a range / list of frame numbers in order (for example range(0, 3000, 2)).
        output: path of a .pt file for the result, or None.
        segments: number of segments; None = one per stream place (GPUs x streams_per_gpu), fewer for a short
            video (Settings.shortest_segment).
        overlap: frames two neighbour segments share; None = Settings.segment_overlap.
        keep_segments: True = the result also has "segment_results" (per segment, per prompt, per frame of the
            segment: ids, scores, packed masks, before the join), for tests of the join.
        Returns a dict:
          masks       {(frame number, prompt text, object id): packed bits or polygons (Settings.mask_format)}
          scores      {(frame number, prompt text, object id): score} (SAM 3.1's score of the object)
          mask_size   (height, width)
          borders     per segment border: see join_segments
          seconds, frames_per_second (video frames, all prompts, decode included; from the tasks to the workers
          until all their results are in this process), segment_starts, segment_frames,
          reports (per GPU: seconds and tracker counters; with stage_times also decode_seconds, front_seconds,
          tracker_seconds)
          stage_seconds   this process: open the video, wait for the workers (the slowest worker's decode + front
                          + tracker), results from the workers to this process, join, result tables, write
        stage_times: True = the workers wait for the GPU after the decode, the front and the tracker of every
            step to time them (a little slower).
        """
        import decord
        run_start = time.perf_counter()
        settings = self.settings
        reader = decord.VideoReader(str(video_path), ctx=decord.cpu(0))
        frames = list(range(len(reader))) if frames is None else list(frames)
        size = None
        if settings.mask_size == "video":
            size = tuple(int(x) for x in reader[0].shape[:2])
        del reader
        height, width = size or (288, 288)
        places = len(self.gpus) * settings.streams_per_gpu
        count = segments or min(places, max(1, len(frames) // settings.shortest_segment))
        assert count <= places, "more segments than stream places"
        starts, steps = plan_segments(len(frames), count, settings.segment_overlap if overlap is None else overlap)
        per_gpu = -(-count // len(self.gpus))
        start_time = time.perf_counter()
        waiting = {}
        for number, gpu in enumerate(self.gpus):
            mine = list(range(number * per_gpu, min((number + 1) * per_gpu, count)))
            if mine:
                waiting[gpu] = mine
                self.tasks[gpu].put(dict(video_path=str(video_path), output_size=size, stage_times=stage_times,
                                         frames_of_stream=[frames[starts[i]:starts[i] + steps] for i in mine]))
        results, reports = [None] * count, {}
        for _ in list(waiting):
            _, gpu, host, report = self._answer()
            reports[gpu] = report
            for stream, i in enumerate(waiting[gpu]):
                results[i] = [host[(stream, p)] for p in range(len(self.prompts))]
        seconds = time.perf_counter() - start_time
        slowest = max(report["seconds"] for report in reports.values())
        stage_seconds = {"open the video": start_time - run_start, "workers (decode, front, tracker)": slowest,
                         "results to this process": seconds - slowest}
        start = time.perf_counter()
        joined, borders = join_segments(results, starts, steps, len(self.prompts), width)
        stage_seconds["join"] = time.perf_counter() - start
        start = time.perf_counter()
        masks, scores = {}, {}
        for place, per_prompt in enumerate(joined):
            for p, (ids, object_scores, packed) in enumerate(per_prompt):
                for n, object_id in enumerate(ids):
                    key = (frames[place], self.prompts[p], int(object_id))
                    scores[key] = float(object_scores[n])
                    masks[key] = (packed[n] if settings.mask_format == "packed_bits"
                                  else mask_polygons(unpack_masks(packed[n:n + 1], width)[0]))
        result = dict(masks=masks, scores=scores, mask_size=(height, width), mask_format=settings.mask_format,
                      prompts=self.prompts, frames=frames, borders=borders, seconds=seconds,
                      frames_per_second=len(frames) / seconds, segment_starts=starts, segment_frames=steps,
                      reports=reports, settings=dataclasses.asdict(settings), stage_seconds=stage_seconds)
        if keep_segments:
            result["segment_results"] = results
        stage_seconds["result tables"] = time.perf_counter() - start
        if output is not None:
            start = time.perf_counter()
            torch.save(result, output)
            stage_seconds["write"] = time.perf_counter() - start         # not in the file: known after the write
        return result

    def close(self):
        """stop the worker processes"""
        for gpu, worker in self.workers.items():
            if worker.is_alive():
                self.tasks[gpu].put(None)
        for worker in self.workers.values():
            worker.join(timeout=30)


# ---------------------------------------------------------------------------------------------- the test
def test_segments(video_path, prompts, settings, segment_count=8, frames_per_segment=64, save=None, camera=None,
                  stage_times=True):
    """The 8 x 64-frame test of the reports, on the current GPU, in this process: `segment_count` segments of
    `frames_per_segment` consecutive frames, spread over the video (300 frames from each end), tracked as one batch
    with waits for the GPU after the front and the tracker of every step (times as in the reports: mean of the
    frames from 16 on, ms per video frame for all prompts).
    save: path of a .pt file in the format that the compare script of the reports reads
    (results[(segment, prompt)][frame] = (ids, scores, packed 288 masks, shape)).
    Returns (results, report, first frame of each segment)."""
    import decord
    decord.bridge.set_bridge("torch")
    runner = GpuRunner(settings, prompts)
    reader = decord.VideoReader(str(video_path), ctx=decord.gpu(0), width=IMAGE_SIZE, height=IMAGE_SIZE)
    starts = torch.linspace(300, len(reader) - frames_per_segment - 300, segment_count).long().tolist()
    video = torch.stack([reader.get_batch(list(range(s, s + frames_per_segment))) for s in starts], 1)
    results, report = runner.track([video], frames_per_segment, segment_count, measure_time=True,
                                   stage_times=stage_times)
    if save is not None:
        torch.save({"camera": camera, "starts": starts, "prompts": list(prompts), "share": settings.token_share,
                    "mode": "batched" if settings.tracker == "batched" else "sessions", "results": results,
                    "settings": dataclasses.asdict(settings), "report": report}, save)
    return results, report, starts
