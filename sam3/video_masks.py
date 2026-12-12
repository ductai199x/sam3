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

# compiled kernels in a cache that survives a reboot (the default is under TMPDIR, here /dev/shm); every worker process
# reads the same folder, so a later run reuses the kernels and only traces the Python code again
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.expanduser("~/.cache/torchinductor"))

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
    front_flash_attention_3: bool = True
    """Cached front: the fusion encoder's self-attention through the FlashAttention 3 hub kernel instead of
    torch's attention (cuDNN): 47 -> about 34 ms per step of 8 frames on an H200; the same up to rounding."""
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
    fused_channel_norm: bool = True
    """SAM 3.1's channel norm of the tracker (LayerNorm2d: memory encoder, mask decoder) as one compiled GPU
    function that rounds as the eager code does, instead of about 8 GPU operations. 8 streams on one H200: step
    468 -> 442 ms; 96 steps: 10 objects differ against the code without it (27 between two runs without it)."""
    batched_reconditioning: bool = True
    """Reconditioning (every 16th frame): the interactive mask head one time per stream, not one time per bucket.
    Tracker 38.4 -> 37.1 ms; result not changed."""
    exact_fixes: bool = True
    """The 11 exact fixes of sam3.batched_tracker.EXACT_FIXES (same arithmetic, less work). Tracker 37.6 ->
    35.6 ms; missed and extra not changed. Needs used_length_attention."""
    output_only_existing_objects: bool = True
    """The output masks are made only for the objects that exist (the same output). Tracker 35.6 -> 34.2 ms."""
    second_conditioning_frame: bool = True
    """An object added after its bucket's first frame: the frame of the add becomes the bucket's second
    conditioning frame (BatchedTracker). Whole pilot video from 2:15, with the two options below: real id changes
    123 -> 30 (camera 1) and 146 -> 11 (camera 2), the same tracker time (2026-12-12)."""
    reacquire_lost_objects: bool = True
    """A lost object (empty mask) takes back a new detection that covers its last mask (BatchedTrackingRules)."""
    evict_empty_after: int = 15
    """When a pair's 16 places are full, objects empty on this many frames or more leave (0 = off;
    BatchedTrackingRules). 15 = SAM 3.1's hotstart delay. Removing every object after 15 empty frames instead cut
    through occlusions (an object hidden longer got a new id)."""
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
    round_shares: tuple = (0.5, 0.35, 0.15)
    """Share of each video that each round of jobs covers (about one job per GPU per round); with even_end the
    last share is cut during the run. Fewer rounds = fewer job starts (about 4 s each) and fewer segment borders
    (16 shared frames each). (0.4, 0.3, 0.2, 0.1) before 2026-12-12."""
    even_end: bool = True
    """The last round of jobs (10 % of each video) is cut during the run: one job per GPU, its length from the
    measured seconds per step and the time each GPU becomes free, so that the GPUs end together (full run
    2026-12-12 04:14: GPUs idle 0-45 s at the end, 24 s on average, with the planned last round)."""
    shortest_segment: int = 64
    """A video is not cut into segments shorter than this many frames."""
    decode_frames: int = 16
    cpu_threads_per_worker: int = 16
    decoder_memory_gb: float = 12.0
    memory_per_stream_gb: float = 9.0
    """First guess of the GPU memory one stream needs (measured about 8 GB per stream at 8 streams on an H200,
    2026-12-11); each worker replaces it by its own measured peak after its first job."""
    """GPU memory each worker keeps free for its decoders (two jobs' readers at once); PyTorch's cache is capped at
    the rest of the memory free when the worker starts (the holders and servers on each GPU differ)."""
    """CPU threads of each GPU worker (OMP, MKL and torch). The default of one thread per core (480 on h200-1) in 8
    workers at once oversubscribes the CPU (Tai 2026-12-11: "16 threads is enough")."""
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
                          second_conditioning_frame=False, reacquire_lost_objects=False, evict_empty_after=0,
                          new_object_in_region=False, detections_in_region=False, used_length_attention=False,
                          channels_last=False, fused_channel_norm=False, batched_reconditioning=False,
                          exact_fixes=False,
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
                    exact_fixes=EXACT_FIXES if self.exact_fixes else (),
                    second_conditioning_frame=self.second_conditioning_frame,
                    reacquire_lost_objects=self.reacquire_lost_objects, evict_empty_after=self.evict_empty_after)


# ---------------------------------------------------------------------------------------------- one GPU
def build_on_gpu(build, **kw):
    """build the SAM 3.1 model with its weights made directly on the GPU and the checkpoint read memory-mapped.
    The builder's random initialization (14 s on the CPU) is then a few milliseconds; every weight comes from the
    checkpoint as before. Measured on an H200: 19.9 s -> 1.5 s, all 1,624 parameters and buffers bit-identical."""
    from pathlib import Path
    load = torch.load

    def mapped(f, *a, **k):                       # the builder passes a path or an open file: map the file by its name
        name = getattr(f, "name", f)
        if isinstance(name, (str, Path)) and Path(name).is_file():
            return load(str(name), *a, **{**k, "mmap": True})
        return load(f, *a, **k)

    torch.load = mapped
    try:
        with torch.device("cuda"):
            return build(**kw)
    finally:
        torch.load = load


class GpuRunner:
    """The models of one GPU (loaded one time) and the tracking of one batch of streams on it."""

    def __init__(self, settings, prompts):
        from sam3.model_builder import build_sam3_multiplex_video_predictor
        settings.check()
        self.settings, self.prompts = settings, list(prompts)
        sessions = settings.tracker == "sam31_sessions"
        # use_fa3=False: SAM 3.1's own FlashAttention 3 path needs the flash_attn_interface package
        self.predictor = build_on_gpu(build_sam3_multiplex_video_predictor, checkpoint_path=settings.checkpoint,
                                      use_fa3=False, use_rope_real=sessions or settings.front == "original")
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
                                                settings.cache_policy, settings.front_flash_attention_3)
            if settings.channels_last:
                from sam3.batched_tracker import set_convolution_layout
                set_convolution_layout(self.video_model.tracker, True)
            if settings.fused_channel_norm:
                from sam3.batched_tracker import fuse_channel_norms
                fuse_channel_norms(self.video_model.tracker)

    def track(self, chunks, steps, stream_count, output_size=None, measure_time=False, stage_times=False,
              frame_sink=None):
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
        rules.frame_sink = frame_sink                     # per-frame hand-over (polygons are traced while tracking)
        front_ms, tracker_ms, tracker_ms_of_step = [], [], []
        front_seconds = tracker_seconds = 0.0
        f = 0
        warm_start = None
        if not measure_time and not stage_times:          # front of the next frame and tracker of this frame together
            f, warm_start = self._track_pipelined(chunks, rules, steps)
            chunks = ()
        for chunk in chunks:
            for frames in chunk:
                if f == WARM_FROM:                                # warm speed: from this step on (one GPU wait)
                    torch.cuda.synchronize()
                    warm_start = time.perf_counter()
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
        torch.cuda.synchronize()
        warm = {} if warm_start is None else dict(warm_seconds=time.perf_counter() - warm_start,
                                                  warm_frames=(steps - WARM_FROM) * stream_count)
        report = dict(stats=rules.stats, tiles_computed=rules.tiles_computed, tiles_in_all=rules.tiles_in_all,
                      buckets_in_use=len(rules.tracker.live_buckets()), **warm)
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

    def _track_pipelined(self, chunks, rules, steps):
        """A thread runs the front frame after frame on its own CUDA stream (a copy of each output, so the next front
        step cannot overwrite it) and hands each one over with an event; this thread runs the tracker on the current
        stream. While the tracker works on the CPU (rules, decision reads), the GPU runs the next frame's front.
        Returns (steps tracked, warm start time)."""
        import queue
        import threading
        fronts, done, failure = queue.Queue(maxsize=1), object(), []
        device = torch.cuda.current_device()
        front_stream = torch.cuda.Stream(device=device)

        def own(value):
            if isinstance(value, torch.Tensor):
                return value.clone()
            if isinstance(value, (list, tuple)):
                return type(value)(own(v) for v in value)
            return value

        def front_thread():
            try:
                torch.cuda.set_device(device)
                with torch.cuda.stream(front_stream):
                    g = 0
                    for chunk in chunks:
                        for frames in chunk:
                            found = {key: own(value) for key, value in self.image_model.step(frames, first=g == 0).items()}
                            ready = torch.cuda.Event()
                            ready.record(front_stream)
                            fronts.put((found, ready))
                            g += 1
            except Exception as error:                     # handed to the tracker thread
                failure.append(error)
            fronts.put(done)

        thread = threading.Thread(target=front_thread, daemon=True)
        thread.start()
        tracker_stream = torch.cuda.current_stream()
        f, warm_start = 0, None
        while True:
            item = fronts.get()
            if item is done:
                break
            found, ready = item
            tracker_stream.wait_event(ready)
            for value in found.values():                   # memory made on the front stream, used on this one
                for tensor in (value if isinstance(value, (list, tuple)) else [value]):
                    if isinstance(tensor, torch.Tensor):
                        tensor.record_stream(tracker_stream)
            if f == WARM_FROM:                             # warm speed: from this step on (one GPU wait)
                torch.cuda.synchronize()
                warm_start = time.perf_counter()
            for _ in range(2 if f == 0 else 1):            # SAM 3.1 visits its first frame twice
                rules.step(f, found["scores"], found["boxes"], found["masks"], found["propagation_maps"],
                           found["propagation_position"], found["interactive_maps"])
            f += 1
        thread.join()
        if failure:
            raise failure[0]
        return f, warm_start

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


WARM_FROM = 16          # warm speed is measured from this step of a task on (the first steps compile and fill caches)


def prefetched_chunks(chunks, depth=2):
    """Decode ahead: a thread takes the chunks of `chunks` (on the default CUDA stream) and hands each one over, so
    the NVDEC engine and the CPU side of the next chunk run while the GPU computes the step before. The consumer's stream is marked on
    each tensor (record_stream), so its memory is not reused too early."""
    import queue
    import threading
    ready, done = queue.Queue(maxsize=depth), object()
    device = torch.cuda.current_device()
    failure = []
    stopping = threading.Event()

    def produce():
        # The default stream, as decode_chunks without this thread: decord's NVDEC output is ordered before the copy
        # (torch.stack) on that stream. A separate stream here handed over frames before decord had written them
        # (measured 2026-12-11: 12 of 16 chunks differed). The overlap that remains: the NVDEC engine and the CPU
        # side of the next chunk run while the GPU computes the current step.
        try:
            torch.cuda.set_device(device)
            for chunk in chunks:
                if stopping.is_set():
                    break
                event = torch.cuda.Event()
                event.record(torch.cuda.default_stream(device))
                ready.put((chunk, event))
        except Exception as error:                     # handed to the consumer
            failure.append(error)
        ready.put(done)

    thread = threading.Thread(target=produce, daemon=True)
    thread.start()                                        # at once: the decoders open and seek before the first read

    class Prefetched:
        """the chunks in order; stop() ends the decode early (a job that is sent back unrun)"""
        def __iter__(self):
            return consume()

        def stop(self):
            stopping.set()
            while thread.is_alive():                      # let the producer leave its full queue
                try:
                    ready.get(timeout=0.1)
                except queue.Empty:
                    pass

    def consume():
        consumer = torch.cuda.current_stream()
        while True:
            item = ready.get()
            if item is done:
                break
            chunk, event = item
            consumer.wait_event(event)
            chunk.record_stream(consumer)
            yield chunk
        thread.join()
        if failure:
            raise failure[0]
    return Prefetched()


def decode_chunks(video_path, frames_of_stream, frames_per_call):
    """The frames of all streams, decoded on the GPU (decord + NVDEC) to 1008 x 1008: yields uint8 tensors
    (frames, streams, 1008, 1008, 3). One reader per stream, so each one reads forward."""
    import decord
    from concurrent.futures import ThreadPoolExecutor
    decord.bridge.set_bridge("torch")
    steps = len(frames_of_stream[0])
    assert all(len(frames) == steps for frames in frames_of_stream)
    with ThreadPoolExecutor(len(frames_of_stream), initializer=decord.bridge.set_bridge,
                            initargs=("torch",)) as pool:     # open, seek and decode in parallel (the bridge is per thread)
        readers = list(pool.map(lambda _: decord.VideoReader(str(video_path), ctx=decord.gpu(0), width=IMAGE_SIZE,
                                                             height=IMAGE_SIZE), frames_of_stream))
        for start in range(0, steps, frames_per_call):
            batches = list(pool.map(lambda pair: pair[0].get_batch(list(pair[1][start:start + frames_per_call])),
                                    zip(readers, frames_of_stream)))
            yield torch.stack(batches, 1)


def _gpu_worker(slot, gpu, settings, prompts, tasks, answers):
    """One persistent worker process (`slot`; several slots may share a GPU): the models loaded one time; one task =
    one batch of streams. It always holds its next task: the next task's decode starts while the current one runs,
    and a writer thread finishes a streaming task's files, so the GPU loop does not wait between tasks."""
    import queue
    import threading
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    torch.set_num_threads(settings.cpu_threads_per_worker)
    try:
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(gpu) and torch.cuda.device_count() == 1, (
            f"the worker of GPU {gpu} sees CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r} and "
            f"{torch.cuda.device_count()} GPUs")
        start = time.perf_counter()
        runner = GpuRunner(settings, prompts)
        fixed = torch.cuda.memory_allocated()             # the models: held for the whole life of the worker
        per_stream = [settings.memory_per_stream_gb * 2 ** 30]

        def capacity():
            """streams that fit now: (held + free - decoder room - models) / memory per stream, rounded down to a
            power of two (each new stream count compiles once); PyTorch's cache is capped to the same room"""
            free, total = torch.cuda.mem_get_info()
            room = torch.cuda.memory_reserved() + free - settings.decoder_memory_gb * 2 ** 30
            torch.cuda.set_per_process_memory_fraction(min(1.0, max(0.05, room / total)))
            fits = int((room - fixed) // per_stream[0])
            n = 1
            while n * 2 <= min(fits, settings.streams_per_gpu):
                n *= 2
            return n if fits >= 1 else 0

        def out_of_memory(error):
            text = str(error).lower()
            return isinstance(error, torch.OutOfMemoryError) or "out of memory" in text

        answers.put(("ready", slot, time.perf_counter() - start, f"GPU-{torch.cuda.get_device_properties(0).uuid}",
                     capacity()))
        writes = queue.Queue()

        def writer():                                     # streaming tasks: wait for the tracing, write, then report
            while True:
                item = writes.get()
                if item is None:
                    return
                collector, files, job, report = item
                try:
                    begin = time.perf_counter()
                    collector.write(files)
                    report["polygon_seconds"] = time.perf_counter() - begin
                    answers.put(("done", slot, job, report, capacity()))
                except Exception:
                    answers.put(("failed", slot, traceback.format_exc()))
        write_thread = threading.Thread(target=writer, daemon=True)
        write_thread.start()

        def start_decode(task):
            chunks = decode_chunks(task["video_path"], task["frames_of_stream"], settings.decode_frames)
            return chunks if task.get("stage_times") else prefetched_chunks(chunks)   # stage times: no overlap

        def take_next(have_next, next_task, next_chunks):
            if have_next:
                return next_task, next_chunks
            waited = tasks.get()
            return waited, (start_decode(waited) if waited is not None else None)

        task = tasks.get()
        chunks_now = start_decode(task) if task is not None else None
        while True:
            if task is None:
                writes.put(None)
                write_thread.join()
                return
            try:                                          # the next task, if one is queued: its decode starts now
                next_task = tasks.get_nowait()
                have_next = True
            except queue.Empty:
                next_task, have_next = None, False
            next_chunks = start_decode(next_task) if next_task is not None else None
            if task.get("segment_files"):                 # a streaming job larger than the room now: send it back
                room = capacity()
                if len(task["frames_of_stream"]) > room:
                    if hasattr(chunks_now, "stop"):
                        chunks_now.stop()
                    answers.put(("retry", slot, task, room))
                    task, chunks_now = take_next(have_next, next_task, next_chunks)
                    continue
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            job_start_clock = time.time()
            decode_seconds = [0.0]

            def timed_chunks(chunks=chunks_now, task=task):
                """the decoded chunks; with stage times: the seconds the decode takes (waits for the GPU)"""
                chunks = iter(chunks)                     # a prefetch object or a generator
                while True:
                    begin = time.perf_counter()
                    chunk = next(chunks, None)
                    if chunk is None:
                        return
                    if task.get("stage_times"):
                        torch.cuda.synchronize()
                    decode_seconds[0] += time.perf_counter() - begin
                    yield chunk

            collector = (PolygonCollector(task["frames_of_stream"], len(prompts), settings.cpu_threads_per_worker,
                                          task["native_size"]) if task.get("segment_files") else None)
            try:
                results, report = runner.track(timed_chunks(), len(task["frames_of_stream"][0]),
                                               len(task["frames_of_stream"]), output_size=task["output_size"],
                                               measure_time=bool(task.get("stage_times")), frame_sink=collector)
                torch.cuda.synchronize()
            except Exception as error:                    # less memory than before (another process took it): back
                if not (task.get("segment_files") and out_of_memory(error)):
                    raise
                if hasattr(chunks_now, "stop"):
                    chunks_now.stop()
                collector.pool.shutdown(wait=True, cancel_futures=True)
                results = collector = None
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                per_stream[0] *= 1.25                     # the estimate was too low for this GPU now
                answers.put(("retry", slot, task, capacity()))
                task, chunks_now = take_next(have_next, next_task, next_chunks)
                continue
            used = torch.cuda.max_memory_allocated() - fixed  # measured memory per stream of this job, with margin
            per_stream[0] = max(1.0, 1.15 * used / len(task["frames_of_stream"]))
            report["streams"] = len(task["frames_of_stream"])
            report.update(start_clock=job_start_clock, end_clock=time.time(), frames=len(task["frames_of_stream"][0]))
            report["seconds"] = time.perf_counter() - start
            if task.get("segment_files"):                 # streaming run: the writer thread finishes and reports
                writes.put((collector, task["segment_files"], task["job"], report))
                task, chunks_now = take_next(have_next, next_task, next_chunks)
                continue
            report.pop("tracker_ms_of_step", None)
            if task.get("stage_times"):
                report["decode_seconds"] = decode_seconds[0]
            host = {key: [(ids.numpy(), scores.numpy(), packed) for ids, scores, packed, _ in frames]
                    for key, frames in results.items()}
            answers.put(("done", slot, host, report))
            task, chunks_now = take_next(have_next, next_task, next_chunks)
    except Exception:
        answers.put(("failed", slot, traceback.format_exc()))


# ---------------------------------------------------------------------------------------------- segments
POLYGON_MASK_SIZE = 1008       # masks are made at this size (SAM 3.1's own video-size arithmetic) and stored as polygons


def _mask_polygons(mask):
    """bool/uint8 (H, W) -> list of (points int16 (N, 2), hole): each outer ring followed by its own holes, larger outer
    rings first (the same as raiseai_research.frame_masks.polygons)."""
    import cv2
    contours, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    parent = hierarchy[0][:, 3]
    outers = sorted(np.flatnonzero(parent == -1), key=lambda i: -cv2.contourArea(contours[i]))
    rings = []
    for i in outers:
        rings.append((contours[i][:, 0, :].astype(np.int16), False))
        rings.extend((contours[j][:, 0, :].astype(np.int16), True) for j in np.flatnonzero(parent == i))
    return rings


def _fill_polygons(rings, size, scale):
    """rings -> bool (size, size); scale (one number, or (x scale, y scale)) maps the points to the drawing (the same
    as frame_masks.fill)."""
    import cv2
    out = np.zeros((size, size), np.uint8)
    factor = np.asarray(scale, np.float32).reshape(-1)
    for points, hole in rings:
        p = np.round(points.astype(np.float32) * factor).astype(np.int32)
        cv2.fillPoly(out, [p], 0 if hole else 1)
        if hole:
            cv2.polylines(out, [p], True, 1)
    return out.astype(bool)


def write_segment_polygons(results, frames_of_stream, files, prompt_count, threads, native_size):
    """Per stream: the segment's masks (packed bits at POLYGON_MASK_SIZE) -> polygons, written to its file as columns:
    frame (video frame) int32, prompt int16, object int32 (the segment's own id), score float32, rings (list per row
    of (points, hole)), points in native pixels: traced on the POLYGON_MASK_SIZE mask, then x * W / size, y * H / size
    (native_size = (H, W) of the source video), rounded, int16. Polygons are made in `threads` threads (OpenCV
    releases the GIL)."""
    height, width = native_size
    to_native = np.array([width / POLYGON_MASK_SIZE, height / POLYGON_MASK_SIZE], np.float32)

    def native_polygons(row):
        return [(np.round(points.astype(np.float32) * to_native).astype(np.int16), hole)
                for points, hole in _mask_polygons(np.unpackbits(row, axis=-1, count=POLYGON_MASK_SIZE))]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(threads) as pool:
        for stream, (frames, path) in enumerate(zip(frames_of_stream, files)):
            frame_col, prompt_col, object_col, score_col, packed_rows = [], [], [], [], []
            for local, frame in enumerate(frames):
                for p in range(prompt_count):
                    ids, scores, packed, _ = results[(stream, p)][local]
                    for n in range(len(ids)):
                        frame_col.append(frame)
                        prompt_col.append(p)
                        object_col.append(int(ids[n]))
                        score_col.append(float(scores[n]))
                        packed_rows.append(packed[n])
            rings = list(pool.map(native_polygons, packed_rows, chunksize=64))
            torch.save(dict(frame=np.array(frame_col, np.int32), prompt=np.array(prompt_col, np.int16),
                            object=np.array(object_col, np.int32), score=np.array(score_col, np.float32),
                            rings=rings, first_frame=frames[0], frame_count=len(frames), point_size=tuple(native_size)),
                       path)


class PolygonCollector:
    """The frame sink of a streaming task: each frame's masks (packed bits at POLYGON_MASK_SIZE) are traced into
    polygons in CPU threads while the GPU tracks the next frames; points in native pixels (x * W / size,
    y * H / size, int16). write() saves one file per stream (the columns of write_segment_polygons)."""

    def __init__(self, frames_of_stream, prompt_count, threads, native_size):
        from concurrent.futures import ThreadPoolExecutor
        self.frames_of_stream, self.prompt_count, self.native_size = frames_of_stream, prompt_count, tuple(native_size)
        self.pool = ThreadPoolExecutor(threads)
        self.futures = [[] for _ in frames_of_stream]
        self.frame_futures = []                           # add_gpu: one future per output frame (all streams)
        height, width = native_size
        self.to_native = np.array([width / POLYGON_MASK_SIZE, height / POLYGON_MASK_SIZE], np.float32)

    def _trace(self, frame, prompt, ids, scores, packed):
        rings = [[(np.round(points.astype(np.float32) * self.to_native).astype(np.int16), hole)
                  for points, hole in _mask_polygons(np.unpackbits(packed[n], axis=-1, count=POLYGON_MASK_SIZE))]
                 for n in range(len(ids))]
        return frame, prompt, ids, scores, rings

    def __call__(self, frame, rows):
        for g, (ids, scores, packed, _) in rows.items():
            if len(ids):
                stream, prompt = divmod(g, self.prompt_count)
                self.futures[stream].append(self.pool.submit(
                    self._trace, self.frames_of_stream[stream][frame], prompt, ids.numpy().copy(),
                    scores.numpy().astype(np.float32), packed))

    def add_gpu(self, frame, pair, ids, scores, shown, packed):
        """One output frame with its masks still on the GPU: pair, ids, scores (host, one per object row), shown
        (rows, bool) and packed (rows, H, W / 8) on the GPU. Copied asynchronously into pinned memory; a thread
        waits for the copy's event, keeps the shown rows and traces them. The tracking step does not wait."""
        shown_host = torch.empty(shown.shape, dtype=torch.bool, pin_memory=True)
        packed_host = torch.empty(packed.shape, dtype=torch.uint8, pin_memory=True)
        shown_host.copy_(shown, non_blocking=True)
        packed_host.copy_(packed, non_blocking=True)
        copied = torch.cuda.Event()
        copied.record()
        self.frame_futures.append(self.pool.submit(self._trace_frame, frame, pair, np.asarray(ids), np.asarray(scores),
                                                   shown_host, packed_host, copied))

    def _trace_frame(self, frame, pair, ids, scores, shown_host, packed_host, copied):
        copied.synchronize()                              # waits in this thread only
        shown, packed = shown_host.numpy(), packed_host.numpy()
        out = []
        for r in np.flatnonzero(shown):
            stream, prompt = divmod(int(pair[r]), self.prompt_count)
            rings = [(np.round(points.astype(np.float32) * self.to_native).astype(np.int16), hole)
                     for points, hole in _mask_polygons(np.unpackbits(packed[r], axis=-1, count=POLYGON_MASK_SIZE))]
            out.append((stream, self.frames_of_stream[stream][frame], prompt, int(ids[r]), float(scores[r]), rings))
        return out

    def write(self, files):
        parts_of_stream = [[f.result() for f in futures] for futures in self.futures]
        for future in self.frame_futures:                 # rows of add_gpu -> parts (frame, prompt, ids, scores, rings)
            by_key = {}
            for stream, frame, prompt, object_id, score, rings in future.result():
                by_key.setdefault((stream, frame, prompt), []).append((object_id, score, rings))
            for (stream, frame, prompt), rows in by_key.items():
                parts_of_stream[stream].append((frame, prompt, np.array([r[0] for r in rows], np.int64),
                                                np.array([r[1] for r in rows], np.float32), [r[2] for r in rows]))
        for stream, path in enumerate(files):
            parts = sorted(parts_of_stream[stream], key=lambda part: part[:2])
            frame_col = np.concatenate([np.full(len(ids), f, np.int32) for f, _, ids, _, _ in parts] or [np.zeros(0, np.int32)])
            prompt_col = np.concatenate([np.full(len(ids), p, np.int16) for _, p, ids, _, _ in parts] or [np.zeros(0, np.int16)])
            object_col = np.concatenate([ids.astype(np.int32) for _, _, ids, _, _ in parts] or [np.zeros(0, np.int32)])
            score_col = np.concatenate([s for _, _, _, s, _ in parts] or [np.zeros(0, np.float32)])
            rings = [r for _, _, _, _, rs in parts for r in rs]          # per row: list of (points, hole)
            frames = self.frames_of_stream[stream]
            torch.save(dict(frame=frame_col, prompt=prompt_col, object=object_col, score=score_col,
                            row_ring_count=np.array([len(r) for r in rings], np.int32),
                            ring_point_count=np.array([len(p) for r in rings for p, _ in r], np.int32),
                            ring_hole=np.array([h for r in rings for _, h in r], bool),
                            points=(np.concatenate([p for r in rings for p, _ in r]) if any(rings)
                                    else np.zeros((0, 2), np.int16)),
                            first_frame=frames[0], frame_count=len(frames), point_size=self.native_size), path)
        self.pool.shutdown()


def _segment_rows_of_frame(segment):
    """{frame: (first row, count)} of a segment file's columns (rows are in frame order)."""
    frames, first = np.unique(segment["frame"], return_index=True)
    counts = np.diff(np.append(first, len(segment["frame"])))
    return {int(f): (int(a), int(c)) for f, a, c in zip(frames, first, counts)}


def _ranges(starts, counts):
    """the indices of the ranges [start, start + count) one after another"""
    counts = np.asarray(counts, np.int64)
    total = int(counts.sum())
    if total == 0:
        return np.zeros(0, np.int64)
    before = np.concatenate([[0], np.cumsum(counts)[:-1]])
    return np.repeat(np.asarray(starts, np.int64) - before, counts) + np.arange(total)


def _first_of(counts):
    return np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)


def _rings_of_row(segment, row):
    """the (points, hole) rings of one row of a segment file"""
    if "_first_ring" not in segment:
        segment["_first_ring"] = _first_of(segment["row_ring_count"])
        segment["_first_point"] = _first_of(segment["ring_point_count"])
    a = segment["_first_ring"][row]
    out = []
    for k in range(a, a + segment["row_ring_count"][row]):
        p = segment["_first_point"][k]
        out.append((segment["points"][p:p + segment["ring_point_count"][k]], bool(segment["ring_hole"][k])))
    return out


def _border_votes(earlier, later, shared_frames, prompt_count, match_iou, size, scale):
    """IoU votes {(prompt, earlier object, later object): sum of IoU above match_iou} over the shared frames"""
    rows_a, rows_b = _segment_rows_of_frame(earlier), _segment_rows_of_frame(later)
    votes = {}
    for place in shared_frames:
        fa, ca = rows_a.get(place, (0, 0))
        fb, cb = rows_b.get(place, (0, 0))
        for p in range(prompt_count):
            ra = [r for r in range(fa, fa + ca) if earlier["prompt"][r] == p]
            rb = [r for r in range(fb, fb + cb) if later["prompt"][r] == p]
            if not ra or not rb:
                continue
            a = np.stack([_fill_polygons(_rings_of_row(earlier, r), size, scale).ravel() for r in ra]).astype(np.float32)
            b = np.stack([_fill_polygons(_rings_of_row(later, r), size, scale).ravel() for r in rb]).astype(np.float32)
            shared = a @ b.T
            iou = shared / np.maximum(a.sum(1)[:, None] + b.sum(1)[None] - shared, 1)
            for x, y in zip(*np.nonzero(iou > match_iou)):
                key = (p, int(earlier["object"][ra[x]]), int(later["object"][rb[y]]))
                votes[key] = votes.get(key, 0.0) + float(iou[x, y])
    return votes


def load_segment_file(path):
    """a segment file with its ring and point indexes (made before threads share it)"""
    segment = torch.load(path, weights_only=False)
    segment["_first_ring"] = _first_of(segment["row_ring_count"])
    segment["_first_point"] = _first_of(segment["ring_point_count"])
    return segment


def border_votes(segments, starts, steps_of, i, prompt_count, match_iou=0.5, scale=0.25):
    """the IoU votes of the border between segment i - 1 and segment i (their shared frames)"""
    size = int(round(POLYGON_MASK_SIZE * scale))
    height, width = segments[i]["point_size"]
    return _border_votes(segments[i - 1], segments[i], range(starts[i], starts[i - 1] + steps_of[i - 1]),
                         prompt_count, match_iou, size, (size / width, size / height))


def join_segment_files(files, starts, steps_of, prompt_count, match_iou=0.5, scale=0.25, threads=16,
                       segments=None, votes_of=None):
    """Join the object ids of a video's segment files (video order) by mask IoU on the frames two neighbours share
    (votes of IoU above match_iou over the shared frames, most votes first, one to one; the shared frames come from
    the earlier segment; a later object with no partner gets a new id). steps_of: frames of each segment. The
    borders are matched in `threads` threads (OpenCV draws without the GIL); the ids are then chained in order.
    Returns (segments, joined ids per segment {(prompt, segment id): joined id}, first own frame place per
    segment, borders)."""
    from concurrent.futures import ThreadPoolExecutor
    size = int(round(POLYGON_MASK_SIZE * scale))
    if segments is None or votes_of is None:
        with ThreadPoolExecutor(threads) as pool:
            segments = list(pool.map(load_segment_file, files))
            votes_of = [None] + list(pool.map(
                lambda i: border_votes(segments, starts, steps_of, i, prompt_count, match_iou, scale),
                range(1, len(segments))))
    next_id = [0] * prompt_count
    joined_of, first_own, borders = [], [], []
    for i, seg in enumerate(segments):
        joined = {}
        own = 0 if i == 0 else starts[i - 1] + steps_of[i - 1] - starts[i]
        if i:
            earlier, earlier_joined = segments[i - 1], joined_of[i - 1]
            taken = set()
            for (p, before, later), _ in sorted(votes_of[i].items(), key=lambda item: -item[1]):
                before_joined = earlier_joined.get((p, before))
                if before_joined is not None and (p, later) not in joined and (p, before_joined) not in taken:
                    joined[(p, later)] = before_joined
                    taken.add((p, before_joined))
            last = starts[i - 1] + steps_of[i - 1] - 1
            rows_a, rows_b = _segment_rows_of_frame(earlier), _segment_rows_of_frame(seg)
            fa, ca = rows_a.get(last, (0, 0))
            fb, cb = rows_b.get(last, (0, 0))
            on_a = {(int(earlier["prompt"][r]), earlier_joined.get((int(earlier["prompt"][r]), int(earlier["object"][r]))))
                    for r in range(fa, fa + ca)}
            on_b = {(int(seg["prompt"][r]), joined.get((int(seg["prompt"][r]), int(seg["object"][r]))))
                    for r in range(fb, fb + cb)}
            borders.append(dict(frame=last, ids_ended=len(on_a - on_b), ids_started=sum(1 for x in on_b if x[1] is None)))
        own_rows = np.flatnonzero(seg["frame"] - seg["first_frame"] >= own)
        for p, o in zip(seg["prompt"][own_rows].tolist(), seg["object"][own_rows].tolist()):  # guard-ok: NumPy host arrays, no GPU
            if (p, o) not in joined:
                joined[(p, o)] = next_id[p]
                next_id[p] += 1
        joined_of.append(joined)
        first_own.append(own)
    return segments, joined_of, first_own, borders


def write_camera_polygons(path, segments, joined_of, first_own, prompts, frame_count, extra):
    """One camera file in the format of raiseai_research.frame_masks (FrameMasks reads it): detection rows sorted by
    frame, prompt, score (highest first); frames hashmap; rings; points (native pixels). person / track_person = -1
    (who is who is not part of this step); source = measured (0). Put together with array operations: a segment's
    kept rows are its last rows, so its rings and points are taken as slices, and the sort moves only the row
    columns (rows point to their rings, rings to their points; rings and points stay in segment order)."""
    frame, prompt, score, joined_id, ring_count, first_ring, ring_points, first_point, ring_hole, points = (
        [] for _ in range(10))
    ring_offset = point_offset = 0
    for seg, joined, own in zip(segments, joined_of, first_own):
        kept = np.flatnonzero(seg["frame"] - seg["first_frame"] >= own)
        row0 = int(kept[0]) if len(kept) else len(seg["frame"])
        assert len(kept) == len(seg["frame"]) - row0, "a segment's kept rows must be its last rows"
        seg_first_ring = _first_of(seg["row_ring_count"])
        seg_first_point = _first_of(seg["ring_point_count"])
        ring0 = int(seg_first_ring[row0]) if row0 < len(seg_first_ring) else len(seg["ring_point_count"])
        point0 = int(seg_first_point[ring0]) if ring0 < len(seg_first_point) else len(seg["points"])
        keys = seg["prompt"][row0:].astype(np.int64) * 2 ** 31 + seg["object"][row0:]
        unique, inverse = np.unique(keys, return_inverse=True)
        table = np.array([joined[(int(k >> 31), int(k & (2 ** 31 - 1)))] for k in unique], np.int64)
        frame.append(seg["frame"][row0:]); prompt.append(seg["prompt"][row0:]); score.append(seg["score"][row0:])
        joined_id.append(table[inverse] if len(keys) else np.zeros(0, np.int64))
        ring_count.append(seg["row_ring_count"][row0:])
        first_ring.append(seg_first_ring[row0:] - ring0 + ring_offset)
        ring_points.append(seg["ring_point_count"][ring0:])
        first_point.append(seg_first_point[ring0:] - point0 + point_offset)
        ring_hole.append(seg["ring_hole"][ring0:])
        points.append(seg["points"][point0:])
        ring_offset += len(seg["ring_point_count"]) - ring0
        point_offset += len(seg["points"]) - point0
    frame, prompt, score, joined_id, ring_count, first_ring, ring_points, first_point, ring_hole, points = (
        np.concatenate(x) for x in (frame, prompt, score, joined_id, ring_count, first_ring, ring_points, first_point,
                                    ring_hole, points))
    n = len(frame)
    ring_sum = np.concatenate([[0], np.cumsum(ring_points.astype(np.int64))])   # points before each ring
    row_end = first_ring + ring_count                                            # rings up to the end of each row
    points_of_row = ring_sum[row_end] - ring_sum[first_ring]
    box = np.zeros((n, 4), np.float16)
    has = np.flatnonzero(points_of_row > 0)
    if len(has):                                  # rows in segment order: each row's points follow the row before
        first_point_of_row = ring_sum[first_ring][has]
        box[has, :2] = np.minimum.reduceat(points, first_point_of_row)[:len(has)]
        box[has, 2:] = np.maximum.reduceat(points, first_point_of_row)[:len(has)]
    order = np.lexsort((-score, prompt, frame))
    frame, prompt, score, joined_id, ring_count, first_ring, box = (
        frame[order], prompt[order], score[order], joined_id[order], ring_count[order], first_ring[order], box[order])
    _, track = np.unique(prompt.astype(np.int64) * 2 ** 31 + joined_id, return_inverse=True)
    frames_table = {}
    if n:
        values, first = np.unique(frame, return_index=True)
        counts = np.diff(np.append(first, n))
        frames_table = {int(v): (int(a), int(c)) for v, a, c in zip(values, first, counts)}
    detections = dict(frame=torch.from_numpy(frame.astype(np.int32)), prompt=torch.from_numpy(prompt.astype(np.int16)),
                      score=torch.from_numpy(score.astype(np.float16)), box=torch.from_numpy(box),
                      person=torch.full((n,), -1, dtype=torch.int16), track=torch.from_numpy(track.astype(np.int32)),
                      track_person=torch.full((n,), -1, dtype=torch.int16), source=torch.zeros(n, dtype=torch.int8),
                      first_ring=torch.from_numpy(first_ring.astype(np.int32)),
                      ring_count=torch.from_numpy(ring_count.astype(np.int32)))
    rings = dict(first_point=torch.from_numpy(first_point.astype(np.int64)),
                 point_count=torch.from_numpy(ring_points.astype(np.int32)),
                 hole=torch.from_numpy(ring_hole.astype(bool)))
    out = dict(frames=frames_table, detections=detections, rings=rings, points=torch.from_numpy(points.astype(np.int16)),
               prompts=list(prompts), people=[], sources=["measured", "interpolated", "held"], frame_step=1,
               mask_size=(POLYGON_MASK_SIZE, POLYGON_MASK_SIZE),
               point_size=tuple(segments[0]["point_size"]) if segments else None, frame_count=frame_count, **extra)
    torch.save(out, path)
    return dict(detections=n, tracks=int(track.max()) + 1 if n else 0)


def plan_video_jobs(counts, streams, gpus, overlap, weights=(0.4, 0.3, 0.2, 0.1), shortest=64, tail=False):
    """Segments and jobs of all videos, jobs in run order. Round r covers weights[r] of each video's frames with
    about `gpus` jobs over all videos (each job: `streams` segments of the same length; both videos in every round),
    so later rounds have shorter jobs and the GPUs finish together. Segments chain with `overlap` shared frames.
    tail=True: the last round is not planned; plans[name]["tail_start"] = first frame of its first segment
    (plan_tail_jobs cuts it during the run).
    Returns (plans {name: dict(starts, steps_of)}, jobs [(name, [segment numbers])])."""
    total = sum(counts.values())
    plans, rounds = {}, [[] for _ in weights]
    for name, n in counts.items():
        starts, steps_of, position, covered = [], [], 0, 0.0
        jobs_per_round = max(1, round(gpus * n / total))
        for r, w in enumerate(weights[:-1] if tail else weights):
            count = jobs_per_round * streams
            last = r == len(weights) - 1
            covered += w
            if last:                                      # the last round ends exactly at the last frame
                local, steps = plan_segments(n - position, count, overlap)
                local = [position + s for s in local]
                steps = max(steps, min(shortest, n - position))
            else:
                target = int(covered * n)
                steps = max(shortest, -(-(target - position + (count - 1) * overlap) // count))
                local = [position + j * (steps - overlap) for j in range(count)]
            local = [min(s, n - steps) for s in local]
            first = len(starts)
            starts += local
            steps_of += [steps] * count
            position = local[-1] + steps - overlap
            for j in range(jobs_per_round):
                rounds[r].append((name, list(range(first + j * streams, first + (j + 1) * streams))))
        plans[name] = dict(starts=starts, steps_of=steps_of)
        if tail:
            plans[name]["tail_start"] = position
    order = []
    for round_jobs in rounds:                     # within a round the videos alternate (a GPU's two held jobs mix)
        by_video = {}
        for job in round_jobs:
            by_video.setdefault(job[0], []).append(job)
        lists = list(by_video.values())
        for k in range(max((len(x) for x in lists), default=0)):
            order += [x[k] for x in lists if k < len(x)]
    return plans, order


def plan_tail_jobs(tails, free, speed, streams, overlap, shortest=48, finish=None):
    """The last round, cut so that the GPUs end together.
    tails: {name: (first frame, frame count of the video)}; free: {slot: seconds from now until the slot is free};
    speed: {name: (seconds per job start, seconds per step)}; finish: {name: seconds of the video's join and write
    after its last job}. Each slot gets at most one job of one video; a job of L steps takes start + L * step seconds
    and covers streams * (L - overlap) new frames. Every assignment of the slots to the videos (or to none) is tried;
    the one with the earliest last finish (end of the last job + join) wins.
    Returns [(slot, name, [(first frame, steps) per segment])] in video order."""
    import itertools
    names, slots = list(tails), sorted(free, key=free.get)
    best = None
    choices = itertools.product(range(len(names) + 1), repeat=len(slots)) if (len(names) + 1) ** len(slots) <= 200000 \
        else [tuple(i % len(names) for i in range(len(slots)))]
    for choice in choices:
        ends, lengths = [], {}
        for v, name in enumerate(names):
            mine = [s for s, c in zip(slots, choice) if c == v]
            if not mine:
                break
            first, n = tails[name]
            start, step = speed[name]
            remaining = n - first
            end = (step * ((remaining - overlap) / streams + len(mine) * overlap) + sum(free[s] + start for s in mine)) \
                / len(mine)
            steps = {s: (end - free[s] - start) / step for s in mine}
            if min(steps.values()) < shortest and len(mine) > 1:
                break
            ends.append(end + (finish or {}).get(name, 0.0))
            lengths[name] = steps
        else:
            if best is None or max(ends) < best[0]:
                best = (max(ends), lengths)
    jobs = []
    for name in names:
        first, n = tails[name]
        steps = best[1][name]
        position = first
        for k, slot in enumerate(sorted(steps, key=steps.get, reverse=True)):     # longest job first in the video
            if k == len(steps) - 1:                                                # the last job ends at the last frame
                local, length = plan_segments(n - position, streams, overlap)
                length = max(length, min(shortest, n - position))
                segments = [(min(position + s, n - length), length) for s in local]
            else:
                length = max(shortest, int(round(steps[slot])))
                segments = [(position + j * (length - overlap), length) for j in range(streams)]
                position += streams * (length - overlap)
            jobs.append((slot, name, segments))
    return jobs


def _warm_frames_per_second(reports):
    """Steady speed of the run: per GPU the tracked frames from step WARM_FROM on divided by their seconds (no
    model load, no compile, no first steps), summed over the GPUs that work at the same time. Tracked frames
    include the frames two segments share, so this counts frames the GPUs track, not distinct video frames."""
    per_gpu = {gpu: r["warm_frames"] / r["warm_seconds"] for gpu, r in reports.items() if r.get("warm_seconds")}
    return dict(total=sum(per_gpu.values()), per_gpu=per_gpu)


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
        slots = list(range(len(self.gpus)))              # one worker per entry of gpus; a GPU may appear twice
        self.gpu_of_slot = dict(zip(slots, self.gpus))
        self.tasks = {slot: context.Queue() for slot in slots}
        self.workers = {slot: context.Process(target=_gpu_worker, args=(slot, gpu, settings, self.prompts,
                                                                         self.tasks[slot], self.answers), daemon=True)
                        for slot, gpu in zip(slots, self.gpus)}
        # The GPU of a worker is set in the environment the worker process starts with. Setting it inside the
        # worker function had no effect (measured 2026-12-11: both workers of "GPUs 0 and 3" were on GPU 0;
        # probably an import in the new process reads the GPUs before the function runs, not checked).
        names = ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        before = {name: os.environ.get(name) for name in names}
        try:
            os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(settings.cpu_threads_per_worker)
            for slot, worker in self.workers.items():
                os.environ["CUDA_VISIBLE_DEVICES"] = str(self.gpu_of_slot[slot])
                worker.start()
        finally:
            for name, value in before.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
        self.load_seconds, self.gpu_uuid = {}, {}
        self.capacity = {}
        for _ in self.gpus:
            answer = self._answer()
            self.load_seconds[answer[1]] = answer[2]
            self.gpu_uuid[answer[1]] = answer[3]              # compare with nvidia-smi --query-gpu=index,uuid
            self.capacity[answer[1]] = answer[4] if len(answer) > 4 else self.settings.streams_per_gpu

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
        for number, gpu in enumerate(self.workers):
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
                      warm_frames_per_second=_warm_frames_per_second(reports),
                      reports=reports, settings=dataclasses.asdict(settings), stage_seconds=stage_seconds)
        if keep_segments:
            result["segment_results"] = results
        stage_seconds["result tables"] = time.perf_counter() - start
        if output is not None:
            start = time.perf_counter()
            torch.save(result, output)
            stage_seconds["write"] = time.perf_counter() - start         # not in the file: known after the write
        return result

    def run_videos(self, videos, output_folder, work_folder, rounds=2, overlap=None, first_frames=None,
                   native_sizes=None):
        """All videos in one streaming run. videos: {name: video path}. Each video is cut into segments; 8 (streams
        per GPU) neighbouring segments make one job; all jobs of all videos go into one queue, and a GPU takes the
        next job as soon as it is free (no GPU waits for another, no video waits for another). Each worker writes
        its segments' polygons to work_folder; when all jobs of a video are done, a CPU thread joins the ids at the
        segment borders and writes output_folder/<name>.pt (FrameMasks format) while the GPUs work on.
        rounds: jobs per GPU (about); more rounds balance the GPUs better, fewer rounds have fewer segment starts.
        native_sizes: {name: (height, width)} of the source videos: the polygon points are stored in those pixels
        (default: the size of the decoded video).
        Returns per video: detections, tracks, borders, seconds; and the run's seconds and frames per second."""
        import decord
        from concurrent.futures import ThreadPoolExecutor
        from pathlib import Path
        settings = self.settings
        overlap = settings.segment_overlap if overlap is None else overlap
        output_folder, work_folder = Path(output_folder), Path(work_folder)
        output_folder.mkdir(parents=True, exist_ok=True)
        work_folder.mkdir(parents=True, exist_ok=True)
        counts = {name: min(len(decord.VideoReader(str(path), ctx=decord.cpu(0))), first_frames or 10 ** 9)
                  for name, path in videos.items()}               # first_frames: a test on the start of each video
        all_frames = sum(counts.values())
        native_sizes = dict(native_sizes or {})
        for name, path in videos.items():
            if name not in native_sizes:
                native_sizes[name] = tuple(decord.VideoReader(str(path), ctx=decord.cpu(0))[0].shape[:2])
        plans, planned = plan_video_jobs(counts, settings.streams_per_gpu, len(self.gpus), overlap,
                                         weights=tuple(settings.round_shares), tail=settings.even_end)
        jobs = []
        for name, plan in plans.items():
            plan["files"] = [str(work_folder / f"{name}_segment_{i:04d}.pt") for i in range(len(plan["starts"]))]
            plan["segments_left"] = len(plan["starts"])
            plan["tail_planned"] = "tail_start" not in plan
        for name, mine in planned:
            plan = plans[name]
            jobs.append(dict(job=(name, mine[0]), segments=list(mine), video_path=str(videos[name]),
                             output_size=(POLYGON_MASK_SIZE, POLYGON_MASK_SIZE), native_size=native_sizes[name],
                             frames_of_stream=[list(range(plan["starts"][i], plan["starts"][i] + plan["steps_of"][i]))
                                               for i in mine],
                             segment_files=[plan["files"][i] for i in mine]))
        start = time.perf_counter()
        pending, busy, reports, joins, summary = list(jobs), 0, [], {}, {}
        with ThreadPoolExecutor(max(1, len(videos))) as joiner:
            def join(name):
                begin = time.perf_counter()
                plan = plans[name]
                count = len(plan["files"])
                segments = [plan["loaded"][i].result() for i in range(count)]
                votes_of = [None] + [plan["borders"][i].result() for i in range(1, count)]
                segments, joined, own, borders = join_segment_files(plan["files"], plan["starts"], plan["steps_of"],
                                                                    len(self.prompts), segments=segments,
                                                                    votes_of=votes_of)
                stats = write_camera_polygons(output_folder / f"{name}.pt", segments, joined, own, self.prompts,
                                              counts[name], dict(video=str(videos[name]), settings=dataclasses.asdict(settings)))
                return dict(stats, borders=borders, join_and_write_seconds=time.perf_counter() - begin)
            matcher = ThreadPoolExecutor(settings.cpu_threads_per_worker)   # segment loads and border matching
            dispatched = {}
            for plan in plans.values():
                plan["loaded"], plan["borders"] = {}, {}

            def segments_written(name, numbers):
                """load the new segment files and match every border whose two segments are now written"""
                plan = plans[name]
                for i in numbers:
                    plan["loaded"][i] = matcher.submit(load_segment_file, plan["files"][i])
                for i in numbers:
                    for border in (i, i + 1):
                        if (0 < border < len(plan["files"]) and border not in plan["borders"]
                                and border - 1 in plan["loaded"] and border in plan["loaded"]):
                            plan["borders"][border] = matcher.submit(
                                lambda b=border: border_votes([plan["loaded"][b - 1].result() if k == b - 1 else
                                                               plan["loaded"][b].result() if k == b else None
                                                               for k in range(len(plan["files"]))],
                                                              plan["starts"], plan["steps_of"], b, len(self.prompts)))

            def give(slot):
                """the next job, cut to the slot's capacity (the rest goes back to the front of the queue)"""
                nonlocal busy
                room = max(1, self.capacity.get(slot, settings.streams_per_gpu))
                if not pending:
                    return
                job = pending.pop(0)
                if len(job["segments"]) > room:
                    rest = {k: (v[room:] if k in ("segments", "frames_of_stream", "segment_files") else v)
                            for k, v in job.items()}
                    rest["job"] = (job["job"][0], rest["segments"][0])
                    pending.insert(0, rest)
                    job = {k: (v[:room] if k in ("segments", "frames_of_stream", "segment_files") else v)
                           for k, v in job.items()}
                self.tasks[slot].put(job)
                dispatched[tuple(job["job"])] = job["segments"]
                held[slot].append(job)
                if len(held[slot]) == 1:
                    head_start[slot] = time.perf_counter()
                busy += 1

            in_flight = {slot: 0 for slot in self.workers}
            import collections
            held = {slot: collections.deque() for slot in self.workers}     # even_end: the jobs each slot holds
            head_start = {slot: time.perf_counter() for slot in self.workers}
            slots_done = set()                                            # slots that finished a job (compiled)

            def job_speed(name):
                """(seconds per job start, seconds per step) of a video's jobs, from the reports of this run"""
                mine = [r for r in reports if r.get("video") == name and r.get("warm_seconds")] or \
                    [r for r in reports if r.get("warm_seconds")]
                step = sum(r["warm_seconds"] for r in mine) / sum(r["warm_frames"] / r["streams"] for r in mine)
                later = [r["seconds"] - step * r["frames"] for r in mine if not r.get("first_of_slot")]
                return float(np.median(later)) if later else 5.0, step

            def plan_tail():
                """even_end: the last round of every video, one job per slot, cut to end together"""
                nonlocal busy
                now = time.perf_counter()
                tails = {name: (plan["tail_start"], counts[name]) for name, plan in plans.items()
                         if not plan["tail_planned"]}
                speed = {name: job_speed(name) for name in tails}
                firsts = [r["seconds"] - speed[r["video"]][1] * r["frames"] for r in reports
                          if r.get("first_of_slot") and r.get("video") in speed]
                first_start = float(np.median(firsts)) if firsts else 30.0
                free = {}
                for slot in self.workers:
                    if self.capacity.get(slot, settings.streams_per_gpu) < settings.streams_per_gpu:
                        continue                                  # a slot with less room takes no tail job
                    t = head_start[slot]
                    for k, job in enumerate(held[slot]):
                        name, steps = job["job"][0], len(job["frames_of_stream"][0])
                        job_start = (first_start if slot not in slots_done and k == 0
                                     else speed.get(name, job_speed(name))[0])
                        t = max(t + job_start + speed.get(name, job_speed(name))[1] * steps, now + 1.0) if k == 0 \
                            else t + job_start + speed.get(name, job_speed(name))[1] * steps
                    free[slot] = max(t, now) - now
                finish = {}                           # join and write after the last job: ~2 us per detection
                for name in tails:
                    plan = plans[name]
                    loaded = [i for i, future in plan["loaded"].items() if future.done()]
                    rows = sum(len(plan["loaded"][i].result()["frame"]) for i in loaded)
                    frames = sum(plan["steps_of"][i] - overlap for i in loaded)
                    finish[name] = 2e-6 * rows / max(frames, 1) * counts[name] if frames else 0.0
                for slot, name, segments in plan_tail_jobs(tails, free, speed, settings.streams_per_gpu, overlap,
                                                           finish=finish):
                    plan = plans[name]
                    first = len(plan["starts"])
                    for s, length in segments:
                        plan["starts"].append(s)
                        plan["steps_of"].append(length)
                        plan["files"].append(str(work_folder / f"{name}_segment_{len(plan['files']):04d}.pt"))
                    plan["segments_left"] += len(segments)
                    mine = list(range(first, first + len(segments)))
                    job = dict(job=(name, first), segments=mine, video_path=str(videos[name]),
                               output_size=(POLYGON_MASK_SIZE, POLYGON_MASK_SIZE), native_size=native_sizes[name],
                               frames_of_stream=[list(range(s, s + length)) for s, length in segments],
                               segment_files=[plan["files"][i] for i in mine])
                    jobs.append(job)
                    self.tasks[slot].put(job)
                    dispatched[(name, first)] = mine
                    held[slot].append(job)
                    if len(held[slot]) == 1:
                        head_start[slot] = now
                    in_flight[slot] += 1
                    busy += 1
                for plan in plans.values():
                    plan["tail_planned"] = True
                print(f"even end: last round planned {now - start:.0f} s into the run; GPUs free in "
                      f"{ {s: round(v) for s, v in free.items()} } s; join after the last job "
                      f"{ {n: round(v, 1) for n, v in finish.items()} } s", flush=True)

            def top_up(slot):
                """a worker holds its next job while many are left; near the end it gets one only when it is free, so
                the fastest workers take the last jobs (measured 15:47: 5 of 8 GPUs idle 27-40 s at the end)"""
                depth = 2 if len(pending) >= len(self.workers) else 1
                while in_flight[slot] < depth and pending:
                    give(slot)
                    in_flight[slot] += 1

            slots = list(self.workers)
            for depth in (1, 2):                      # every GPU gets one job before any GPU gets a second; the
                for slot in (slots if depth == 1 else slots[1:] + slots[:1]):     # second pass starts one GPU later
                    if in_flight[slot] < depth and pending and (depth == 1 or len(pending) >= len(self.workers)):
                        give(slot)
                        in_flight[slot] += 1
            retries = 0
            while busy:
                answer = self._answer()
                busy -= 1
                slot = answer[1]
                if answer[0] == "retry":                  # the worker had less memory: the job goes back, cut smaller
                    _, _, job, room = answer
                    self.capacity[slot] = room
                    retries += 1
                    held[slot] = collections.deque(j for j in held[slot] if j["job"] != job["job"])
                    head_start[slot] = time.perf_counter()
                    pending.insert(0, job)
                    in_flight[slot] -= 1
                    if room:
                        top_up(slot)
                    elif busy == 0:                       # no worker has room at all: wait a little, try again
                        time.sleep(5)  # guard-ok: no job runs anywhere, wait for GPU memory to free
                        self.capacity[slot] = 1
                        top_up(slot)
                    continue
                _, _, (name, first), report = answer[:4]
                segments_written(name, dispatched.pop((name, first), []))
                if len(answer) > 4:
                    self.capacity[slot] = answer[4]
                report["gpu"] = slot
                report["video"] = name
                report["first_of_slot"] = slot not in slots_done
                slots_done.add(slot)
                reports.append(report)
                held[slot] = collections.deque(j for j in held[slot] if tuple(j["job"]) != (name, first))
                head_start[slot] = time.perf_counter()
                plans[name]["segments_left"] -= report.get("streams", 0) or 0
                in_flight[slot] -= 1
                top_up(slot)
                if not pending and in_flight[slot] == 0 and any(not plan["tail_planned"] for plan in plans.values()):
                    plan_tail()
                for done_name, plan in plans.items():
                    if plan["segments_left"] <= 0 and plan["tail_planned"] and done_name not in joins:
                        joins[done_name] = joiner.submit(join, done_name)
            gpu_seconds = time.perf_counter() - start
            for name, future in joins.items():
                summary[name] = future.result()
            matcher.shutdown()
        seconds = time.perf_counter() - start
        tracked = sum(len(job["frames_of_stream"]) * len(job["frames_of_stream"][0]) for job in jobs)
        return dict(videos=summary, seconds=seconds, gpu_seconds=gpu_seconds, video_frames=all_frames,
                    video_frames_per_second=all_frames / seconds, tracked_frames=tracked,
                    steady_tracked_frames_per_second=sum(r["warm_frames"] for r in reports if r.get("warm_seconds")) /
                    max(1e-9, sum(r["warm_seconds"] for r in reports if r.get("warm_seconds"))) * len(self.gpus),
                    polygon_seconds_per_job=float(np.mean([r["polygon_seconds"] for r in reports])),
                    jobs=len(jobs), reports=reports)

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
