"""SAM 3.1's tracking rules for all (stream, prompt) pairs at once, on sam3.batched_tracker.BatchedTracker.

SAM 3.1 runs one session per (stream, prompt) and makes its decisions per session in Python (sam3_multiplex_base.py:
_det_track_one_frame_impl). This class makes the same decisions for all pairs with tensors of fixed shape, and drives
BatchedTracker (SAM 3.1's tracker network for all buckets in one step). All thresholds are read
from the built SAM 3.1 model, so they are the ones SAM 3.1's builder sets.

Words:
  pair     one (stream, prompt) = one SAM 3.1 session. Row g = stream * prompts + prompt.
  object   one tracked object of a pair. A pair has an object table with 16 places (SAM 3.1 max_num_objects), in the
           order of the object ids (= the order in which SAM 3.1 keeps its objects). Removed objects leave the table
           and the others move up.
  bucket   one SAM 3.1 tracker state (16 slots) in BatchedTracker. A pair has one bucket, or more when it removed
           objects and later got new ones (a removed slot is never used again).

One frame, the same order as SAM 3.1:
  1. propagate all buckets (BatchedTracker.propagate)
  2. association of detections and objects (IoM), hotstart counters and removal decisions, reconditioning masks
     (every 16th frame), overlap suppression after occlusion                              -> all on the GPU, no host read
  3. ONE host read of the small decision tensors (new detections, removals, reconditioning)
  4. reconditioned objects (BatchedTracker.add_objects(slots=...)), then the memory of the frame from the final
     masks (BatchedTracker.encode_memory, all buckets of a pair compete in the area step)
  5. new objects (add_objects, then SAM 3.1's second memory encode of that bucket), then removals
  6. confirmation counters; the output of frame f - 2 (SAM 3.1 hides an object on a frame when it is not confirmed
     two frames later)

Facts about SAM 3.1 this code copies on purpose (read in the source, sam3 package of 2026-12):
  - The GPU hotstart path never fills "removed_obj_ids" or "suppressed_obj_ids", so SAM 3.1's output only hides
    unconfirmed objects; the 15-frame hotstart buffer has no other effect on the output. A removed object stays
    visible on its earlier frames and on the frame of its removal.
  - With no objects in a session a detection becomes a new object from score >= 0.65 alone (the "too close to the
    image border" test is not applied there).
  - The IoU of the overlap suppression is made from an intersection count rounded to bfloat16 (torch.mm under
    autocast).
"""
import numpy as np
import torch
import torch.nn.functional as F

from sam3.batched_tracker import EMPTY, NO_OBJECT_LOGIT, SLOTS, BatchedTracker

OBJECTS = 16                      # places in the object table of a pair (SAM 3.1 max_num_objects)
HIGH_CONFIDENCE = 0.8             # SAM 3.1's HIGH_CONF_THRESH (a constant in its code)
BORDER_MARGIN = 0.025             # SAM 3.1's _suppress_detections_close_to_boundary default

def _to_gpu(array, device):
    """host array -> GPU without a CPU wait: copied into pinned memory, then sent with non_blocking (a copy from
    ordinary NumPy memory makes the CPU wait for the GPU)"""
    return torch.from_numpy(np.ascontiguousarray(array)).pin_memory().to(device, non_blocking=True)

NEVER_OCCLUDED, REMOVED_OCCLUDED = -1, 100000


class BatchedTrackingRules:
    """SAM 3.1's rules for stream_count x prompt_count pairs.

    demo: SAM 3.1's video model (predictor.model); its tracker and its settings are used.
    video_size: height = width of the video SAM 3.1 gives its output masks in (the sessions here: 1008).
    candidates: detections per pair that enter the rules (those SAM 3.1 keeps, or with score >= new_det_thresh).
    spare_buckets: buckets above one per pair.
    memory_on_tiles: True = the memory encoder's mask work only on tiles near the objects
        (BatchedTracker.encode_memory_on_tiles); False = on the whole map (BatchedTracker.encode_memory).
    tracker_options: passed to BatchedTracker (region_attention, region_margin, full_pass_every, ...).
    After the constructor: batched_reconditioning (True = the interactive mask head one time per stream),
    output_objects_that_exist (True = output masks only for the objects that exist; the same output),
    output_size (None = masks at 288 x 288; (height, width) = masks at this size, needs
    output_objects_that_exist), stage_ms ({} = sum of ms per stage; this waits for the GPU).
    """

    def __init__(self, demo, stream_count, prompt_count, frames_in_video, video_size, candidates=16,
                 spare_buckets=16, memory_on_tiles=False, reacquire_lost_objects=False, evict_empty_after=0,
                 **tracker_options):
        # reacquire_lost_objects: an object whose mask is empty (the tracker lost it) takes a detection that would
        #   start a new object when that detection covers the object's last mask with IoM >= SAM 3.1's object match
        #   threshold; the object is set from the detection's mask (SAM 3.1's reconditioning path) and keeps its id.
        # evict_empty_after: N > 0: when a pair's 16 places are full and this frame's new detections need places,
        #   objects whose mask was empty on N frames or more in a row leave, longest-empty first (SAM 3.1 never
        #   removes an object after its hotstart window, so dead objects can fill a pair and block new ones).
        self.reacquire_lost_objects, self.evict_empty_after = reacquire_lost_objects, evict_empty_after
        assert demo.use_iom_recondition and demo.suppress_det_close_to_boundary and demo.masklet_confirmation_enable
        assert not demo.decrease_trk_keep_alive_for_empty_masklets and not demo.o2o_matching_masklets_enable
        assert demo.fill_hole_area == 0 and demo.sprinkle_removal_area == 0 and demo.max_num_objects == OBJECTS
        assert demo.reconstruction_bbox_iou_thresh <= 0 and not demo.suppress_unmatched_only_within_hotstart
        assert not demo.allow_unoccluded_to_suppress and not demo.reapply_no_object_pointer
        assert demo.tracker.is_multiplex_dynamic and demo.recondition_every_nth_frame > 0
        self.detection_score = demo.score_threshold_detection                 # 0.4
        self.new_score = demo.new_det_thresh                                  # 0.65
        self.match_iom = demo.assoc_iou_thresh                                # 0.1
        self.object_match_iom = demo.trk_assoc_iou_thresh                     # 0.5
        self.recondition_iom = demo.iom_thresh_recondition                    # 0.5
        self.recondition_every = demo.recondition_every_nth_frame             # 16
        self.hotstart_delay = demo.hotstart_delay                             # 15
        self.hotstart_unmatched = demo.hotstart_unmatch_thresh                # 8
        self.hotstart_duplicate = demo.hotstart_dup_thresh                    # 8
        self.keep_alive_start = demo.init_trk_keep_alive                      # 0
        self.keep_alive_low, self.keep_alive_high = demo.min_trk_keep_alive, demo.max_trk_keep_alive   # -4, 8
        self.occlusion_iou = demo.suppress_overlapping_based_on_recent_occlusion_threshold             # 0.7
        self.confirm_after = demo.masklet_confirmation_consecutive_det_thresh                          # 3
        self.output_delay = self.confirm_after - 1                            # frames (SAM 3.1: unconfirmed at f + 2)
        self.streams, self.prompts, self.frames = stream_count, prompt_count, frames_in_video
        self.memory_on_tiles = memory_on_tiles            # True = BatchedTracker.encode_memory_on_tiles
        self.tiles_computed = self.tiles_in_all = 0
        self.batched_reconditioning = False               # True = BatchedTracker.recondition_objects
        self.output_size = None                           # (height, width) of the output masks; None = 288 x 288
        self.frame_sink = None          # called (frame, {pair: row}) when a frame is output; its masks are then not kept
        self.output_objects_that_exist = False            # True = _emit_objects_that_exist (the same output as _emit)
        self.pairs = G = stream_count * prompt_count
        self.candidates, self.video_size = candidates, video_size
        self.tracker = T = BatchedTracker(demo.tracker, G + spare_buckets, stream_count, frames_in_video,
                                          **tracker_options)
        self.device = dev = T.device
        self.scratch = B = T.capacity - 1                                     # BatchedTracker's scratch row
        N, long = OBJECTS, torch.int64
        size = T.mask_size
        # what SAM 3.1 keeps as "the masks / scores of the frame" per bucket (propagated, or set from a mask)
        self.stored_masks = torch.full((B + 1, SLOTS, size, size), NO_OBJECT_LOGIT, device=dev)
        self.stored_scores = torch.full((B + 1, SLOTS), NO_OBJECT_LOGIT, device=dev)
        # object tables: numpy is the truth for ids and places (they change only on rare events), the GPU has a copy
        self.count = np.zeros(G, np.int64)
        self.object_id = np.full((G, N), -1, np.int64)
        self.object_bucket = np.full((G, N), B, np.int64)
        self.object_slot = np.tile(np.arange(N), (G, 1))
        self.next_id = np.zeros(G, np.int64)
        self.first_score = np.zeros((G, N), np.float32)                       # detection score when the object began
        self.pair_buckets = [[] for _ in range(G)]                            # in the order SAM 3.1 keeps its states
        self.pair_of_bucket = np.arange(B + 1)
        self.alive = torch.zeros(G, N, dtype=torch.bool, device=dev)
        self.ids = torch.full((G, N), -1, dtype=long, device=dev)
        self.bucket = torch.full((G, N), B, dtype=long, device=dev)
        self.slot = torch.arange(N, device=dev).repeat(G, 1)
        self.group = torch.arange(B + 1, device=dev)
        # counters of SAM 3.1's hotstart, occlusion and confirmation rules, per object place
        self.first_frame = torch.zeros(G, N, dtype=long, device=dev)
        self.unmatched_frames = torch.zeros(G, N, dtype=long, device=dev)
        self.keep_alive = torch.zeros(G, N, dtype=long, device=dev)
        self.last_occluded = torch.full((G, N), NEVER_OCCLUDED, dtype=long, device=dev)
        self.shared_detection_frames = torch.zeros(G, N, N, dtype=long, device=dev)
        self.confirmed = torch.zeros(G, N, dtype=torch.bool, device=dev)
        self.matched_in_a_row = torch.zeros(G, N, dtype=long, device=dev)
        self.place = torch.arange(N, device=dev)
        self.records, self.results = {}, {(s, p): [None] * frames_in_video
                                          for s in range(stream_count) for p in range(prompt_count)}
        self.emitted = -1
        self.stats = dict(new_objects=0, removed=0, reconditioned=0, new_buckets=0, most_candidates=0,
                          dropped_for_limit=0, added_on_start_frame_of_old_bucket=0, most_buckets=0)
        self.stage_ms = None                                                  # dict = sum of ms per stage (syncs the GPU)

    def _stage(self, name):
        """with stage_ms set: the time since the last call goes to `name` (waits for the GPU, so only for profiling)"""
        if self.stage_ms is None:
            return
        import time
        torch.cuda.synchronize()
        now = time.perf_counter()
        if name is not None:
            self.stage_ms[name] = self.stage_ms.get(name, 0.0) + 1000 * (now - self._stage_start)
        self._stage_start = now

    # ------------------------------------------------------------------ step 2: decisions on the GPU
    def _decide(self, f, scores, boxes, masks, narrow=False):
        """SAM 3.1's decisions (_decide_sam31), then the identity options reacquire_lost_objects and
        evict_empty_after"""
        plan = self._decide_sam31(f, scores, boxes, masks, narrow)
        if self.reacquire_lost_objects:
            self._reacquire(plan)
        if self.evict_empty_after:
            self._evict_when_full(plan)
        return plan

    def _reacquire(self, plan):
        """reacquire_lost_objects (see __init__); a lost object with a matching new detection is a rare event, its
        small work goes to the host"""
        N, G = plan["final"].shape[1], self.pairs
        if getattr(self, "last_masks", None) is None:
            size = plan["final"].shape[-1]
            self.last_masks = torch.zeros(G, OBJECTS, size, size, dtype=torch.bool, device=self.device)
            self.last_ids = torch.full((G, OBJECTS), -2, dtype=torch.int64, device=self.device)
            self.stats["reacquired"] = 0
        alive, ids = self.alive[:, :N], self.ids[:, :N]
        changed = self.last_ids[:, :N] != ids                           # another object is in this place now
        self.last_masks[:, :N][changed] = False
        self.last_ids[:, :N] = ids
        final_on = plan["final"] > 0
        area = final_on.flatten(2).sum(2)
        lost = alive & (area == 0) & self.last_masks[:, :N].flatten(2).any(2)
        new = plan["is_new"]
        rows = torch.nonzero(lost.any(1) & new.any(1))[:, 0]
        if len(rows):
            d = ((plan["masks"][rows] > 0) & new[rows][..., None, None]).flatten(2).float()
            o = (self.last_masks[rows, :N] & lost[rows][..., None, None]).flatten(2).float()
            iom = (d @ o.transpose(1, 2)) / (torch.minimum(d.sum(2)[:, :, None], o.sum(2)[:, None, :]) + 1e-8)
            iom_host = iom.cpu().numpy()  # guard-ok: rare event, a few rows
            for r, g in enumerate(rows.tolist()):  # guard-ok: rare event, a few rows
                pairs = sorted(((iom_host[r, k, n], k, n) for k, n in zip(*np.nonzero(iom_host[r] >= self.object_match_iom))),
                               reverse=True)
                used_k, used_n = set(), set()
                for _, k, n in pairs:
                    if k in used_k or n in used_n:
                        continue
                    used_k.add(k)
                    used_n.add(n)
                    if plan["detection_of_object"] is None:
                        plan["detection_of_object"] = torch.full((G, N), -1, dtype=torch.int64, device=self.device)
                    plan["is_new"][g, k] = False
                    plan["detection_of_object"][g, n] = int(k)
                    plan["final"][g, n] = plan["masks"][g, k].float()
                    self.stats["reacquired"] += 1
            final_on = plan["final"] > 0
            area = final_on.flatten(2).sum(2)
        there = alive & (area > 0)
        self.last_masks[:, :N][there] = final_on[there]

    def _evict_when_full(self, plan):
        """evict_empty_after (see __init__): the objects that leave are added to plan["remove"]"""
        most_ids = 8192                                                  # object ids per pair the counter can hold
        if getattr(self, "empty_frames", None) is None:
            self.empty_frames = torch.zeros(self.pairs, most_ids + 1, dtype=torch.int64, device=self.device)
        N = plan["final"].shape[1]
        alive = self.alive[:, :N]
        ids = torch.where(alive, self.ids[:, :N], most_ids).clamp(max=most_ids)   # most_ids = a place nobody reads
        empty = alive & ((plan["final"] > 0).flatten(2).sum(2) == 0)
        count = torch.where(empty, self.empty_frames.gather(1, ids) + 1, 0)
        self.empty_frames.scatter_(1, ids, count)
        missing = (alive.sum(1) + plan["is_new"].sum(1) - OBJECTS).clamp(min=0)
        eligible = alive & (count >= self.evict_empty_after)
        order = torch.argsort(torch.where(eligible, count, -1), dim=1, descending=True, stable=True)
        rank = torch.argsort(order, dim=1)
        plan["remove"][:, :N] |= eligible & (rank < missing[:, None])

    def _decide_sam31(self, f, scores, boxes, masks, narrow=False):
        """association, hotstart, reconditioning masks, occlusion suppression; fills BatchedTracker.final_masks.
        No host read. scores (G, D) float, boxes (G, D, 4) xyxy in 0..1, masks (G, D, 288, 288) logits."""
        T, G, N, K = self.tracker, self.pairs, OBJECTS, min(self.candidates, scores.shape[1])
        # exact fix "objects_that_exist": only the first N object places (the tables have no gaps; a place not in
        # use has an empty mask, matches nothing, and its counters are set new at the end of the step)
        if narrow:
            N = max(1, int(self.count.max()))
        alive, first_frame = self.alive[:, :N], self.first_frame[:, :N]
        # --- the detections SAM 3.1 keeps (score, border), in SAM 3.1's order (kept ones first)
        x = (boxes[..., 0] + boxes[..., 2]) / 2
        y = (boxes[..., 1] + boxes[..., 3]) / 2
        inside = (x > BORDER_MARGIN) & (x < 1 - BORDER_MARGIN) & (y > BORDER_MARGIN) & (y < 1 - BORDER_MARGIN)
        kept = (scores > self.detection_score) & inside
        order = kept.argsort(dim=1, descending=True)              # as SAM 3.1 (checked: equal to its 1-D argsort)
        candidate = (kept | (scores >= self.new_score)).gather(1, order)
        pick = torch.argsort((~candidate).to(torch.uint8), dim=1, stable=True)[:, :K]
        index = order.gather(1, pick)                             # (G, K) query index of each candidate
        valid = candidate.gather(1, pick)
        d_kept = kept.gather(1, index) & valid
        d_score = scores.gather(1, index).float()
        rows = torch.arange(G, device=self.device)[:, None]
        d_masks = masks[rows, index]                              # (G, K, 288, 288)
        # --- the objects: stored masks of the frame, in table order
        object_masks = self.stored_masks[self.bucket[:, :N], self.slot[:, :N]]             # (G, N, 288, 288)
        object_scores = self.stored_scores[self.bucket[:, :N], self.slot[:, :N]]
        # --- SAM 3.1's _associate_det_trk_compilable (IoM)
        det_bin = ((d_masks > 0) & d_kept[..., None, None]).flatten(2).float()
        obj_bin = (object_masks > 0).flatten(2).float()
        shared = det_bin @ obj_bin.transpose(1, 2)                                         # exact counts
        det_area, obj_area = det_bin.sum(2), obj_bin.sum(2)
        iom = shared / (torch.minimum(det_area[:, :, None], obj_area[:, None, :]) + 1e-8)
        object_matched = (iom >= self.object_match_iom).any(1)
        object_seen = obj_area > 0
        object_unmatched = object_seen & ~object_matched
        has_objects = alive.any(1)
        is_new = (d_score >= self.new_score) & torch.where(
            has_objects[:, None], d_kept & ~(iom >= self.match_iom).any(2), valid)
        strong = iom >= self.recondition_iom
        ambiguous = (strong.sum(1) > 1)[:, None, :] | (strong.sum(2) > 1)[:, :, None]
        iom = torch.where(ambiguous, 0.0, iom)
        best_object = iom.argmax(2)                                                        # (G, K)
        confident = (d_score >= HIGH_CONFIDENCE) & d_kept & ~is_new
        strong_match = iom.amax(2) >= self.recondition_iom
        match = iom >= self.match_iom                                                      # (G, K, N)
        # --- SAM 3.1's _process_hotstart_gpu
        matched = match.any(1)                                                             # (G, N)
        keep_alive = torch.where(matched, self.keep_alive[:, :N] + 1, self.keep_alive[:, :N] - 1).clamp(
            self.keep_alive_low, self.keep_alive_high)
        unmatched_frames = self.unmatched_frames[:, :N] + object_unmatched
        many = (match & (match.sum(2, keepdim=True) > 1)).float()
        together = (many.transpose(1, 2) @ many).long()
        together = torch.triu(together, diagonal=1)
        shared_detection_frames = self.shared_detection_frames[:, :N, :N] + together
        young = first_frame > f - self.hotstart_delay
        earlier = first_frame[:, :, None] < first_frame[:, None, :]
        most_shared = torch.where(earlier, shared_detection_frames, 0).amax(1)
        remove = alive & young & ((unmatched_frames >= self.hotstart_unmatched)
                                  | (most_shared >= self.hotstart_duplicate))
        # --- reconditioning (every 16th frame): the object takes the detection's mask where the two disagree
        final = object_masks
        detection_of_object = None
        if f % self.recondition_every == 0:
            chosen = d_kept & confident & strong_match
            chosen &= object_scores.sigmoid().gather(1, best_object) > HIGH_CONFIDENCE
            detection_of_object = torch.full((G, N + 1), -1, dtype=torch.int64, device=self.device)
            detection_of_object.scatter_(1, torch.where(chosen, best_object, N),
                                         torch.arange(K, device=self.device).expand(G, K))
            detection_of_object = detection_of_object[:, :N]
            takes = detection_of_object >= 0
            new = d_masks[rows, detection_of_object.clamp(min=0)].float()
            final = torch.where(takes[..., None, None] & ((new > 0) != (final > 0)), new, final)
        # --- SAM 3.1's _suppress_overlapping_based_on_recent_occlusion
        binary = (final > 0).flatten(2).float()
        area = binary.sum(2)
        shared = (binary @ binary.transpose(1, 2)).to(torch.bfloat16).float()   # torch.mm under autocast in SAM 3.1
        iou = shared / (area[:, :, None] + area[:, None, :] - shared).clamp(min=1)
        pairs = torch.triu(iou >= self.occlusion_iou, diagonal=1)
        occluded_at = torch.where(remove, REMOVED_OCCLUDED, self.last_occluded[:, :N])
        a, b = occluded_at[:, :, None], occluded_at[:, None, :]
        suppress = (pairs & (a > b) & (b > -1)).any(2) | (pairs & (b > a) & (a > -1)).any(1)
        last_occluded = torch.where((area == 0) | suppress, f, occluded_at)
        final = torch.where(suppress[..., None, None], -10.0, final)
        # exact fix "no_unused_final_masks": the tile encoder reads plan["final"], not T.final_masks
        tiles_read_the_plan = self.memory_on_tiles and "no_unused_final_masks" in T.exact_fixes
        if not tiles_read_the_plan:
            T.final_masks.fill_(NO_OBJECT_LOGIT)
            T.final_masks[self.bucket[:, :N], self.slot[:, :N]] = final
        if N == OBJECTS:
            self.keep_alive, self.unmatched_frames, self.last_occluded = keep_alive, unmatched_frames, last_occluded
            self.shared_detection_frames = shared_detection_frames
        else:       # the places after N keep their start values; the outputs get all 16 places
            self.keep_alive[:, :N], self.unmatched_frames[:, :N] = keep_alive, unmatched_frames
            self.last_occluded[:, :N] = last_occluded
            self.shared_detection_frames[:, :N, :N] = shared_detection_frames
            more = OBJECTS - N
            remove = torch.cat([remove, remove.new_zeros(G, more)], 1)
            matched = torch.cat([matched, matched.new_zeros(G, more)], 1)
            object_scores = torch.cat([object_scores, object_scores.new_full((G, more), NO_OBJECT_LOGIT)], 1)
        return dict(is_new=is_new, score=d_score, masks=d_masks, remove=remove, matched=matched, final=final,
                    object_scores=object_scores, detection_of_object=detection_of_object,
                    candidates=candidate.sum(1).amax(), suppress=suppress, index=index)

    # ------------------------------------------------------------------ SAM 3.1's stored masks after "set from a mask"
    def _store_after_masks(self, f, bucket, slots, masks, made):
        """What SAM 3.1 keeps as the masks and scores of the frame for one bucket after objects were set from
        masks (add_new_masks + propagate_in_video_preflight): the objects set now are +1024 / -1024 at video size,
        without the area of the other masks set in the same call, resized to 288 with antialias; the other objects
        of the bucket keep their masks. masks (n, 1152, 1152) bool; made = the result of BatchedTracker.add_objects."""
        T, V = self.tracker, self.video_size
        index = torch.as_tensor(slots, device=self.device)
        self.stored_scores[bucket, index] = made["object_score_logits"].float()
        if T.conditioning_frame[bucket] == f and not self._bucket_began_now:
            # the bucket's own start frame, visited a second time: SAM 3.1 only merges the new masks
            self.stored_masks[bucket, index] = made["mask_logits"]
            return
        size = T.mask_size
        given = F.interpolate(masks[:, None].float(), size=(V, V), mode="bilinear", align_corners=False,
                              antialias=True) > 0.5                                        # (n, 1, V, V)
        others = (given.sum(0, keepdim=True) - given.long()) > 0                           # the other masks of the call
        at_video = torch.where(given & ~others, -NO_OBJECT_LOGIT, NO_OBJECT_LOGIT)
        self.stored_masks[bucket, index] = F.interpolate(at_video, size=(size, size), mode="bilinear",
                                                         align_corners=False, antialias=True)[:, 0]

    def _store_after_masks_of_all(self, f, calls, made_all):
        """_store_after_masks for all reconditioning calls of a frame in one pass (the same arithmetic; each mask
        is resized alone, the "other masks of the call" are summed per call). calls: list of (bucket, slots,
        masks (n, 1152, 1152) bool); made_all: the results of BatchedTracker.recondition_objects."""
        T, V, dev, size = self.tracker, self.video_size, self.device, self.tracker.mask_size
        counts = [len(slots) for _, slots, _ in calls]
        call_of_object = torch.repeat_interleave(torch.arange(len(calls), device=dev),
                                                 torch.as_tensor(counts, device=dev))
        bucket = torch.as_tensor([b for b, _, _ in calls], device=dev)[call_of_object]
        slot = torch.as_tensor([s for _, slots, _ in calls for s in slots], device=dev)
        self.stored_scores[bucket, slot] = torch.cat([made["object_score_logits"] for made in made_all]).float()
        masks = torch.cat([given for _, _, given in calls])
        parts = [slice(start, start + 64) for start in range(0, len(masks), 64)]
        given = torch.cat([F.interpolate(masks[part, None].float(), size=(V, V), mode="bilinear", align_corners=False,
                                         antialias=True) > 0.5 for part in parts])            # (R, 1, V, V)
        total = torch.zeros(len(calls), 1, V, V, dtype=torch.int32, device=dev).index_add_(
            0, call_of_object, given.to(torch.int32))
        for part in parts:
            others = (total[call_of_object[part]] - given[part].to(torch.int32)) > 0        # the other masks of the call
            at_video = torch.where(given[part] & ~others, -NO_OBJECT_LOGIT, NO_OBJECT_LOGIT)
            self.stored_masks[bucket[part], slot[part]] = F.interpolate(
                at_video, size=(size, size), mode="bilinear", align_corners=False, antialias=True)[:, 0]
        for (b, slots, _), made in zip(calls, made_all):     # the bucket's own start frame, visited a second time
            if T.conditioning_frame[b] == f and not self._bucket_began_now:
                self.stored_masks[b, torch.as_tensor(slots, device=dev)] = made["mask_logits"]

    def _reconditioning_calls(self, plan, reconditioned, batched):
        """the reconditioning calls of a frame: list of (bucket, slots, detection masks (n, 1152, 1152) bool);
        batched = the masks of all calls are resized together (the same values)"""
        groups = []
        for (g, bucket), items in reconditioned.items():
            items.sort()
            groups.append((int(g), int(bucket), [int(k) for k, _, _ in items], [int(slot) for _, slot, _ in items]))
        if not batched:
            return [(bucket, slots, self._masks_for_tracker(plan["masks"][g, detections]))
                    for g, bucket, detections, slots in groups]
        pair = torch.as_tensor([g for g, _, detections, _ in groups for _ in detections], device=self.device)
        detection = torch.as_tensor([k for _, _, detections, _ in groups for k in detections], device=self.device)
        logits = plan["masks"][pair, detection]                                              # (R, 288, 288)
        given = torch.cat([self._masks_for_tracker(logits[start:start + 64]) for start in range(0, len(logits), 64)])
        calls, start = [], 0
        for g, bucket, detections, slots in groups:
            calls.append((bucket, slots, given[start:start + len(slots)]))
            start += len(slots)
        return calls

    def _masks_for_tracker(self, logits):
        """detection masks (n, 288, 288) -> (n, 1152, 1152) bool, as SAM 3.1 gives them to its tracker"""
        size = self.tracker.memory_mask_size
        return F.interpolate(logits[:, None], size=(size, size), mode="bilinear", align_corners=False)[:, 0] > 0

    def _detection_region(self, scores, masks):
        """Per bucket the 72 x 72 tokens under the current detections of the bucket's
        prompt with score >= SAM 3.1's new-detection threshold (new_det_thresh, read from the model). Written to
        BatchedTracker.detection_region, which the plan of the step adds to the query region. No host read."""
        T, G, K = self.tracker, self.pairs, min(self.candidates, scores.shape[1])
        top, index = scores.topk(K, dim=1)
        rows = torch.arange(G, device=self.device)[:, None]
        seen = ((masks[rows, index] > 0) & (top >= self.new_score)[..., None, None]).any(1)        # (G, 288, 288)
        tokens = F.max_pool2d(seen[:, None].float(), T.mask_size // T.grid).flatten(1) > 0          # (G, 5184)
        T.detection_region.copy_(tokens[self.group.clamp(max=G - 1)])     # bucket -> its pair (free buckets: not read)

    def _memory_on_tiles(self, f, final):
        """the memory of the frame with the mask work on tiles (BatchedTracker.encode_memory_on_tiles)"""
        T = self.tracker
        object_of_slot = torch.full((self.scratch + 1, SLOTS), -1, dtype=torch.int64, device=self.device)
        object_of_slot[self.bucket, self.slot] = torch.where(self.alive, self.place[None], -1)
        object_of_slot[self.scratch] = -1
        shared_pairs = any(len(buckets) > 1 for buckets in self.pair_buckets)
        T.encode_memory_on_tiles(f, final, self.group, object_of_slot, shared_pairs=shared_pairs)
        self.tiles_computed += T.tile_counts[0]
        self.tiles_in_all += T.tile_counts[1]

    # ------------------------------------------------------------------ one frame
    @torch.inference_mode()
    def step(self, f, scores, boxes, masks, propagation_maps, propagation_position, interactive_maps):
        """One frame for all pairs.
        scores (G, D): detection scores after SAM 3.1's NMS (suppressed ones near 0); boxes (G, D, 4) xyxy in 0..1;
        masks (G, D, 288, 288) mask logits; rows g = stream * prompts + prompt.
        propagation_maps / propagation_position / interactive_maps: as BatchedTracker.begin_frame.
        SAM 3.1 visits its first frame twice (add_prompt, then propagation): call step(0, ...) twice."""
        T, G, N, dev = self.tracker, self.pairs, OBJECTS, self.device
        self._stage(None)
        T.begin_frame(f, propagation_maps, propagation_position, interactive_maps)
        if T.region_attention and T.detections_in_region:
            self._detection_region(scores, masks)
        T.propagate(f)
        self._stage("propagate")
        with torch.autocast("cuda", enabled=False):
            moved, fixes = T.propagated, T.exact_fixes
            if "no_fill_of_all_masks" in fixes:           # only the rows of the propagated buckets (known on the host)
                rows = _to_gpu(np.nonzero(T.step_plan["active"])[0], dev)
                self.stored_masks[rows] = T.mask_logits[rows]
                self.stored_scores[rows] = T.object_score_logits[rows]
            else:
                self.stored_masks = torch.where(moved[:, None, None, None], T.mask_logits, self.stored_masks)
                self.stored_scores = torch.where(moved[:, None], T.object_score_logits, self.stored_scores)
            plan = self._decide(f, scores, boxes, masks, narrow="objects_that_exist" in fixes)
            self._stage("rules on the GPU")
            # ---------------- the one host read of the frame
            detection_of_object = None
            if "one_decision_read" in fixes:              # all decision tensors in one packed float32 tensor (exact:
                parts = [plan["is_new"], plan["score"], plan["remove"], plan["candidates"]]   # small integers, float32 scores)
                if plan["detection_of_object"] is not None:
                    parts.append(plan["detection_of_object"])
                packed = torch.cat([part.reshape(-1).float() for part in parts]).cpu().numpy()  # guard-ok: the one host read of a frame
                ends = np.cumsum([part.numel() for part in parts])
                host = [packed[end - part.numel():end].reshape(tuple(part.shape)) for part, end in zip(parts, ends)]
                is_new, score, remove, candidates = host[0] > 0.5, host[1], host[2] > 0.5, int(host[3])
                if plan["detection_of_object"] is not None:
                    detection_of_object = np.rint(host[4]).astype(np.int64)
            else:
                is_new = plan["is_new"].cpu().numpy()  # guard-ok: the one host read of a frame (small decision tensors)
                score = plan["score"].cpu().numpy()  # guard-ok: same read
                remove = plan["remove"].cpu().numpy()  # guard-ok: same read
                candidates = int(plan["candidates"])
                if plan["detection_of_object"] is not None:
                    detection_of_object = plan["detection_of_object"].cpu().numpy()  # guard-ok: same read
            self.stats["most_candidates"] = max(self.stats["most_candidates"], candidates)
            assert self.stats["most_candidates"] <= self.candidates, "raise candidates"
            reconditioned = {}
            # ---------------- reconditioned objects
            if detection_of_object is not None:
                for g, n in zip(*np.nonzero(detection_of_object >= 0)):
                    reconditioned.setdefault((g, self.object_bucket[g, n]), []).append(
                        (detection_of_object[g, n], self.object_slot[g, n], self.object_id[g, n]))
                batched = "batched_stored_masks" in fixes and len(reconditioned) > 0
                calls = self._reconditioning_calls(plan, reconditioned, batched)
                self.stats["reconditioned"] += sum(len(slots) for _, slots, _ in calls)
                self._bucket_began_now = False
                if self.batched_reconditioning:           # the interactive mask head one time per stream
                    made_all = T.recondition_objects(f, calls)
                else:
                    made_all = [T.add_objects(f, bucket, given, slots=slots) for bucket, slots, given in calls]
                if batched:
                    self._store_after_masks_of_all(f, calls, made_all)
                else:
                    for (bucket, slots, given), made in zip(calls, made_all):
                        self._store_after_masks(f, bucket, slots, given, made)
            # ---------------- memory of the frame from the final masks (all buckets in use)
            self._stage("host read and reconditioning")
            if self.memory_on_tiles:
                self._memory_on_tiles(f, plan["final"])
            else:
                T.encode_memory(f, suppression_group=self.group)
            self._stage("memory encoding")
            # ---------------- the output record of the frame (before the tables change)
            record = dict(ids=self.object_id.copy(), count=self.count.copy(), masks=plan["final"],
                          scores=plan["object_scores"].sigmoid(), first_score=self.first_score.copy(), new={})
            # ---------------- new objects
            before, appended = self.count.copy(), {}
            for g in np.nonzero(is_new.any(1))[0]:
                chosen = np.nonzero(is_new[g])[0]
                room = OBJECTS - before[g]
                if len(chosen) > room:                           # SAM 3.1 keeps the best-scored ones
                    self.stats["dropped_for_limit"] += len(chosen) - room
                    chosen = chosen[np.argsort(score[g, chosen])[::-1][:room]] if room > 0 else chosen[:0]
                if not len(chosen):
                    continue
                logits = plan["masks"][g, chosen.tolist()]  # guard-ok: chosen is a numpy array, no GPU read
                given = self._masks_for_tracker(logits)
                bucket, room = None, SLOTS + 1
                for candidate in self.pair_buckets[g]:           # the state with the least room that still fits
                    free = int((T.slot_state[candidate] == EMPTY).sum())
                    if len(chosen) <= free < room:
                        bucket, room = candidate, free
                self._bucket_began_now = bucket is None
                if bucket is None:
                    bucket = T.free_bucket()
                    self.pair_buckets[g].append(bucket)
                    self.pair_of_bucket[bucket] = g
                    self.stored_masks[bucket] = NO_OBJECT_LOGIT
                    self.stored_scores[bucket] = NO_OBJECT_LOGIT
                    self.stats["new_buckets"] += 1
                    made = T.add_objects(f, bucket, given, stream=g // self.prompts)
                else:
                    self.stats["added_on_start_frame_of_old_bucket"] += int(T.conditioning_frame[bucket] == f)
                    made = T.add_objects(f, bucket, given)
                self._store_after_masks(f, bucket, made["slots"], given, made)
                T.encode_memory_after_add(f, bucket, self.stored_masks[bucket], self.stored_scores[bucket])
                ids = self.next_id[g] + np.arange(len(chosen))
                self.next_id[g] += len(chosen)
                appended[g] = (ids, bucket, made["slots"], score[g, chosen])
                V = self.video_size
                shown = F.interpolate(logits[:, None], size=(V, V), mode="bilinear", align_corners=False)[:, 0] > 0
                for i in range(len(chosen)):                     # SAM 3.1 shows the detection mask on this frame
                    place = before[g] + i
                    record["ids"][g, place] = ids[i]
                    record["first_score"][g, place] = score[g, chosen[i]]
                    record["new"][(int(g), int(place))] = shown[i]
                record["count"][g] += len(chosen)
                self.stats["new_objects"] += len(chosen)
            # ---------------- removals (after the new objects, as SAM 3.1)
            for g in np.nonzero(remove.any(1))[0]:
                gone = np.nonzero(remove[g])[0]
                by_bucket = {}
                for n in gone:
                    by_bucket.setdefault(int(self.object_bucket[g, n]), []).append(int(self.object_slot[g, n]))
                for bucket, slots in by_bucket.items():
                    T.remove_objects(bucket, slots)
                    if T.stream_of_bucket[bucket] < 0:
                        self.pair_buckets[g].remove(bucket)
                        self.pair_of_bucket[bucket] = bucket
                stay = np.nonzero(~remove[g, :before[g]])[0]
                for table, empty in ((self.object_id, -1), (self.object_bucket, self.scratch), (self.first_score, 0)):
                    row = table[g, stay].copy()
                    table[g] = empty
                    table[g, :len(stay)] = row
                row = self.object_slot[g, stay].copy()
                self.object_slot[g] = np.arange(N)
                self.object_slot[g, :len(stay)] = row
                self.count[g] = len(stay)
                self.stats["removed"] += len(gone)
            new_place = np.zeros((G, N), bool)
            for g, (ids, bucket, slots, first) in appended.items():
                places = self.count[g] + np.arange(len(ids))
                self.object_id[g, places], self.object_bucket[g, places] = ids, bucket
                self.object_slot[g, places], self.first_score[g, places] = slots, first
                new_place[g, places] = True
                self.count[g] += len(ids)
            self.stats["most_buckets"] = max(self.stats["most_buckets"], len(T.live_buckets()))
            # ---------------- tables on the GPU: removed objects leave, the others move up, new ones at the end
            stays = self.alive & ~plan["remove"]
            order = torch.argsort((~stays).to(torch.uint8), dim=1, stable=True)
            stays = stays.gather(1, order)
            new_place = _to_gpu(new_place, dev)
            fresh = ~stays | new_place

            def moved_up(values, start):
                return torch.where(fresh, start, values.gather(1, order))

            self.first_frame = moved_up(self.first_frame, f)
            self.unmatched_frames = moved_up(self.unmatched_frames, 0)
            self.keep_alive = moved_up(self.keep_alive, self.keep_alive_start)
            self.last_occluded = moved_up(self.last_occluded, NEVER_OCCLUDED)
            both = stays[:, :, None] & stays[:, None, :]
            self.shared_detection_frames = torch.where(both, self.shared_detection_frames.gather(
                1, order[:, :, None].expand(G, N, N)).gather(2, order[:, None, :].expand(G, N, N)), 0)
            # SAM 3.1's update_masklet_confirmation_status
            matched = plan["matched"].gather(1, order)
            in_a_row = torch.where(matched, self.matched_in_a_row.gather(1, order) + 1, 0)
            self.matched_in_a_row = torch.where(new_place, 1, torch.where(stays, in_a_row, 0))
            self.alive = stays | new_place
            self.confirmed = (self.confirmed.gather(1, order) & stays & ~new_place) | (
                self.alive & (self.matched_in_a_row >= self.confirm_after))
            self.ids.copy_(_to_gpu(self.object_id, dev))
            self.bucket.copy_(_to_gpu(self.object_bucket, dev))
            self.slot.copy_(_to_gpu(self.object_slot, dev))
            self.group.copy_(_to_gpu(self.pair_of_bucket, dev))
            self.records[f] = record
            self._stage("new and removed objects, tables")
            while self.emitted + 1 <= f - self.output_delay:
                self._emit(self.emitted + 1)
            self._stage("output masks")

    # ------------------------------------------------------------------ output
    def _emit(self, frame):
        """The output of one earlier frame, as SAM 3.1's _postprocess_output_batched gives it: objects that are
        not confirmed now are hidden; masks at video size; where shown masks overlap, the pixel goes to the object
        with the highest score; then 288 x 288 by area (as the baseline stores them)."""
        G, V, dev = self.pairs, self.video_size, self.device
        assert self.output_size is None or self.output_objects_that_exist
        record = self.records.pop(frame)
        self.emitted = frame
        most = int(record["count"].max())
        empty = self._empty_result()
        if most == 0:
            for g in range(G):
                self.results[divmod(g, self.prompts)][frame] = empty
            return
        ids = _to_gpu(record["ids"][:, :most], dev)
        present = torch.arange(most, device=dev)[None] < _to_gpu(record["count"], dev)[:, None]
        hidden = ((ids[:, :, None] == self.ids[:, None, :]) & (self.alive & ~self.confirmed)[:, None, :]).any(2)
        scores = record["scores"][:, :most].clone()
        for (g, place) in record["new"]:
            scores[g, place] = float(record["first_score"][g, place])
        if self.output_objects_that_exist:
            self._emit_objects_that_exist(frame, record, present & ~hidden, scores, most)
            return
        shown_all, small_all = [], []
        chunk = max(1, 128 // most)
        for start in range(0, G, chunk):
            part = slice(start, min(start + chunk, G))
            logits = record["masks"][part, :most]
            n = logits.shape[0]
            if logits.shape[1] < most:                    # "objects_that_exist": places of objects that began on this frame
                logits = torch.cat([logits, logits.new_full((n, most - logits.shape[1], *logits.shape[-2:]),
                                                            NO_OBJECT_LOGIT)], 1)
            big = F.interpolate(logits.reshape(n * most, 1, *logits.shape[-2:]), size=(V, V), mode="bilinear",
                                align_corners=False).reshape(n, most, V, V) > 0
            for (g, place), mask in record["new"].items():
                if part.start <= g < part.stop:
                    big[g - part.start, place] = mask
            shown = present[part] & ~hidden[part] & big.flatten(2).any(2)
            big &= shown[..., None, None]
            winner = torch.where(big, scores[part][..., None, None], 0.0).argmax(1)
            big &= winner[:, None] == torch.arange(most, device=dev)[None, :, None, None]
            small = F.interpolate(big.reshape(n * most, 1, V, V).float(), size=(288, 288), mode="area") > 0.5
            shown_all.append(shown)
            small_all.append(small.reshape(n, most, 288, 288))
        shown = torch.cat(shown_all).cpu().numpy()  # guard-ok: results go to the host
        small = torch.cat(small_all).cpu().numpy()  # guard-ok: results go to the host
        for g in range(G):
            keep = np.nonzero(shown[g])[0]
            if not len(keep):
                self.results[divmod(g, self.prompts)][frame] = empty
                continue
            m = small[g, keep]
            self.results[divmod(g, self.prompts)][frame] = (
                torch.from_numpy(record["ids"][g, keep]), torch.from_numpy(record["first_score"][g, keep]),
                np.packbits(m, axis=-1), m.shape)

    def _emit_objects_that_exist(self, frame, record, listed, scores, most, objects_per_call=96):
        """The same output as _emit (the same arithmetic per object: 288 -> video size bilinear, overlap rule at
        video size, 288 by area), but only for the objects that exist and are not hidden (one row per object,
        not pairs x places), and with the bits packed on the GPU. The objects are done in groups of whole pairs.
        listed (G, most) bool: present and not hidden; scores (G, most)."""
        V, dev = self.video_size, self.device
        pair, place = np.nonzero(listed.cpu().numpy())  # guard-ok: results go to the host; sorted by pair, then place
        row_of = {key: row for row, key in enumerate(zip(pair.tolist(), place.tolist()))}
        if getattr(self, "bit_values", None) is None:     # made once (a tensor from a list waits for the GPU)
            self.bit_values = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=dev)
        bit_values = self.bit_values
        pixels = V * V
        shown_all, packed_all = [], []
        start = 0
        while start < len(pair):
            end = min(start + objects_per_call, len(pair))
            while end < len(pair) and pair[end] == pair[end - 1]:      # never cut a pair
                end += 1
            g_index = _to_gpu(pair[start:end], dev)
            place_index = _to_gpu(place[start:end], dev)
            # with the exact fix "objects_that_exist" the record has no mask place for an object that began on
            # this frame; its mask comes from record["new"] below, so any place can be read for it
            stored_place = place_index.clamp(max=record["masks"].shape[1] - 1)
            big = F.interpolate(record["masks"][g_index, stored_place][:, None], size=(V, V), mode="bilinear",
                                align_corners=False)[:, 0] > 0                             # (k, V, V)
            for key, mask in record["new"].items():
                if start <= row_of.get(key, -1) < end:
                    big[row_of[key] - start] = mask
            big = big.flatten(1)
            shown_all.append(big.any(1))
            score = scores[g_index, place_index].float()
            weighted = torch.where(big, score[:, None], 0.0)
            local = g_index - g_index[0]
            groups = int(pair[end - 1] - pair[start]) + 1
            best = torch.zeros(groups, pixels, device=dev).index_reduce_(0, local, weighted, "amax")
            big &= weighted == best[local]
            place_number = place_index.float()[:, None]
            first = torch.full((groups, pixels), float(most), device=dev).index_reduce_(
                0, local, torch.where(big, place_number, float(most)), "amin")
            big &= place_number == first[local]
            if self.output_size is None:                  # 288 x 288 by area (SAM 3's own mask size)
                small = F.interpolate(big.view(-1, 1, V, V).float(), size=(288, 288), mode="area")[:, 0] > 0.5
            else:                                         # the masks at the output size, rows padded to whole bytes
                small = big.view(-1, V, V)
                if tuple(self.output_size) != (V, V):
                    small = F.interpolate(small[:, None].float(), size=tuple(self.output_size), mode="bilinear",
                                          align_corners=False)[:, 0] > 0.5
                small = F.pad(small, (0, -small.shape[-1] % 8))
            packed_all.append((small.view(len(small), small.shape[1], -1, 8) * bit_values).sum(-1, dtype=torch.uint8))
            start = end
        if self.frame_sink is not None:                   # the sink copies and traces without a wait here
            if len(pair):
                self.frame_sink.add_gpu(frame, pair, record["ids"][pair, place], record["first_score"][pair, place],
                                        torch.cat(shown_all), torch.cat(packed_all))
            return
        if not len(pair):
            self._store_packed(frame, record, pair, place, self._empty_result()[2])
            return
        keep = torch.cat(shown_all).cpu().numpy()  # guard-ok: results go to the host
        self._store_packed(frame, record, pair[keep], place[keep],
                           torch.cat(packed_all).cpu().numpy()[keep])  # guard-ok: results go to the host

    def _empty_result(self):
        """the result of a (pair, frame) without objects: ids, scores, packed masks (0, height, bytes), shape"""
        height, width = self.output_size or (288, 288)
        return (torch.zeros(0, dtype=torch.int64), torch.zeros(0), np.zeros((0, height, -(-width // 8)), np.uint8),
                (0, height, width))

    def _store_packed(self, frame, record, pair, place, packed):
        """the result rows of one frame from the shown objects: pair (K) sorted, place (K), packed (K, 288, 36)"""
        G = self.pairs
        empty = self._empty_result()
        for g in range(G):
            self.results[divmod(g, self.prompts)][frame] = empty
        starts = np.searchsorted(pair, np.arange(G + 1))
        for g in np.unique(pair):
            part = slice(starts[g], starts[g + 1])
            self.results[divmod(int(g), self.prompts)][frame] = (
                torch.from_numpy(record["ids"][g, place[part]]), torch.from_numpy(record["first_score"][g, place[part]]),
                packed[part], (int(part.stop - part.start), *empty[3][1:]))
        if self.frame_sink is not None:                   # hand the frame over, keep no masks
            rows = {int(g): self.results[divmod(int(g), self.prompts)][frame] for g in np.unique(pair)}
            self.frame_sink(frame, rows)
            for g, (ids, scores, _, shape) in rows.items():
                self.results[divmod(g, self.prompts)][frame] = (ids, scores, None, shape)

    @torch.inference_mode()
    def finish(self):
        """the output of the last frames (SAM 3.1 uses the confirmation state of the last frame for them)"""
        for frame in sorted(self.records):
            self._emit(frame)
        return self.results
