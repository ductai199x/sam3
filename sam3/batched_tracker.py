"""The network part of SAM 3.1's video tracker for many buckets in one batched step.

SAM 3.1 keeps one tracking state per text prompt and per video, and runs its tracker network once per state and
frame, with much Python work around each call. This class holds the memory of all states in fixed-size buffers and
runs SAM 3.1's own weights (memory attention, mask decoder, memory encoder, interactive mask head) once for all of
them. The arithmetic is the same as in SAM 3.1 (video_tracking_multiplex.py: _track_step_aux in "propagation_only"
mode, _encode_new_memory, _use_mask_as_output; sam3_multiplex_base.py: _tracker_update_memories), so results are
equal up to rounding. The rules (matching detections, hotstart, suppression, reconditioning decisions) are NOT
here: sam3/batched_tracking_rules.py decides them and gives the final masks.

Words:
  bucket   one SAM 3.1 multiplex state: up to 16 object slots that share one memory map per frame.
  slot     one object place in a bucket: empty, in use, or removed (SAM 3.1 never uses a removed slot again).
  stream   one video (or one segment of a video); each bucket belongs to one stream and reads that stream's
           image features.

Memory of a bucket = conditioning frame + 6 ring frames (7 x 5,184 map tokens) + 16 pointer frames x 16 slots.
A stored frame that does not exist yet (first frames of a bucket) gets no attention: the used-length attention
puts the keys that exist first and stops after them; the padded attention gives a missing key the weight 0.

Region memory attention (region_attention=True): per bucket only the tokens in the region of its objects (last
stored masks on the 72 x 72 grid, plus the current detections, plus a margin) are queries; self-attention reads
the cached keys / values of the last full pass outside the region; cross-attention reads the same region of every
memory frame and all pointers. A full pass comes every `full_pass_every` frames, right after the bucket start,
or with an empty region. Buckets are grouped by region size (region_tiers) into network calls.

One frame, in this order:
  begin_frame(frame, neck maps)        the image features of all streams
  propagate(frame)                     masks, object scores and pointers of all buckets that have memory
  add_objects / remove_objects         new buckets, new objects, reconditioned objects, removed objects (rare)
  encode_memory(frame, final masks)    the new memory map of all buckets (or encode_memory_on_tiles)
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from sam3.model.sam3_tracker_utils import get_1d_sine_pe
from torch.nn.attention import SDPBackend, sdpa_kernel

SLOTS = 16                       # object slots per bucket (SAM 3.1 multiplex_count)
EMPTY, IN_USE, REMOVED = 0, 1, 2
NO_OBJECT_LOGIT = -1024.0        # SAM 3.1's NO_OBJ_SCORE
MAP_RING = 7                     # ring places for memory maps and image features (6 are read, 1 is being written)
POINTER_RING = 16                # ring places for object pointers (15 are read)
MISSING_KEY = -30000.0           # value of the "frame missing" channel of a key (attention weight becomes 0)
NO_FRAME = -1000000              # "this ring place holds no frame" (never equal to a frame index, also below 0)
PAD = 8                          # channels added per head for that (the flash kernel wants a multiple of 8)

def _to_gpu(array, device):
    """host array -> GPU without a CPU wait: copied into pinned memory, then sent with non_blocking (a copy from
    ordinary NumPy memory makes the CPU wait for the GPU)"""
    return torch.from_numpy(np.ascontiguousarray(array)).pin_memory().to(device, non_blocking=True)

FLASH_ATTENTION_3 = None         # the FlashAttention 3 module (Hopper kernels), loaded on first use
# Exact speed fixes (same arithmetic, less work). BatchedTracker(exact_fixes=...)
EXACT_FIXES = (
    "cut_query_rows",            # a region call has only as many query rows as its largest region
    "cut_key_rows",              # a region call has only as many memory key rows as its largest bucket can have
    "no_unused_final_masks",     # BatchedRules does not fill final_masks when the tile encoder does not read it
    "no_fill_of_all_masks",      # mask_logits is not filled each step; BatchedRules copies only propagated buckets
    "objects_that_exist",        # BatchedRules._decide works on the object places in use, not on all 16
    "pick_mask_before_cast",     # the best of the 3 masks is picked before the cast to float32
    "cache_tokens_first",        # self-attention cache in the kernel's layout (bucket, layer, token, head, d)
    "no_neck_copy",              # the neck maps are read where they are (no copy into buffers)
    "tile_input_channels",       # the tile encoder's first convolution reads only the channels of its slot class
    "batched_stored_masks",      # reconditioning: mask resizes of all buckets in one call
    "one_decision_read",         # the decision tensors go to the host in one packed read
)

def flash_attention_3():
    """the FlashAttention 3 hub kernel (kernels-community/flash-attn3, from the local cache)"""
    global FLASH_ATTENTION_3
    if FLASH_ATTENTION_3 is None:
        from kernels import get_kernel
        FLASH_ATTENTION_3 = get_kernel("kernels-community/flash-attn3", version=1)
    return FLASH_ATTENTION_3


def attention_used_lengths(q, k, v, queries_used, keys_used=None):
    """Exact attention where row i reads only its first queries_used[i] queries and its first keys_used[i] keys
    (FlashAttention 3, "seqused"): no work for padded queries and keys, no extra channels, no mask.
    q (n, Q, H, d), k and v (n, M, H, d) (tokens first, the kernel's own layout), bf16; queries_used / keys_used
    (n) int32 on the GPU (no host read). Returns (n, Q, H * d); rows after queries_used[i] hold no result."""
    n, Q, H, d = q.shape
    M = k.shape[1]
    starts_q = torch.arange(0, n * Q + 1, Q, device=q.device, dtype=torch.int32)
    starts_k = torch.arange(0, n * M + 1, M, device=q.device, dtype=torch.int32)
    out = flash_attention_3().flash_attn_varlen_func(
        q.reshape(n * Q, H, d), k.reshape(n * M, H, d), v.reshape(n * M, H, d), starts_q, starts_k, Q, M,
        seqused_q=queries_used, seqused_k=keys_used)
    out = out[0] if isinstance(out, tuple) else out
    return out.reshape(n, Q, H * d)


@torch.compile(dynamic=True, options={"emulate_precision_casts": True})
def channel_norm(x, weight, bias, eps: float):
    """SAM 3.1's LayerNorm2d.forward, the same operations in one compiled function (intermediate values rounded
    as in the eager code)"""
    u = x.mean(1, keepdim=True)
    s = (x - u).pow(2).mean(1, keepdim=True)
    x = (x - u) / torch.sqrt(s + eps)
    return weight[:, None, None] * x + bias[:, None, None]


def fuse_channel_norms(module):
    """every LayerNorm2d below `module` runs through channel_norm (about 8 GPU operations -> one kernel)"""
    from sam3.model.model_misc import LayerNorm2d

    def forward(norm):
        return lambda x: channel_norm(x, norm.weight, norm.bias, norm.eps)
    for norm in module.modules():
        if isinstance(norm, LayerNorm2d):
            norm.forward = forward(norm)


def set_convolution_layout(tracker, channels_last=True):
    """Put the convolution modules of the memory encoder and of the mask decoder in the channels-last layout
    (cuDNN's fast layout for bf16 convolutions; the same arithmetic) or back in the default layout. The inputs
    need no change: a convolution with channels-last weights converts its input."""
    model = getattr(tracker, "model", tracker)
    layout = torch.channels_last if channels_last else torch.contiguous_format
    for module in (model.maskmem_backbone, model.sam_mask_decoder):
        module.to(memory_format=layout)


def write_region_rows(cache, rows, layer_number, idx, inside, new):
    """Write the new self-attention keys (or values) of the region tokens into the cache and give the cache rows
    of these buckets in the attention kernel's layout. Only the Q region rows are read and written (the base
    code copied all 5,184 rows three times: gather, scatter, write back).
    cache (B, layers, H, L, d); rows (n, 1) bucket indices; idx (n, Q) token indices (no index twice in a row);
    inside (n, Q) bool, False = padding, the cache keeps its value; new (n, Q, H, d).
    Returns (n, L, H, d)."""
    old = cache[rows, layer_number, :, idx]                                           # (n, Q, H, d)
    cache[rows, layer_number, :, idx] = torch.where(inside[..., None, None], new.to(cache.dtype), old)
    return cache[rows[:, 0], layer_number].transpose(1, 2)


def write_region_rows_tokens_first(cache, rows, layer_number, idx, inside, new):
    """write_region_rows for a cache in the kernel's layout (B, layers, L, H, d): the returned rows (n, L, H, d)
    are one indexed copy, with no second copy in the attention call."""
    old = cache[rows, layer_number, idx]                                              # (n, Q, H, d)
    cache[rows, layer_number, idx] = torch.where(inside[..., None, None], new.to(cache.dtype), old)
    return cache[rows[:, 0], layer_number]


def valid_keys_first(key_there, tensors, key_freqs, keys_most=None):
    """Put the keys that exist at the front of each row (stable order), so the attention kernel can stop after them.
    key_there (n, M) bool; tensors: list of (n, M, C); key_freqs (n, 1, R, d / 2) complex rotary table of the first
    R keys (the other keys get 1 + 0j = no rotation, exact). Returns the tensors in the new order, the rotary
    table of all M keys, tokens first (n, M, 1, d / 2), and keys_used (n) int32.
    keys_most: no row has more keys that exist than this; only that many key rows are kept (the kernel never
    reads the others)."""
    n, M = key_there.shape
    order = torch.argsort(key_there.to(torch.uint8), dim=1, descending=True, stable=True)
    if keys_most is not None:
        order = order[:, :min(M, keys_most)]
    freqs = key_freqs[:, 0]
    freqs = torch.cat([freqs, freqs.new_ones(n, M - freqs.shape[1], freqs.shape[2])], 1)
    freqs = freqs.gather(1, order[..., None].expand(-1, -1, freqs.shape[2]))[:, :, None]
    moved = [t.gather(1, order[..., None].expand(-1, -1, t.shape[2])) for t in tensors]
    return moved, freqs, key_there.sum(1, dtype=torch.int32)


class BatchedTracker:
    """SAM 3.1's tracker network for `bucket_capacity` buckets on `stream_count` streams.

    tracker: SAM 3.1's tracker model (predictor.model.tracker or its .model).
    frames_in_video: SAM 3.1 uses min(frames_in_video, 16) to scale the time code of object pointers.
    buckets_per_memory_call: buckets per memory-encoder call inside a step (limits GPU memory only).
    region_attention: True = region memory attention (queries only in the region of the bucket's objects; a full
        pass every `full_pass_every` frames); False = SAM 3.1's full memory attention on every frame.
    region_margin: tokens added around the objects' last masks (72 x 72 grid) to make the query region.
    region_tiers: ((query tokens, buckets per call), ...), small to large, the last one with 5,184 tokens.
    full_on_object_count_change: True = a full pass when the number of objects of a bucket changes. False = the
        new object's mask is in the query region of the next frame (no extra full pass).
    detections_in_region: True = the current detections of the bucket's prompt are added to the query region.
    used_length_attention: True = FlashAttention 3 with used lengths (no padded rows); False = torch attention
        with padding.
    exact_fixes: names from EXACT_FIXES (same arithmetic, less work).
    shared_suppression: True = buckets with the same suppression group compete in the area-shrinkage step of
        encode_memory (needed when one SAM 3.1 session has more than one bucket). False saves one mask pass.
    """

    def __init__(self, tracker, bucket_capacity, stream_count, frames_in_video, buckets_per_memory_call=14,
                 shared_suppression=True, region_attention=True, region_margin=4, full_pass_every=16,
                 region_tiers=None, full_on_object_count_change=False, detections_in_region=True,
                 used_length_attention=True, exact_fixes=(), second_conditioning_frame=False):
        model = getattr(tracker, "model", tracker)
        assert set(exact_fixes) <= set(EXACT_FIXES), set(exact_fixes) - set(EXACT_FIXES)
        self.exact_fixes = frozenset(exact_fixes)
        assert used_length_attention or not self.exact_fixes & {"cut_query_rows", "cut_key_rows", "cache_tokens_first"}
        # True = FlashAttention 3 with used lengths (attention_used_lengths); False = torch SDPA with padding
        self.used_length_attention = used_length_attention
        # False = no full pass when the number of objects of a bucket changes (the
        # new object's mask is in slot_region, so it is in the query region of the next frame)
        self.full_on_object_count_change = full_on_object_count_change
        # True = the caller writes the current detections of the bucket's prompt into detection_region
        # before propagate; they are added to the query region before the dilation
        self.detections_in_region = detections_in_region
        self.model = model
        bucket_capacity += 1                                      # one scratch row at the end, never a real bucket
        self.capacity, self.stream_count = bucket_capacity, stream_count
        self.buckets_per_memory_call = buckets_per_memory_call
        self.region_attention, self.region_margin, self.full_pass_every = (region_attention, region_margin,
                                                                           full_pass_every)
        self.shared_suppression = shared_suppression
        self.device = dev = model.maskmem_tpos_enc.device
        encoder, layer = model.transformer.encoder, model.transformer.encoder.layers[0]
        # the settings this code was written for (read from the built model 2026-12-11); other settings need other code
        assert model.multiplex_count == SLOTS and model.num_maskmem == MAP_RING
        assert model.max_obj_ptrs_in_encoder == POINTER_RING and model.memory_temporal_stride_for_eval == 1
        assert model.use_maskmem_tpos_v2 and model.save_image_features and not model.use_memory_selection
        assert model.add_tpos_enc_to_obj_ptrs and model.proj_tpos_enc_in_obj_ptrs and model.sincos_tpos_enc
        assert not model.use_signed_tpos_enc_to_obj_ptrs and not model.only_obj_ptrs_in_the_past_for_eval
        assert model.multimask_output_in_sam and model.multimask_output_for_tracking
        assert model.multimask_min_pt_num == 0 and not model.decode_mask_with_shared_tokens
        assert not model.stability_score_attentuation and model.pred_obj_scores
        assert model.use_no_obj_ptr and model.use_linear_no_obj_ptr and model.add_output_suppression_embeddings
        assert model.apply_sigmoid_to_mask_logits_for_mem_enc and not model.binarize_mask_from_pts_for_mem_enc
        assert not model.non_overlap_masks_for_mem_enc and model.condition_as_mask_input
        assert not model.add_object_conditional_embeddings and model.no_obj_embed_spatial is not None
        assert model.use_mask_input_as_output_without_sam and model.directly_add_no_mem_embed
        assert not model.add_all_frames_to_correct_as_cond and not model.share_necks
        assert encoder.pos_enc_at_input and encoder.batch_first and not encoder.use_image_in_output
        assert layer.pre_norm and not layer.cross_attention_first and not layer.pos_enc_at_attn
        assert layer.pos_enc_at_cross_attn_keys and not layer.pos_enc_at_cross_attn_queries
        # use_rope_real (SAM 3.1's default build) is the same rotation written with real numbers; this class
        # always rotates with the complex table freqs_cis, which exists in both builds
        assert layer.cross_attention_rope.rope_k_repeat and torch.is_complex(layer.cross_attention_rope.freqs_cis)
        self.heads = layer.num_heads
        self.score_threshold = model.object_score_logit_threshold
        self.grid = model.image_size // model.backbone_stride                      # 72
        self.tokens = self.grid * self.grid                                        # 5,184
        self.mask_size = model.low_res_mask_size                                   # 288
        self.memory_mask_size = model.input_mask_size                              # 1,152
        C, B, S, L = model.hidden_dim, bucket_capacity, stream_count, self.tokens
        self.channels = C
        half, long = torch.bfloat16, torch.int64
        with torch.inference_mode(), torch.autocast("cuda", dtype=half):
            self.decoder_position = model.get_propagation_dense_pe().clone()       # constant, (1, C, 72, 72)
            self.map_time_code = model.maskmem_tpos_enc.reshape(MAP_RING, C).clone()   # per frame age, float32
            pointer_limit = min(frames_in_video, POINTER_RING)
            ages = torch.arange(max(frames_in_video, POINTER_RING) + 1, device=dev, dtype=long)
            # as _get_tpos_enc: age / (limit - 1) -> sine code -> obj_ptr_tpos_proj; one row per age
            self.pointer_time_code = model.obj_ptr_tpos_proj(get_1d_sine_pe(ages / (pointer_limit - 1), dim=C)).clone()
        self.map_ages = torch.arange(MAP_RING - 1, 0, -1, device=dev)              # 6 ... 1 frames back (old to new)
        self.pointer_ages = torch.arange(1, POINTER_RING, device=dev)              # 1 ... 15 frames back
        # bookkeeping that only changes in add_objects / remove_objects: numpy is the truth, the GPU has a copy
        self.slot_state = np.zeros((B, SLOTS), np.int8)
        self.stream_of_bucket = np.full(B, -1, np.int64)
        self.conditioning_frame = np.full(B, -1, np.int64)        # the frame where the bucket started
        self.conditioning_slots_frame = np.full(B, -1, np.int64)  # frame of the flags in conditioning_slots
        self.conditioning_slots = np.zeros((B, SLOTS), bool)      # objects set from a mask on that frame
        self.slot_valid = torch.zeros(B, SLOTS, dtype=torch.bool, device=dev)
        self.bucket_stream = torch.zeros(B, dtype=long, device=dev)
        self.bucket_start = torch.full((B,), -1, dtype=long, device=dev)
        # memory (changed inside the steps)
        self.conditioning_map = torch.zeros(B, L, C, device=dev, dtype=half)
        self.conditioning_map_ready = torch.zeros(B, dtype=torch.bool, device=dev)
        self.conditioning_image = torch.zeros(B, L, C, device=dev, dtype=half)
        self.conditioning_pointers = torch.zeros(B, SLOTS, C, device=dev)
        self.map_ring = torch.zeros(B, MAP_RING, L, C, device=dev, dtype=half)
        self.map_frame = torch.full((B, MAP_RING), NO_FRAME, dtype=long, device=dev)   # the frame each place holds
        self.image_ring = torch.zeros(S, MAP_RING, L, C, device=dev, dtype=half)
        self.pointer_ring = torch.zeros(B, POINTER_RING, SLOTS, C, device=dev)
        self.pointer_frame = torch.full((B, POINTER_RING), NO_FRAME, dtype=long, device=dev)
        # second conditioning frame (second_conditioning_frame=True): the frame of the latest add of objects after the
        # bucket's first frame, read with the first one in every memory attention (SAM 3.1 reads up to 4
        # conditioning frames, max_cond_frames_in_attn). Without it an object added later is only in the 6 ring
        # frames and its score falls (measured 2026-12-12: the pilot child lost for 11 s).
        self.second_conditioning_frame = second_conditioning_frame
        self.extra_frames = 1 if second_conditioning_frame else 0
        if second_conditioning_frame:
            self.conditioning_map2 = torch.zeros(B, L, C, device=dev, dtype=half)
            self.conditioning_image2 = torch.zeros(B, L, C, device=dev, dtype=half)
            self.conditioning_pointers2 = torch.zeros(B, SLOTS, C, device=dev)
            self.second_ready = torch.zeros(B, dtype=torch.bool, device=dev)
            self.second_start = torch.zeros(B, dtype=long, device=dev)
        # inputs of the steps
        self.frame_index = torch.zeros((), dtype=long, device=dev)
        self.frame_number = -1
        self.neck = None                                          # 3 input buffers, made on the first begin_frame
        self.interactive_maps, self.interactive = None, {}
        m = self.mask_size
        self.final_masks = torch.full((B, SLOTS, m, m), NO_OBJECT_LOGIT, device=dev)
        self.present = torch.ones(B, SLOTS, dtype=torch.bool, device=dev)
        self.conditioning = torch.zeros(B, SLOTS, dtype=torch.bool, device=dev)
        self.to_encode = torch.zeros(B, dtype=torch.bool, device=dev)
        self.suppression_group = torch.arange(B, device=dev)
        # outputs of the steps (overwritten by the next step)
        self.mask_logits = torch.full((B, SLOTS, m, m), NO_OBJECT_LOGIT, device=dev)
        self.object_score_logits = torch.full((B, SLOTS), NO_OBJECT_LOGIT, device=dev)
        self.object_pointers = torch.zeros(B, SLOTS, C, device=dev)
        self.valid = torch.zeros(B, SLOTS, dtype=torch.bool, device=dev)
        self.propagated = torch.zeros(B, dtype=torch.bool, device=dev)
        self.memory_scores = torch.full((B, SLOTS), NO_OBJECT_LOGIT, device=dev)
        self.kept = torch.ones(B, SLOTS, dtype=torch.bool, device=dev)
        self.bucket_peak = torch.zeros(B, self.memory_mask_size, self.memory_mask_size, device=dev) \
            if shared_suppression else None
        self.stream_of_bucket[-1] = 0                             # the scratch row is never free and never live
        # region capacities (query tokens per bucket) and buckets per call, small to large; the last one is all tokens
        if region_tiers is None:
            region_tiers = (((640, 14), (1024, 14), (1536, 14), (2560, 14), (L, 14)) if region_attention
                            else ((L, 28),))
        assert region_tiers[-1][0] == L
        self.region_tiers = tuple(region_tiers)
        self.work_index = {}
        layers = len(encoder.layers)
        # the region path's cache per bucket: self-attention keys / values and the attention output of all tokens
        self.self_keys = torch.zeros(B, layers, self.heads, L, C // self.heads, device=dev, dtype=half)
        self.self_values = torch.zeros(B, layers, self.heads, L, C // self.heads, device=dev, dtype=half)
        self.cache_tokens_first = False                           # layout of self_keys / self_values, see _set_cache_layout
        self._set_cache_layout("cache_tokens_first" in self.exact_fixes)
        self.attended = torch.zeros(B, L, C, device=dev, dtype=half)
        self.slot_region = torch.zeros(B, SLOTS, L, dtype=torch.bool, device=dev)   # each object's last stored mask
        self.region = torch.zeros(B, L, dtype=torch.bool, device=dev)               # the query region of this step
        self.detection_region = torch.zeros(B, L, dtype=torch.bool, device=dev)     # detections now, per bucket (72 x 72)
        self.last_full = np.full(B, -10 ** 6, np.int64)
        self.objects_at_full = np.full(B, -1, np.int64)
        self.last_propagated = np.full(B, -10, np.int64)
        self.step_plan, self.launches = None, 0
        self.tile_weights = {}                                    # slot class -> the first mask convolution's weights of its channels

    def _set_cache_layout(self, tokens_first):
        """self-attention cache as (B, layers, H, L, d) (heads first) or (B, layers, L, H, d) (tokens first)"""
        if tokens_first != self.cache_tokens_first:
            self.self_keys = self.self_keys.transpose(2, 3).contiguous()
            self.self_values = self.self_values.transpose(2, 3).contiguous()
            self.cache_tokens_first = tokens_first

    # ------------------------------------------------------------------ bookkeeping helpers (rare events)
    def _push(self):
        """copy the numpy bookkeeping to the GPU (small host-to-GPU copies, no sync)"""
        dev = self.device
        self.slot_valid.copy_(_to_gpu(self.slot_state == IN_USE, dev))
        self.bucket_stream.copy_(_to_gpu(np.maximum(self.stream_of_bucket, 0), dev))
        self.bucket_start.copy_(_to_gpu(self.conditioning_frame, dev))

    def live_buckets(self):
        """indices of the buckets that have at least one object in use"""
        return np.nonzero((self.slot_state == IN_USE).any(1))[0]

    def free_bucket(self):
        """index of a bucket that is not in use"""
        free = np.nonzero(self.stream_of_bucket[:-1] < 0)[0]
        assert len(free), "no free bucket: raise bucket_capacity"
        return int(free[0])

    # ------------------------------------------------------------------ inputs of a frame
    @torch.inference_mode()
    def begin_frame(self, frame_idx, propagation_maps, propagation_position, interactive_maps=None):
        """Give the image features of this frame for all streams.

        propagation_maps: SAM 3.1's propagation neck ("sam2_backbone_fpn_0/1/2"), 3 tensors
            (S, 256, 288, 288), (S, 256, 144, 144), (S, 256, 72, 72), before conv_s0 / conv_s1.
        propagation_position: the neck's position encoding of the last level, (1 or S, 256, 72, 72); a constant,
            read on the first call only.
        interactive_maps: the interactive neck ("interactive_backbone_fpn_0/1/2"), same shapes. Only read by
            add_objects, so it can be None on frames without new or reconditioned objects.
        """
        first_frame = self.neck is None
        if "no_neck_copy" in self.exact_fixes:
            self.neck = list(propagation_maps)                    # read in place; valid until the next begin_frame
        if first_frame:
            assert propagation_maps[2].shape[0] == self.stream_count
            if self.neck is None:
                self.neck = [torch.empty_like(level) for level in propagation_maps]
            L, C = self.tokens, self.channels
            self.position = propagation_position[:1].flatten(2).transpose(1, 2).clone()        # (1, L, C)
            # the position + time code of the ring keys and the time code of the ring pointers never change,
            # because a key place always holds the same frame age
            self.ring_position = (self.position[:, None] + self.map_time_code[self.map_ages - 1][None, :, None]
                                  ).reshape(1, (MAP_RING - 1) * L, C)
            self.ring_pointer_position = self.pointer_time_code[self.pointer_ages].repeat_interleave(SLOTS, dim=0)[None]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                decoder = self.model.sam_mask_decoder
                self.fine = decoder.conv_s0(propagation_maps[0]).clone()
                self.middle = decoder.conv_s1(propagation_maps[1]).clone()
        for buffer, level in zip(self.neck, propagation_maps):
            if buffer is not level:
                buffer.copy_(level)
        self.frame_index.fill_(frame_idx)
        self.frame_number = frame_idx
        self.interactive_maps, self.interactive = interactive_maps, {}

    def _interactive_features(self, stream):
        """the interactive head's image inputs for one stream, made on first use in a frame"""
        if stream not in self.interactive:
            model, maps = self.model, self.interactive_maps
            assert maps is not None, "add_objects needs interactive_maps in begin_frame"
            decoder = model.interactive_sam_mask_decoder
            tokens = maps[2][stream:stream + 1].flatten(2).permute(2, 0, 1) + model.interactivity_no_mem_embed
            self.interactive[stream] = (
                tokens.permute(1, 2, 0).reshape(1, self.channels, self.grid, self.grid),
                [decoder.conv_s0(maps[0][stream:stream + 1]), decoder.conv_s1(maps[1][stream:stream + 1])])
        return self.interactive[stream]

    # ------------------------------------------------------------------ propagation
    def _plan(self, frame_idx):
        """Which buckets are tracked on this frame and how (CPU): a list of (region capacity, bucket indices).
        Region attention: the query region of a bucket = its objects' last stored masks on the 72 x 72 grid, with
        a margin; a full pass every `full_pass_every` frames, when the object count changed (option), right after
        the bucket's start, or with an empty region. ONE host read per step: the region sizes."""
        f, B, L = frame_idx, self.capacity - 1, self.tokens
        live = (self.slot_state == IN_USE).any(1)
        active = live & (self.conditioning_frame >= 0) & (self.conditioning_frame < f)
        buckets = np.nonzero(active)[0]
        if self.region_attention:
            grid = (self.slot_region & self.slot_valid[:, :, None]).any(1)
            if self.detections_in_region:
                grid = grid | self.detection_region
            grid = grid.view(-1, 1, self.grid, self.grid).float()
            grid = F.max_pool2d(grid, 2 * self.region_margin + 1, stride=1, padding=self.region_margin) > 0
            self.region.copy_(grid.flatten(1))
            size = self.region.sum(1).cpu().numpy()  # guard-ok: the one host read of a step, (B) integers
            objects = (self.slot_state == IN_USE).sum(1)
            full = (active & ((self.last_propagated != f - 1) | (f - self.last_full >= self.full_pass_every)
                              | ((objects != self.objects_at_full) & self.full_on_object_count_change)
                              | (size == 0)))
        else:
            size, full = np.zeros(B + 1, np.int64), active.copy()
        self.last_full[full] = f
        self.objects_at_full[full] = (self.slot_state == IN_USE).sum(1)[full]
        self.last_propagated[active] = f
        size = np.where(full, L, size)
        if full.any():
            self.region[_to_gpu(np.nonzero(full)[0], self.device)] = True
        self.step_plan = dict(full=full, size=size, active=active)
        work = []
        for capacity, per_call in self.region_tiers:                 # smallest tier that holds the region
            lower = max([c for c, _ in self.region_tiers if c < capacity], default=0)
            chosen = buckets[(size[buckets] > lower) & (size[buckets] <= capacity)]
            work += [(capacity, per_call, chosen[i:i + per_call]) for i in range(0, len(chosen), per_call)]
        return work

    def _frame_start_body(self):
        """per stream, once per frame: the mask decoder's two fine feature maps and the image ring"""
        decoder, f = self.model.sam_mask_decoder, self.frame_index
        self.fine.copy_(decoder.conv_s0(self.neck[0]))
        self.middle.copy_(decoder.conv_s1(self.neck[1]))
        image = self.neck[2].flatten(2).transpose(1, 2)
        self.image_ring.index_copy_(1, (f % MAP_RING).view(1), image[:, None].to(self.image_ring.dtype))

    @staticmethod
    def _rotate(x, freqs):
        """rotary positions on x (n, heads, N, d) with per-token freqs (n, 1, N, d / 2), complex"""
        xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        return torch.view_as_real(xc * freqs).flatten(3).type_as(x)

    def _layer_used_lengths(self, layer, number, tgt, image, memory, memory_image, memory_position, rows, idx, inside,
                            self_freqs, cross_freqs, key_freqs, queries_used, keys_used, tokens_first):
        """One memory-attention layer of _region_pass_body with used-length attention (the same arithmetic as the
        padded path). All head tensors are tokens first (n, N, H, d), the attention kernel's layout: no transpose
        copies. memory, memory_image, memory_position and key_freqs come from valid_keys_first."""
        t2 = layer.norm1(tgt)
        q = self._rotate(tokens_first(layer.self_attn_q_proj(t2)), self_freqs)
        k = self._rotate(tokens_first(layer.self_attn_k_proj(t2)), self_freqs)
        v = tokens_first(layer.self_attn_v_proj(t2))
        write = write_region_rows_tokens_first if self.cache_tokens_first else write_region_rows
        keys = write(self.self_keys, rows, number, idx, inside, k)
        values = write(self.self_values, rows, number, idx, inside, v)
        tgt = tgt + layer.self_attn_out_proj(attention_used_lengths(q, keys, values, queries_used))
        t2 = layer.norm2(tgt)
        q = self._rotate(tokens_first(layer.image_cross_attn_q_proj(image) + layer.cross_attn_q_proj(t2)), cross_freqs)
        k = tokens_first(layer.image_cross_attn_k_proj(memory_image) + layer.cross_attn_k_proj(memory) + memory_position)
        k = self._rotate(k, key_freqs).to(q.dtype)
        v = tokens_first(layer.cross_attn_v_proj(memory))
        tgt = tgt + layer.cross_attn_out_proj(attention_used_lengths(q, k, v, queries_used, keys_used))
        return tgt + layer.linear2(layer.activation(layer.linear1(layer.norm3(tgt))))

    def _second_frame(self, what, a=None, b=None):
        """the second conditioning frame's part of a tensor list of the memory attention ([] without the option).
        It sits right after the first conditioning frame (maps, images, time codes, "there" flags, pointers)."""
        if not self.second_conditioning_frame:
            return []
        if what == "map":
            return [self.conditioning_map2[a, b][:, None]]
        if what == "image":
            return [self.conditioning_image2[a, b][:, None]]
        if what == "pointers":
            return [self.conditioning_pointers2[a].to(torch.bfloat16)]
        if what == "there":
            return [self.second_ready[a][:, None]]
        if what == "pointer_there":
            return [self.second_ready[a][:, None].expand(-1, SLOTS)]
        age = self.frame_index - self.second_start[a]
        if what == "code":
            return [self.map_time_code[torch.where((age <= 0) | (age >= MAP_RING), MAP_RING - 1, MAP_RING - age - 1)][:, None]]
        code = self.pointer_time_code[age.abs().clamp(max=len(self.pointer_time_code) - 1)]
        return [code[:, None].expand(len(a), SLOTS, code.shape[-1])]

    def _make_second_conditioning_frame(self, bucket, f):
        """the memory of frame f (just stored in the rings by encode_memory_after_add after a late add) becomes the
        bucket's second conditioning frame and leaves the rings; the next step is a full pass"""
        stream = int(self.stream_of_bucket[bucket])
        self.conditioning_map2[bucket] = self.map_ring[bucket, f % MAP_RING]
        self.map_frame[bucket, f % MAP_RING] = NO_FRAME
        self.conditioning_image2[bucket] = self.neck[2][stream].flatten(1).transpose(0, 1)
        self.conditioning_pointers2[bucket] = self.pointer_ring[bucket, f % POINTER_RING]
        self.pointer_frame[bucket, f % POINTER_RING] = NO_FRAME
        self.second_ready[bucket] = True
        self.second_start[bucket] = f
        self.last_full[bucket] = -10 ** 6

    def _region_pass_body(self, tier, rows_most=None, keys_most=None):
        """Memory attention + mask decoder for the buckets listed in self.work_index[tier], with Q query tokens per
        bucket. Q = tier, or rows_most = the largest region of the call (known on the host; the rows cut away are
        padding). keys_most = the largest number of memory keys a bucket of the call can have (the key rows cut
        away do not exist).
        Queries = the first Q tokens of the bucket's region (padded with tokens outside it, which are computed and
        thrown away). Self-attention reads all 5,184 keys / values of the bucket's cache, with the region rows
        made new. Cross-attention reads the same region of the conditioning frame and of the 6 ring frames + all
        pointers; padded tokens and missing frames get weight 0 through the extra channels. Tokens outside the
        region keep the cached output. Q = 5,184 with a full region is SAM 3.1's full memory attention."""
        model, L, C, H = self.model, self.tokens, self.channels, self.heads
        encoder, f = model.transformer.encoder, self.frame_index
        b = self.work_index[tier]                                                        # (n) bucket indices
        Q = tier if rows_most is None else rows_most
        assert not self.cache_tokens_first or self.used_length_attention
        n, d = len(b), C // H
        active = b < self.capacity - 1                                                   # the last row is scratch
        streams = self.bucket_stream[b]
        region = self.region[b]                                                          # (n, L) bool
        idx = torch.argsort(region.to(torch.uint8), dim=1, descending=True, stable=True)[:, :Q]   # region first
        inside = region.gather(1, idx)                                                   # (n, Q) real query?
        idx3 = idx[..., None].expand(n, Q, C)
        rows = b[:, None]
        image = self.neck[2].flatten(2).transpose(1, 2)[streams].gather(1, idx3)         # (n, Q, C)
        position = self.position[0][idx]                                                 # (n, Q, C)
        map_places = (f - self.map_ages) % MAP_RING
        pointer_places = (f - self.pointer_ages) % POINTER_RING
        places = map_places[None, :, None]
        pointer_tokens = SLOTS * (POINTER_RING + self.extra_frames)
        pointers = torch.cat([self.conditioning_pointers[b].to(torch.bfloat16), *self._second_frame("pointers", b),
                              self.pointer_ring[rows, pointer_places[None]].flatten(1, 2).to(torch.bfloat16)], 1)
        pointer_image = pointers.new_zeros(n, pointer_tokens, C)
        memory = torch.cat([
            torch.cat([self.conditioning_map[rows, idx][:, None], *self._second_frame("map", rows, idx),
                       self.map_ring[b[:, None, None], places, idx[:, None]]], 1).flatten(1, 2), pointers], 1)
        memory_image = torch.cat([
            self.conditioning_image[rows, idx][:, None], *self._second_frame("image", rows, idx),
            self.image_ring[streams[:, None, None], places, idx[:, None]]], 1).flatten(1, 2)
        memory_image = torch.cat([memory_image, pointer_image], 1)
        age = f - self.bucket_start[b]
        start_code = self.map_time_code[torch.where((age <= 0) | (age >= MAP_RING), MAP_RING - 1, MAP_RING - age - 1)]
        codes = torch.cat([start_code[:, None], *self._second_frame("code", b), self.map_time_code[self.map_ages - 1][None].expand(n, -1, -1)], 1)
        start_pointer_code = self.pointer_time_code[age.abs().clamp(max=len(self.pointer_time_code) - 1)]
        pointer_position = torch.cat([start_pointer_code[:, None].expand(n, SLOTS, C), *self._second_frame("pointer_code", b),
                                      self.ring_pointer_position.expand(n, -1, -1)], 1)
        memory_position = torch.cat([(position[:, None] + codes[:, :, None]).flatten(1, 2), pointer_position], 1)
        frame_there = torch.cat([
            self.conditioning_map_ready[b][:, None], *self._second_frame("there", b),
            self.map_frame[rows, map_places[None]] == (f - self.map_ages)[None]], 1)     # (n, 7)
        pointer_there = self.pointer_frame[rows, pointer_places[None]] == (f - self.pointer_ages)[None]
        key_there = torch.cat([(frame_there[:, :, None] & inside[:, None]).flatten(1),
                               torch.ones_like(inside[:, :SLOTS]), *self._second_frame("pointer_there", b), pointer_there.repeat_interleave(SLOTS, dim=1)], 1)
        key_missing = torch.where(key_there, 0.0, MISSING_KEY)[:, None, :, None]
        M, rope_keys = key_there.shape[1], (MAP_RING + self.extra_frames) * Q
        head_index = torch.arange(H, device=self.device)
        layer0 = encoder.layers[0]
        self_freqs = layer0.self_attention_rope.freqs_cis[idx][:, None]                  # (n, 1, Q, d / 2)
        cross_freqs = layer0.cross_attention_rope.freqs_cis[idx][:, None]
        key_freqs = cross_freqs.repeat(1, 1, MAP_RING + self.extra_frames, 1)
        idx_heads = idx[:, None, :, None].expand(n, H, Q, d)
        fresh = inside[:, None, :, None]
        tgt = image + 0.1 * position
        used = self.used_length_attention
        if used:
            queries_used = inside.sum(1, dtype=torch.int32).clamp(min=1)
            memory_position = memory_position.expand(n, M, C)
            (memory, memory_image, memory_position), all_key_freqs, keys_used = valid_keys_first(
                key_there, [memory, memory_image, memory_position], key_freqs, keys_most)
            self_freqs_tokens, cross_freqs_tokens = self_freqs.transpose(1, 2), cross_freqs.transpose(1, 2)

        def tokens_first(x):
            return x.reshape(n, -1, H, d)

        def heads(x):
            return x.reshape(n, -1, H, d).transpose(1, 2)

        for number, layer in enumerate(encoder.layers):
            if used:
                tgt = self._layer_used_lengths(
                    layer, number, tgt, image, memory, memory_image, memory_position, rows, idx, inside,
                    self_freqs_tokens, cross_freqs_tokens, all_key_freqs, queries_used, keys_used, tokens_first)
                continue
            t2 = layer.norm1(tgt)
            q = self._rotate(heads(layer.self_attn_q_proj(t2)), self_freqs)
            k = self._rotate(heads(layer.self_attn_k_proj(t2)), self_freqs)
            v = heads(layer.self_attn_v_proj(t2))
            # only the region rows of the cache are written (padded places write back their old value)
            cache_rows = (b[:, None, None], number, head_index[None, :, None], idx[:, None, :])     # -> (n, H, Q, d)
            self.self_keys[cache_rows] = torch.where(fresh, k.to(self.self_keys.dtype), self.self_keys[cache_rows])
            self.self_values[cache_rows] = torch.where(fresh, v.to(self.self_values.dtype), self.self_values[cache_rows])
            keys, values = self.self_keys[b, number], self.self_values[b, number]
            out = F.scaled_dot_product_attention(q, keys, values).transpose(1, 2).reshape(n, Q, C)
            tgt = tgt + layer.self_attn_out_proj(out)
            t2 = layer.norm2(tgt)
            q = self._rotate(heads(layer.image_cross_attn_q_proj(image) + layer.cross_attn_q_proj(t2)), cross_freqs)
            k = heads(layer.image_cross_attn_k_proj(memory_image) + layer.cross_attn_k_proj(memory) + memory_position)
            k = torch.cat([self._rotate(k[:, :, :rope_keys], key_freqs), k[:, :, rope_keys:]], 2)
            v = heads(layer.cross_attn_v_proj(memory))
            q = torch.cat([q, q.new_ones(n, H, Q, 1), q.new_zeros(n, H, Q, PAD - 1)], -1)
            k = torch.cat([k.to(q.dtype), key_missing.expand(n, H, M, 1).to(q.dtype), q.new_zeros(n, H, M, PAD - 1)], -1)
            v = torch.cat([v, v.new_zeros(n, H, M, PAD)], -1)
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                out = F.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(d))
            out = out[..., :d].transpose(1, 2).reshape(n, Q, C)
            tgt = tgt + layer.cross_attn_out_proj(out)
            tgt = tgt + layer.linear2(layer.activation(layer.linear1(layer.norm3(tgt))))
        new = encoder.norm(tgt).to(self.attended.dtype)
        self.attended[rows, idx] = torch.where(inside[..., None], new, self.attended[rows, idx])
        attended = self.attended[b]
        features = attended.transpose(1, 2).reshape(n, C, self.grid, self.grid)
        # mask decoder: SAM 3.1's own module (_forward_sam_heads, propagation path)
        slot_valid = self.slot_valid[b]
        on = slot_valid[..., None].float()
        slot_code = on * model.output_valid_embed[None] + (1 - on) * model.output_invalid_embed[None]
        out = model.sam_mask_decoder(image_embeddings=features, image_pe=self.decoder_position,
                                     high_res_features=[self.fine[streams], self.middle[streams]],
                                     multimask_output=True, extra_per_object_embeddings=slot_code)
        scores = out["object_score_logits"]                                              # (n, 16, 1)
        appears = scores > self.score_threshold
        best = out["iou_pred"].argmax(-1)                                                # (n, 16)
        size = out["masks"].shape[-1]
        if "pick_mask_before_cast" in self.exact_fixes:           # the same values: pick 1 of 3, then mask and cast
            masks = out["masks"].gather(2, best[..., None, None, None].expand(n, SLOTS, 1, size, size))[:, :, 0]
            masks = torch.where(appears[..., None], masks, NO_OBJECT_LOGIT).float()
        else:
            masks = torch.where(appears[..., None, None], out["masks"], NO_OBJECT_LOGIT).float()
            masks = masks.gather(2, best[..., None, None, None].expand(n, SLOTS, 1, size, size))[:, :, 0]
        token = out["sam_tokens_out"].gather(2, best[..., None, None].expand(n, SLOTS, 1, C))[:, :, 0]
        pointer = model.obj_ptr_proj(token)
        there = appears.float()
        pointer = (there * pointer + (1 - there) * model.no_obj_ptr_linear(pointer)).float()
        pointer = pointer * slot_valid[..., None]                    # SAM 3.1 stores zeros in slots not in use
        valid = slot_valid & active[:, None]
        masks = torch.where(valid[..., None, None], masks, NO_OBJECT_LOGIT)
        self.mask_logits[b] = masks
        self.object_score_logits[b] = torch.where(valid, scores[..., 0].float(), NO_OBJECT_LOGIT)
        self.object_pointers[b] = pointer
        self.valid[b] = valid
        self.propagated[b] = active
        place = (f % POINTER_RING).expand_as(b)                      # a tensor index (a 0-dim index would sync)
        self.pointer_ring[b, place] = torch.where(active[:, None, None], pointer, self.pointer_ring[b, place])
        self.pointer_frame[b, place] = torch.where(active, f, self.pointer_frame[b, place])
        seen = F.max_pool2d((masks > 0).float(), size // self.grid).flatten(2) > 0       # (n, 16, 5184)
        self.slot_region[b] = torch.where(active[:, None, None], seen, self.slot_region[b])

    def _propagate_work(self, work):
        """the network work of propagate for the plan `work` (list of (region capacity, buckets per call, buckets))"""
        B, fixes, f = self.capacity - 1, self.exact_fixes, self.frame_number
        if "no_fill_of_all_masks" not in fixes:      # with the fix: rows of buckets not propagated keep old values
            self.mask_logits.fill_(NO_OBJECT_LOGIT)
        self.object_score_logits.fill_(NO_OBJECT_LOGIT)
        self.object_pointers.zero_()
        self.valid.zero_()
        self.propagated.zero_()
        self._frame_start_body()
        size = self.step_plan["size"]
        for Q, per_call, buckets in work:
            self.work_index[Q] = _to_gpu(buckets, self.device)
            rows_most = keys_most = None
            if "cut_query_rows" in fixes:                        # the region sizes are on the host already
                rows_most = max(1, int(size[buckets].max()))
            if "cut_key_rows" in fixes:
                # a bucket that started on frame c has at frame f: its conditioning frame, at most f - 1 - c ring
                # frames (6 are read), 16 conditioning pointers, at most f - 1 - c pointer frames (15 are read)
                frames = f - 1 - self.conditioning_frame[buckets]
                keys_most = int(((1 + np.clip(frames, 0, MAP_RING - 1)) * size[buckets]
                                 + SLOTS + SLOTS * np.clip(frames, 0, POINTER_RING - 1)
                                 + self.extra_frames * (size[buckets] + SLOTS)).max())   # the second conditioning frame
            self._region_pass_body(Q, rows_most, keys_most)

    @torch.inference_mode()
    def propagate(self, frame_idx, propagation_maps=None, propagation_position=None, interactive_maps=None):
        """Track all buckets that have memory into this frame (SAM 3.1's "propagation_only" step).

        Call begin_frame first, or give the neck maps here. Returns a dict of fixed buffers (the next step
        overwrites them):
          mask_logits            (B, 16, 288, 288) float32; the best of the 3 masks; -1024 where the object score
                                 says "not there", in slots not in use and in buckets not propagated
          object_score_logits    (B, 16) float32; -1024 where not valid
          object_pointers        (B, 16, 256) float32; zeros in slots not in use (as SAM 3.1 stores them)
          valid                  (B, 16) bool: slot in use and bucket propagated on this frame
          propagated             (B) bool: bucket in use, has its conditioning memory, did not start on this frame
        The pointers are stored for this frame. The memory map is stored later by encode_memory.
        self.step_plan tells what was done: full (B+1) bool, size (B+1) query tokens, active (B+1) bool.
        """
        if propagation_maps is not None:
            self.begin_frame(frame_idx, propagation_maps, propagation_position, interactive_maps)
        assert self.frame_number == frame_idx
        B = self.capacity - 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            work = self._plan(frame_idx)
            self._propagate_work(work)
        self.launches = len(work) + 1
        return dict(mask_logits=self.mask_logits[:B], object_score_logits=self.object_score_logits[:B],
                    object_pointers=self.object_pointers[:B], valid=self.valid[:B], propagated=self.propagated[:B])

    # ------------------------------------------------------------------ memory encoding
    def _memory_masks(self, part):
        """final masks of some buckets at 1152 (as _tracker_update_memories), absent objects forced to -1024"""
        masks = torch.where(self.present[part][..., None, None], self.final_masks[part], NO_OBJECT_LOGIT)
        size = self.memory_mask_size
        return F.interpolate(masks, size=(size, size), mode="bilinear", align_corners=False)

    def _encode_body(self):
        """the whole memory step on the fixed buffers"""
        model, B, C = self.model, self.capacity, self.channels
        f = self.frame_index
        encoder = model.maskmem_backbone
        image_part = encoder.pix_feat_proj(self.neck[2])                                 # (S, C, 72, 72), per stream
        chosen = self.to_encode & self.slot_valid.any(1)
        competes = self.slot_valid & chosen[:, None]
        parts = [slice(s, min(s + self.buckets_per_memory_call, B)) for s in range(0, B, self.buckets_per_memory_call)]
        if self.shared_suppression:              # highest logit per pixel over all objects of a suppression group
            for part in parts:
                ranked = self._memory_masks(part).masked_fill(~competes[part][..., None, None], float("-inf"))
                self.bucket_peak[part] = ranked.amax(1)
            group_peak = torch.full_like(self.bucket_peak, float("-inf")).index_reduce_(
                0, self.suppression_group, self.bucket_peak, "amax")
        slot_number = torch.arange(SLOTS, device=self.device)[None, :, None, None]
        at_start = self.bucket_start == f
        place = (f % MAP_RING).view(1)
        for part in parts:
            valid = competes[part]
            masks = self._memory_masks(part)
            # SAM 3.1's _suppress_object_pw_area_shrinkage: each pixel goes to the object with the highest logit;
            # an object that keeps less than 30 % of its area gets all logits clamped to <= -10
            ranked = masks.masked_fill(~valid[..., None, None], float("-inf"))
            mine = ranked.argmax(1, keepdim=True) == slot_number
            if self.shared_suppression:
                mine = mine & (ranked == group_peak.index_select(0, self.suppression_group[part])[:, None])
            area_before = (masks > 0).sum(dim=(-1, -2))
            area_after = ((masks > 0) & mine).sum(dim=(-1, -2))
            kept = area_after / torch.clamp(area_before, min=1.0) >= 0.3
            masks = torch.where(kept[..., None, None], masks, torch.clamp(masks, max=-10.0))
            scores = torch.where((masks > 0).any(dim=(-1, -2)), 10.0, -10.0)             # (G, 16)
            # SAM 3.1's _encode_new_memory
            on = self.slot_valid[part]
            mask_channels = torch.sigmoid(masks)
            mask_channels = mask_channels * model.sigmoid_scale_for_mem_enc
            mask_channels = (mask_channels + model.sigmoid_bias_for_mem_enc) * on[..., None, None]   # 0 as in mux
            flags = torch.where(self.conditioning[part] & on, model.condition_as_mask_input_fg,
                                model.condition_as_mask_input_bg) * on
            flag_channels = flags[..., None, None].to(mask_channels.dtype).expand_as(mask_channels)
            x = encoder.mask_downsampler(torch.cat([mask_channels, flag_channels], 1))
            x = image_part.index_select(0, self.bucket_stream[part]) + x
            x = encoder.out_proj(encoder.fuser(x))
            there = ((scores > self.score_threshold) & on).float()
            absent_code = ((1 - there)[..., None] * model.no_obj_embed_spatial[None]).sum(dim=1)     # (G, C)
            x += absent_code[..., None, None].expand_as(x)                               # in place, as SAM 3.1
            tokens = x.to(torch.bfloat16).flatten(2).transpose(1, 2)                     # (G, 5184, 256)
            first = chosen[part] & at_start[part]
            later = chosen[part] & ~at_start[part]
            self.conditioning_map[part] = torch.where(first[:, None, None], tokens, self.conditioning_map[part])
            self.conditioning_map_ready[part] = self.conditioning_map_ready[part] | first
            old = self.map_ring[part].index_select(1, place)
            self.map_ring[part].index_copy_(1, place, torch.where(later[:, None, None, None], tokens[:, None], old))
            old = self.map_frame[part].index_select(1, place)
            self.map_frame[part].index_copy_(1, place, torch.where(later[:, None], f, old))
            self.memory_scores[part] = torch.where(valid, scores, NO_OBJECT_LOGIT)
            self.kept[part] = kept | ~valid

    @torch.inference_mode()
    def encode_memory(self, frame_idx, mask_logits=None, object_present=None, conditioning=None,
                      suppression_group=None, buckets=None):
        """Store the memory map of this frame from the FINAL masks (after the caller's rules), one batched pass.
        The same steps as SAM 3.1's _tracker_update_memories + _encode_new_memory:
          masks 288 -> 1152 (bilinear); area-shrinkage suppression among the objects of one suppression group;
          object score = +10 if any pixel > 0 else -10; sigmoid * 2 - 1; 16 mask channels + 16 "set from a mask"
          channels; mask downsampler + image projection + fuser; "no object" code for empty slots.

        mask_logits        (B, 16, 288, 288) float32; only slots in use are read. None = the buffer
                           self.final_masks was filled by the caller.
        object_present     optional (B, 16) bool; False = treat the object as absent (mask forced to -1024)
        conditioning       optional (B, 16) bool: objects whose mask was set from a detection on this frame.
                           Default: the slots given to add_objects on this frame.
        suppression_group  optional (B) integers in 0 .. B-1: buckets with the same number compete in the
                           area-shrinkage step (SAM 3.1: all states of one session). Default: each bucket alone.
        buckets            optional (B) bool or list of bucket indices to encode. Default: all buckets in use.
        Returns a dict of fixed buffers: object_score_logits (B, 16) (+10 / -10; -1024 where not encoded),
        kept (B, 16) bool (False = suppressed by the area-shrinkage step).
        """
        assert self.frame_number == frame_idx
        dev, B = self.device, self.capacity
        if mask_logits is not None:
            self.final_masks[:len(mask_logits)].copy_(mask_logits)
        self.present.fill_(True)
        if object_present is not None:
            object_present = torch.as_tensor(object_present, device=dev)
            self.present[:len(object_present)].copy_(object_present)
        if conditioning is None:
            conditioning = self.conditioning_slots & (self.conditioning_slots_frame == frame_idx)[:, None]
        conditioning = torch.as_tensor(conditioning, device=dev)
        self.conditioning[:len(conditioning)].copy_(conditioning)
        if buckets is None:
            self.to_encode.fill_(True)
        else:
            chosen = np.asarray(buckets)
            if chosen.dtype != bool:
                chosen = np.isin(np.arange(B), chosen)
            self.to_encode.zero_()
            self.to_encode[:len(chosen)].copy_(_to_gpu(chosen, dev))
        self.suppression_group.copy_(torch.arange(B, device=dev))
        if suppression_group is not None:
            assert self.shared_suppression
            suppression_group = torch.as_tensor(suppression_group, device=dev)
            self.suppression_group[:len(suppression_group)].copy_(suppression_group)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            self._encode_body()
        return dict(object_score_logits=self.memory_scores[:B - 1], kept=self.kept[:B - 1])

    @torch.inference_mode()
    def encode_memory_on_tiles(self, frame_idx, masks, pair_of_bucket, object_of_slot, shared_pairs=False):
        """The same result as encode_memory (up to rounding), with the mask work only on tiles near the objects.

        SAM 3.1's mask downsampler (4 convolutions 3 x 3, stride 2, with a per-pixel norm) is local: an output
        token reads only the mask pixels of its own token and of the token above / left of it. Where every mask
        channel is "no object" after the cast to bfloat16 (logit below -6.46, here: below -7), the output is a
        constant that depends only on which slots are in use (and on the image border: first row / first column).
          1. the 72 x 72 token grid is cut into 9 x 9 tiles of 8 x 8 tokens; a tile of a bucket is computed when a
             mask of its pair (suppression group) is above -7 in it or next to it
          2. per computed tile: masks 288 -> 1152 on a crop (one more token row / column above / left, so the
             crop's zero padding is not seen), area-shrinkage step (areas summed over the tiles), sigmoid * 20 - 10,
             mask downsampler on the 144 x 144 crop
          3. all other tokens: the "empty" output of the bucket, made from a constant 32 x 32 input
          4. fuser + image projection on the whole map, per bucket (only buckets in use), stored as encode_memory
        masks           (G, N, 288, 288) float32 final masks, row = pair (suppression group), objects in table order
        pair_of_bucket  (B + 1) int64 tensor
        object_of_slot  (B + 1, 16) int64 tensor: the place of the slot's object in the pair's table, -1 = no object
        shared_pairs    True = some pair has more than one bucket (then the pixel peak over the pair is needed)
        self.tile_counts = (tiles computed, tiles in all)."""
        assert self.frame_number == frame_idx
        model, dev, f, C = self.model, self.device, frame_idx, self.channels
        encoder = model.maskmem_backbone
        down = encoder.mask_downsampler.encoder
        TILE, grid = 8, self.grid
        tiles_per_side = grid // TILE
        ratio = self.mask_size // grid                                    # 4 mask pixels per token
        fine = self.memory_mask_size // grid                              # 16 pixels per token at 1152
        scale, bias = float(model.sigmoid_scale_for_mem_enc), float(model.sigmoid_bias_for_mem_enc)
        assert self.memory_mask_size == 4 * self.mask_size
        # a logit below -7 must give exactly `bias` after the cast to bfloat16 (8 bits: half a step = |bias| / 512 at most)
        assert bias < 0 and scale / (1 + math.exp(7.0)) < 2.0 ** math.floor(math.log2(-bias)) / 256
        live_np = self.live_buckets()
        if not len(live_np):
            self.tile_counts = (0, 0)
            return
        live = _to_gpu(live_np, dev)
        n = len(live)
        pair = pair_of_bucket[live]
        on = self.slot_valid[live]                                        # (n, 16)
        conditioning = torch.from_numpy(
            self.conditioning_slots[live_np] & (self.conditioning_slots_frame[live_np] == f)[:, None]).to(dev)
        flags = torch.where(conditioning & on, float(model.condition_as_mask_input_fg),
                            float(model.condition_as_mask_input_bg)) * on                 # (n, 16)
        place = object_of_slot[live]                                      # (n, 16)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            # which tiles: a mask pixel above -7, its neighbours (bilinear resize), the token below / right of it
            touched = (masks > -7.0).any(1, keepdim=True).float()                         # (G, 1, 288, 288)
            touched = F.max_pool2d(F.max_pool2d(touched, 3, stride=1, padding=1), ratio)  # (G, 1, 72, 72)
            touched = F.max_pool2d(F.max_pool2d(touched, 3, stride=1, padding=1), TILE)[:, 0] > 0   # (G, 9, 9)
            wanted = touched[pair].flatten()                                              # (n * 81) tiles to compute
            bucket_scores = torch.full((n, SLOTS), -10.0, device=dev)
            kept = torch.zeros(n, SLOTS, dtype=torch.bool, device=dev)       # no tile = no positive pixel = not kept
            # the "empty" output of each bucket: 2 x 2 tokens (first row / column see the image border)
            constant = torch.cat([bias * on.float(), flags], 1)[:, :, None, None].expand(n, 2 * SLOTS, 2 * fine, 2 * fine)
            empty = down(constant)                                                        # (n, C, 2, 2)
            edge = torch.arange(grid, device=dev).clamp(max=1)
            x = empty[:, :, edge][:, :, :, edge].permute(0, 2, 3, 1).contiguous()         # (n, 72, 72, C)
            # the pixel work runs on the first `width` slot channels only: buckets are grouped by their highest
            # slot in use (2 / 4 / 8 / 16 channels); the other channels are constant 0 (slot not in use)
            highest = torch.where(on, torch.arange(SLOTS, device=dev)[None], -1).amax(1)  # (n)
            width_of_bucket = torch.full_like(highest, SLOTS)
            for width in (8, 4, 2):
                width_of_bucket = torch.where(highest < width, width, width_of_bucket)
            # the tiles sorted by channel class; ONE host read: the 4 class sizes
            tiles_per_bucket = tiles_per_side * tiles_per_side
            class_of_bucket = (width_of_bucket > 2).long() + (width_of_bucket > 4) + (width_of_bucket > 8)
            key = torch.where(wanted, class_of_bucket.repeat_interleave(tiles_per_bucket), 4)
            order = torch.argsort(key, stable=True)
            class_sizes = torch.bincount(key, minlength=5)[:4].tolist()  # guard-ok: the one host read of the tile encoder
            U = sum(class_sizes)
            self.tile_counts = (U, n * tiles_per_bucket)
            class_start = 0
            token = torch.arange(TILE, device=dev)
            side = (TILE + 1) * fine                                                      # 144
            span = torch.arange((TILE + 1) * ratio + 2, device=dev) - 1                   # 38 mask pixels, 1 more each side
            pixel = torch.arange(side, device=dev)[None]

            def enlarge(small):
                big = F.interpolate(small, scale_factor=4, mode="bilinear", align_corners=False)
                return big[:, :, ratio:ratio + side, ratio:ratio + side]

            for width, class_size in zip((2, 4, 8, 16), class_sizes):
                if not class_size:
                    continue
                chosen = order[class_start:class_start + class_size]                      # flat (bucket, tile) numbers
                class_start += class_size
                c_unit = chosen // tiles_per_bucket
                c_row = (chosen % tiles_per_bucket) // tiles_per_side
                c_col = chosen % tiles_per_side
                first_token_row = (c_row * TILE - 1).clamp(min=0)                         # the crop: 9 x 9 tokens
                first_token_col = (c_col * TILE - 1).clamp(min=0)
                rows = (first_token_row[:, None] * ratio + span[None]).clamp(0, self.mask_size - 1)
                cols = (first_token_col[:, None] * ratio + span[None]).clamp(0, self.mask_size - 1)
                slot_place = place[c_unit, :width]                                        # (u, width)
                has_object = slot_place >= 0
                crop = masks[pair[c_unit][:, None, None, None], slot_place.clamp(min=0)[:, :, None, None],
                             rows[:, None, :, None], cols[:, None, None, :]]              # (u, width, 38, 38)
                crop = torch.where(has_object[:, :, None, None], crop, NO_OBJECT_LOGIT)
                high = enlarge(crop)                                                      # (u, width, 144, 144)
                unit_on = on[c_unit, :width]
                ranked = high.masked_fill(~unit_on[:, :, None, None], float("-inf"))
                mine = ranked.argmax(1, keepdim=True) == torch.arange(width, device=dev)[None, :, None, None]
                if shared_pairs:                 # the highest logit of the pixel over all objects of the pair
                    object_rows = torch.arange(masks.shape[1], device=dev)
                    peak = enlarge(masks[pair[c_unit][:, None, None, None], object_rows[None, :, None, None],
                                         rows[:, None, :, None], cols[:, None, None, :]]).amax(1, keepdim=True)
                    mine = mine & (ranked >= peak)
                # the tile's own pixels inside the crop (the crop starts one token early, except at the border)
                row_start = (c_row * TILE - first_token_row) * fine
                col_start = (c_col * TILE - first_token_col) * fine
                own_rows = (pixel >= row_start[:, None]) & (pixel < row_start[:, None] + TILE * fine)
                own_cols = (pixel >= col_start[:, None]) & (pixel < col_start[:, None] + TILE * fine)
                positive = (high > 0) & own_rows[:, None, :, None] & own_cols[:, None, None, :]
                area_before = torch.zeros(n, width, dtype=torch.int64, device=dev).index_add_(
                    0, c_unit, positive.sum(dim=(-1, -2)))
                area_after = torch.zeros(n, width, dtype=torch.int64, device=dev).index_add_(
                    0, c_unit, (positive & mine).sum(dim=(-1, -2)))
                class_kept = area_after / torch.clamp(area_before, min=1.0) >= 0.3
                in_class = (width_of_bucket == width)[:, None]
                kept[:, :width] = torch.where(in_class, class_kept, kept[:, :width])
                bucket_scores[:, :width] = torch.where(in_class & class_kept & (area_before > 0), 10.0,
                                                       bucket_scores[:, :width])
                high = torch.where(class_kept[c_unit][:, :, None, None], high, torch.clamp(high, max=-10.0))
                if "tile_input_channels" in self.exact_fixes:
                    # the first convolution with only the input channels that are not 0 in this class (the same sum)
                    first = down[0]
                    if width not in self.tile_weights:
                        channels = torch.cat([torch.arange(width), SLOTS + torch.arange(width)]).to(dev)
                        layout = (torch.channels_last if first.weight.is_contiguous(memory_format=torch.channels_last)
                                  and not first.weight.is_contiguous() else torch.contiguous_format)
                        self.tile_weights[width] = first.weight[:, channels].contiguous(memory_format=layout)
                    planes = torch.empty(len(chosen), 2 * width, side, side, device=dev, dtype=torch.bfloat16)
                    planes[:, :width] = (torch.sigmoid(high) * scale + bias) * unit_on[:, :, None, None]
                    planes[:, width:] = flags[c_unit, :width][:, :, None, None]
                    out = down[1:](F.conv2d(planes, self.tile_weights[width], first.bias, first.stride, first.padding,
                                            first.dilation, first.groups))
                else:
                    planes = torch.zeros(len(chosen), 2 * SLOTS, side, side, device=dev, dtype=torch.bfloat16)
                    planes[:, :width] = (torch.sigmoid(high) * scale + bias) * unit_on[:, :, None, None]
                    planes[:, SLOTS:SLOTS + width] = flags[c_unit, :width][:, :, None, None]
                    out = down(planes)                                                    # (u, C, 9, 9)
                crop_rows = (c_row * TILE - first_token_row)[:, None] + token[None]       # (u, 8) rows in the crop
                crop_cols = (c_col * TILE - first_token_col)[:, None] + token[None]
                units = torch.arange(len(chosen), device=dev)[:, None, None]
                tile_tokens = out.permute(0, 2, 3, 1)[units, crop_rows[:, :, None], crop_cols[:, None, :]]
                x[c_unit[:, None, None], (c_row * TILE)[:, None, None] + token[None, :, None],
                  (c_col * TILE)[:, None, None] + token[None, None, :]] = tile_tokens.to(x.dtype)
            x = x.permute(0, 3, 1, 2)
            image_part = encoder.pix_feat_proj(self.neck[2])                              # (S, C, 72, 72)
            x = image_part.index_select(0, self.bucket_stream[live]) + x
            x = encoder.out_proj(encoder.fuser(x))
            there = ((bucket_scores > self.score_threshold) & on).float()
            absent_code = ((1 - there)[..., None] * model.no_obj_embed_spatial[None]).sum(dim=1)     # (n, C)
            x += absent_code[..., None, None].expand_as(x)
            tokens = x.to(torch.bfloat16).flatten(2).transpose(1, 2)                      # (n, 5184, C)
        begins = self.bucket_start[live] == f
        self.conditioning_map[live] = torch.where(begins[:, None, None], tokens, self.conditioning_map[live])
        self.conditioning_map_ready[live] = self.conditioning_map_ready[live] | begins
        ring_place = f % MAP_RING
        self.map_ring[live, ring_place] = torch.where(begins[:, None, None], self.map_ring[live, ring_place], tokens)
        self.map_frame[live, ring_place] = torch.where(begins, self.map_frame[live, ring_place], f)
        self.memory_scores[live] = torch.where(on, bucket_scores, NO_OBJECT_LOGIT)
        self.kept[live] = kept | ~on

    @torch.inference_mode()
    def encode_memory_after_add(self, frame_idx, bucket, mask_logits, object_score_logits, conditioning=None):
        """Store the memory map of this frame for ONE bucket the way SAM 3.1 does it right after objects were set
        from masks (propagate_in_video_preflight(run_mem_encoder=True) -> _consolidate_temp_output_across_obj).
        SAM 3.1 runs this after _tracker_add_new_objects, which comes AFTER _tracker_update_memories in a frame,
        so on a frame with new objects this map replaces the one of encode_memory for that bucket (a rare
        event). Differences to encode_memory:
          masks 288 -> 1008 (bilinear), then each pixel keeps only the object with the highest logit (the others
          are clamped to <= -10); no area-shrinkage step; the mask downsampler resizes 1008 -> 1152 itself
          (antialias); the object scores are the given ones, not made from the masks.

        mask_logits          (16, 288, 288): SAM 3.1's stored masks of the frame for the slots of the bucket
                             (old objects: the propagated masks; new objects: the +1024 / -1024 mask at video
                             size, without the overlap with the other new masks, antialias-resized to 288)
        object_score_logits  (16): the propagated scores of the old objects, +10 / -10 for the new ones
        conditioning         optional (16) bool. Default: the slots given to add_objects on this frame.
        """
        assert self.frame_number == frame_idx
        model, f, dev = self.model, frame_idx, self.device
        encoder = model.maskmem_backbone
        on = self.slot_valid[bucket][None]                                               # (1, 16)
        if conditioning is None:
            conditioning = self.conditioning_slots[bucket] & (self.conditioning_slots_frame[bucket] == f)
        conditioning = torch.as_tensor(conditioning, device=dev)[None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            masks = F.interpolate(mask_logits[None].float(), size=(model.image_size, model.image_size),
                                  mode="bilinear", align_corners=False)
            ranked = masks.masked_fill(~on[..., None, None], float("-inf"))
            mine = ranked.argmax(1, keepdim=True) == torch.arange(SLOTS, device=dev)[None, :, None, None]
            masks = torch.where(mine, masks, torch.clamp(masks, max=-10.0))
            mask_channels = torch.sigmoid(masks)
            mask_channels = mask_channels * model.sigmoid_scale_for_mem_enc
            mask_channels = (mask_channels + model.sigmoid_bias_for_mem_enc) * on[..., None, None]
            flags = torch.where(conditioning & on, model.condition_as_mask_input_fg,
                                model.condition_as_mask_input_bg) * on
            flag_channels = flags[..., None, None].to(mask_channels.dtype).expand_as(mask_channels)
            x = encoder.mask_downsampler(torch.cat([mask_channels, flag_channels], 1))
            stream = int(self.stream_of_bucket[bucket])
            x = encoder.pix_feat_proj(self.neck[2][stream:stream + 1]) + x
            x = encoder.out_proj(encoder.fuser(x))
            there = ((object_score_logits[None].float() > self.score_threshold) & on).float()
            absent_code = ((1 - there)[..., None] * model.no_obj_embed_spatial[None]).sum(dim=1)
            x += absent_code[..., None, None].expand_as(x)
            tokens = x.to(torch.bfloat16).flatten(2).transpose(1, 2)[0]
        if self.conditioning_frame[bucket] == f:
            self.conditioning_map[bucket] = tokens
            self.conditioning_map_ready[bucket] = True
        else:
            self.map_ring[bucket, f % MAP_RING] = tokens
            self.map_frame[bucket, f % MAP_RING] = f
            if self.second_conditioning_frame:                    # a late add: its frame is a conditioning frame
                self._make_second_conditioning_frame(bucket, f)

    # ------------------------------------------------------------------ new, reconditioned and removed objects
    @torch.inference_mode()
    def add_objects(self, frame_idx, bucket, masks, stream=None, slots=None):
        """Set objects of one bucket from detection masks on this frame (SAM 3.1's "mask_as_output" path:
        _use_mask_as_output through the interactive mask head, then add_new_masks_to_existing_state or
        recondition_masks_in_existing_state). One bucket per call (a rare event).

        masks   (n, 1152, 1152) bool or 0/1 float: the detection masks at SAM 3.1's input_mask_size
        stream  needed when the bucket is not in use yet: the bucket then starts on this stream, and this frame
                becomes its conditioning frame
        slots   None = new objects: they take the next empty slots, in order (as SAM 3.1)
                list of n slots in use = recondition these objects (their pointer of this frame is replaced)
        For a bucket that is already in use, call this after propagate of the same frame.
        The memory map of the frame is NOT made here: call encode_memory after all changes of the frame.
        Returns a dict: slots (list), mask_logits (n, 288, 288) (the +10 / -10 mask SAM 3.1 keeps as the output of
        the frame, antialiased to 288), object_score_logits (n) (+10 / -10), object_pointers (n, 256).
        """
        assert self.frame_number == frame_idx
        model, f = self.model, frame_idx
        n = len(masks)
        if self.stream_of_bucket[bucket] < 0:                        # the bucket starts here
            assert stream is not None and slots is None
            self.stream_of_bucket[bucket] = stream
            self.conditioning_frame[bucket] = f
            self.conditioning_map_ready[bucket] = False
            self.conditioning_pointers[bucket] = 0
            self.conditioning_image[bucket] = self.neck[2][stream].flatten(1).transpose(0, 1)
            self.map_frame[bucket] = NO_FRAME
            self.pointer_frame[bucket] = NO_FRAME
            if self.second_conditioning_frame:
                self.second_ready[bucket] = False
        stream = int(self.stream_of_bucket[bucket])
        if slots is None:
            empty = np.nonzero(self.slot_state[bucket] == EMPTY)[0]
            assert len(empty) >= n, "the bucket has not enough empty slots"
            slots = empty[:n].tolist()
            self.slot_state[bucket, slots] = IN_USE
        else:
            slots = list(slots)
            assert len(slots) == n and (self.slot_state[bucket, slots] == IN_USE).all()
        self._push()
        low, object_scores, pointer = self._mask_head(stream, masks)
        return self._set_from_masks(f, bucket, slots, low, object_scores, pointer)

    def _mask_head(self, stream, masks):
        """SAM 3.1's interactive mask head for masks (n, 1152, 1152) of one stream: the 288 mask SAM 3.1 keeps,
        the object scores (+10 / -10) and the object pointers. Each mask is computed alone (the batch only
        stacks them), so masks of several buckets of the stream can go in one call."""
        model, n = self.model, len(masks)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            features, fine_features = self._interactive_features(stream)
            mask_inputs = masks[:, None].float()
            mask_float = mask_inputs.to(features.dtype)
            high = mask_float * 20.0 - 10.0
            low = F.interpolate(high, size=(high.size(-2) // 4, high.size(-1) // 4), align_corners=False,
                                mode="bilinear", antialias=True)
            # the pointer: SAM 3.1's interactive head with the mask as a dense prompt (_forward_sam_heads)
            prompt = model.interactive_mask_downsample(mask_float)
            prompt_encoder = model.interactive_sam_prompt_encoder
            assert tuple(prompt.shape[-2:]) == tuple(prompt_encoder.mask_input_size)
            points = torch.zeros(n, 1, 2, device=self.device)
            labels = -torch.ones(n, 1, dtype=torch.int32, device=self.device)
            sparse, dense = prompt_encoder(points=(points, labels), boxes=None, masks=prompt)
            _, _, tokens, scores = model.interactive_sam_mask_decoder(
                image_embeddings=features, image_pe=prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense, multimask_output=False, repeat_image=True,
                high_res_features=fine_features)
            pointer = model.interactive_obj_ptr_proj(tokens[:, 0])
            there = (scores > self.score_threshold).float()
            pointer = there * pointer + (1 - there) * model.no_obj_ptr_linear(pointer)
            # _use_mask_as_output: the mask itself says if the object is there
            there = torch.any(mask_inputs.flatten(1).float() > 0.0, dim=1)[..., None].float()
            object_scores = 20.0 * there - 10.0
            pointer = (there * pointer + (1 - there) * model.no_obj_ptr_linear(pointer)).float()
        return low, object_scores, pointer

    def _set_from_masks(self, f, bucket, slots, low, object_scores, pointer):
        """store the pointers and the bookkeeping of objects set from masks (the end of add_objects)"""
        slot_index = torch.as_tensor(slots, device=self.device)
        if self.conditioning_frame[bucket] == f:
            self.conditioning_pointers[bucket, slot_index] = pointer
        else:
            self.pointer_ring[bucket, f % POINTER_RING, slot_index] = pointer
        seen = F.max_pool2d((low[:, 0] > 0).float()[None], low.shape[-1] // self.grid)[0].flatten(1) > 0
        self.slot_region[bucket, slot_index] = seen
        if self.conditioning_slots_frame[bucket] != f:
            self.conditioning_slots_frame[bucket] = f
            self.conditioning_slots[bucket] = False
        self.conditioning_slots[bucket, slots] = True
        return dict(slots=slots, mask_logits=low[:, 0].float(), object_score_logits=object_scores[:, 0],
                    object_pointers=pointer)

    @torch.inference_mode()
    def recondition_objects(self, frame_idx, items):
        """The same result as add_objects(frame_idx, bucket, masks, slots=slots) for every item, up to rounding;
        the interactive mask head runs ONE time per stream for all its items.
        items: list of (bucket, slots, masks (n, 1152, 1152)). Returns the list of result dicts."""
        assert self.frame_number == frame_idx
        results, by_stream = [None] * len(items), {}
        for number, (bucket, slots, masks) in enumerate(items):
            assert len(slots) == len(masks) and (self.slot_state[bucket, list(slots)] == IN_USE).all()
            by_stream.setdefault(int(self.stream_of_bucket[bucket]), []).append(number)
        for stream, members in by_stream.items():
            low, object_scores, pointer = self._mask_head(stream, torch.cat([items[i][2] for i in members]))
            start = 0
            for i in members:
                bucket, slots, masks = items[i]
                part = slice(start, start + len(masks))
                results[i] = self._set_from_masks(frame_idx, bucket, list(slots), low[part], object_scores[part],
                                                  pointer[part])
                start += len(masks)
        return results

    def remove_objects(self, bucket, slots):
        """Remove objects. As in SAM 3.1 the slot is not used again and the stored memory is not changed.
        When no object is left, the bucket is free again (SAM 3.1 deletes the state's bucket)."""
        assert (self.slot_state[bucket, list(slots)] == IN_USE).all()
        self.slot_state[bucket, list(slots)] = REMOVED
        if not (self.slot_state[bucket] == IN_USE).any():
            self.slot_state[bucket] = EMPTY
            self.stream_of_bucket[bucket] = -1
            self.conditioning_frame[bucket] = -1
            self.conditioning_slots_frame[bucket] = -1
            with torch.inference_mode():
                self.conditioning_map_ready[bucket] = False
        self._push()
