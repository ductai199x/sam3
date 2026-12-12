"""SAM 3.1's image model once per frame for many streams and many text prompts, with a token cache.

SAM 3.1 as published runs one session per text prompt, and every session runs the whole image model (trunk, three
necks, detector) on every frame: 14 prompts = 14 trunk passes per frame. CachedImageModel runs the image model ONE
time per step for S streams x P prompts and gives the tracker what it needs:
  detections   per (stream, prompt): scores after SAM 3.1's own NMS (score 0.4, IoM 0.1), boxes, 288 x 288 masks
  necks        the propagation neck and the interactive neck of every stream, as SAM 3.1's backbone makes them

front = "original"   SAM 3.1's image model exactly as SAM 3.1 runs it (all 200 queries, no token reuse). Measured:
                     72.0 ms per video frame for 14 prompts (8 streams on one H200).
front = "cached"     the token cache. The first step of a run is a full pass that fills the cache. On every later
                     step only a share of the tokens is computed again (token_share):
                       trunk            the 4 x 4 token blocks whose input moved most since they were last computed
                       fusion encoder   the tokens whose input moved most; layer 0's self-attention runs one time
                                        per frame (its input is the same for all prompts). Policy
                                        "presence_refresh": a (stream, prompt) row whose things come into the
                                        image or leave it runs in full on that frame (CACHE_POLICIES)
                       geometry encoder one time per frame (with no boxes and no points it does not read the text)
                       mask head        only the `queries_kept` best queries of the (frame, prompt) rows that have
                                        a detection above SAM 3.1's threshold; the same arithmetic in fewer steps
                     Measured with token_share 0.25: 19.9 ms per video frame for 14 prompts (8 streams, one H200).

Two exact changes are always on, also with front = "original" (the same arithmetic): the fusion encoder's
feature-size table is made one time on the GPU, and the decoder reads plain Python sizes (no hidden GPU wait).
SAM 3's semantic-segmentation head is not run (nothing reads its output).

The video model must be built for the front: build_sam3_multiplex_video_predictor(use_fa3=False,
use_rope_real=(front == "original")). The cached trunk path reads the rotary table as complex numbers.
"""
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from sam3.model.data_misc import FindStage
from sam3.model.sam3_multiplex_detector_utils import nms_masks

IMAGE_SIZE = 1008                          # SAM 3.1's input size (square)
GRID = IMAGE_SIZE // 14                    # 72 x 72 image tokens
TOKENS = GRID * GRID
WINDOW = 24                                # the trunk's window size (tokens)
TOKEN_BLOCK = 4                            # the trunk recomputes blocks of 4 x 4 tokens
FLEX_BLOCK = 64                            # block size of the windowed attention mask
LAST_TRUNK_BLOCK = 31
LAST_ENCODER_LAYER = 5
REFRESH_ROW_CLASSES = (8, 16, 24, 32, 48, 64, 80, 96)              # policy presence refresh: rows per call (above: all rows of the step)
ROW_BUCKET = 16                            # the mask head runs on a multiple of this many (frame, prompt) rows
DETECTION_SCORE, NMS_IOM = 0.4, 0.1        # SAM 3.1's detection score and NMS (as SAM 3.1's builder sets them)

# Which tokens the cached front computes again on a frame (OPTIMIZED_VIDEO_TRACKING.md section 10). Knobs:
#   presence_refresh_drift  tolerance of the output drift of a (stream, prompt) row in the last fusion-encoder layer
#                           (encoder_output_drift). Above it the row's encoder runs in full on the same frame.
#   oldest_share            this share of ALL tokens, taken out of token_share, goes to the tokens that were not
#                           computed for the longest time ("trunk_" or "encoder_" in front: for that part only)
#   candidate_refresh       True: a row that had, on the frame before, a detection between SAM 3.1's detection score
#                           and its new-object score runs its encoder in full (the cache's score error, up to 0.3,
#                           decides there if and when an object starts)
CACHE_POLICIES = {
    "presence_and_candidate_refresh": dict(presence_refresh_drift=0.15, candidate_refresh=True),
    # the tokens whose input changed most since they were last computed (the first policy)
    "most_changed": dict(),
    # the same, and a (stream, prompt) row whose things come into the image or leave it gets a full encoder pass
    "presence_refresh": dict(presence_refresh_drift=0.15),
    # the same as most_changed, with 10 % of the encoder tokens taken by age (every token within 10 frames)
    "most_changed_and_oldest": dict(encoder_oldest_share=0.10),
}
DEFAULT_CACHE_POLICY = "presence_and_candidate_refresh"


class NoOutput(torch.nn.Module):
    """Stands in for SAM 3's semantic-segmentation head, whose output nothing here reads."""

    def forward(self, x):
        return None


def _layer_norm(x, w, b, eps):
    return F.layer_norm(x, (x.shape[-1],), w, b, eps)


FLASH_ATTENTION_3 = False                  # CachedImageModel(flash_attention_3=True) sets it


def _self_attention(q, k, v):
    """attention of q (B, heads, N, d) on k, v (B, heads, M, d): torch's attention, or the FlashAttention 3 hub
    kernel when FLASH_ATTENTION_3 is set (8 heads x 32 on an H200: 2.6-2.8 ms against cuDNN's 3.6-3.9 ms for the
    fusion encoder's shapes; the same result up to rounding, largest difference 0.002)"""
    if not FLASH_ATTENTION_3:
        return F.scaled_dot_product_attention(q, k, v)
    from sam3.batched_tracker import flash_attention_3
    out = flash_attention_3().flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return (out[0] if isinstance(out, tuple) else out).transpose(1, 2)


def _heads(t, rows, nh):
    return t.reshape(rows, -1, nh, t.shape[-1] // nh).transpose(1, 2)


def _rotate(freqs, q, k, pos):
    f = freqs[pos][:, None]
    qc = torch.view_as_complex(q.float().reshape(*q.shape[:-1], -1, 2))
    kc = torch.view_as_complex(k.float().reshape(*k.shape[:-1], -1, 2))
    return torch.view_as_real(qc * f).flatten(3).type_as(q), torch.view_as_real(kc * f).flatten(3).type_as(k)


@torch.compile(dynamic=False)
def trunk_block_change(x, reference, block_tokens):
    """per block of 4 x 4 tokens: the largest relative change of the patch-embedding input since the token was last
    computed"""
    moved = (x.float() - reference.float()).norm(dim=-1) / reference.float().norm(dim=-1).clamp_min(1e-6)
    return moved[:, block_tokens].amax(-1)


def choose_by_policy(change, age, count, policy, part):
    """The `count` tokens (or token blocks) of each frame that are computed again. change (B, n): relative change of
    the input since the token was last computed. age (B, n): frames since the token was last computed. part:
    "trunk" or "encoder". See CACHE_POLICIES for the knobs."""
    oldest_count = round(policy.get(f"{part}_oldest_share", policy.get("oldest_share", 0)) * change.shape[1])
    if oldest_count:                                     # the oldest tokens of the frame
        change = change.scatter(1, age.topk(oldest_count, dim=1).indices, torch.inf)
    return change.topk(count, dim=1).indices


def tokens_of_blocks(blocks, block_tokens, window_place):
    """the tokens of the chosen blocks, sorted by window place"""
    tok = block_tokens[blocks].reshape(blocks.shape[0], -1)
    wplace, order = window_place[tok].sort(dim=1)
    return tok.gather(1, order), wplace


@torch.compile(dynamic=False)
def trunk_queries_keys_values(xs, rope_pos, n1w, n1b, qkvw, qkvb, freqs, eps: float, nh: int):
    B, R, C = xs.shape
    q, k, v = F.linear(_layer_norm(xs, n1w, n1b, eps), qkvw, qkvb).reshape(B, R, 3, nh, C // nh).permute(
        2, 0, 3, 1, 4).unbind(0)
    q, k = _rotate(freqs, q, k, rope_pos)
    return q, k, v


@torch.compile(dynamic=False)
def trunk_block_rest(xs, q, kc, vc, mask, pw, pb, n2w, n2b, f1w, f1b, f2w, f2b, eps: float, window: bool):
    B, R, C = xs.shape
    o = flex_attention(q, kc, vc, block_mask=mask) if window else F.scaled_dot_product_attention(q, kc, vc)
    x1 = xs + F.linear(o.transpose(1, 2).reshape(B, R, C), pw, pb)
    return x1 + F.linear(F.gelu(F.linear(_layer_norm(x1, n2w, n2b, eps), f1w, f1b)), f2w, f2b)


def put_rows(cache, place, values, dim):
    """cache[b, place[b, r]] = values[b, r], in place and outside torch.compile (scatter_ measured fastest)"""
    shape = (*place.shape, values.shape[-1]) if dim == 1 else values.shape
    index = place[..., None] if dim == 1 else place[:, None, :, None]
    cache.scatter_(dim, index.expand(*shape), values.to(cache.dtype))


@torch.compile(dynamic=False)
def encoder_token_change(tgt, ref, P: int, shared: bool):
    """per token: the relative change of the layer input since the token was last computed (largest of the prompts)"""
    N, L_, d = tgt.shape
    src = tgt[::P] if shared else tgt
    moved = (src.float() - ref.float()).norm(dim=-1)
    size = ref.float().norm(dim=-1)
    if not shared:
        moved, size = moved.reshape(N // P, P, L_).amax(1), size.reshape(N // P, P, L_).amin(1)
    return moved / size.clamp_min(1e-6)


@torch.compile(dynamic=False)
def encoder_queries_keys_values(tgt, pos, idx_f, n1w, n1b, inw, inb, eps: float, nh: int, P: int, shared: bool):
    N, L_, d = tgt.shape
    R = idx_f.shape[1]
    src, spos = (tgt[::P], pos[::P]) if shared else (tgt, pos)
    rows = src.shape[0]
    idx = idx_f.repeat_interleave(P, 0)
    sidx = idx_f if shared else idx
    ss = src.gather(1, sidx[..., None].expand(rows, R, d))
    ps = spos.gather(1, sidx[..., None].expand(rows, R, d))
    wq, wk, wv = inw.chunk(3)
    bq, bk, bv = inb.chunk(3)
    t2 = _layer_norm(ss, n1w, n1b, eps)
    q, k, v = (_heads(F.linear(t2 + ps, wq, bq), rows, nh), _heads(F.linear(t2 + ps, wk, bk), rows, nh),
               _heads(F.linear(t2, wv, bv), rows, nh))
    return idx, sidx, ss, q, k, v


@torch.compile(dynamic=False)
def encoder_output_drift(new, cached_output, idx):
    """Per (stream, prompt) row: how far the last layer's output of the tokens computed on this frame moved TOGETHER
    against their cached output (norm of the mean change / mean norm). Each token holds, per prompt, the answer to
    "is this thing in the image" (SAM 3's presence score reads it from all tokens). When the answer changes, the
    tokens computed on this frame move together, and ALL other cached tokens of the row hold the old answer."""
    old = cached_output.gather(1, idx[..., None].expand(*idx.shape, new.shape[-1])).float()
    return (new.float() - old).mean(1).norm(dim=-1) / old.norm(dim=-1).mean(1).clamp_min(1e-6)


@torch.compile(dynamic=False)
def encoder_layer_rest(tgt, idx, q, kc, vc, memory, memory_mask, ow, ob, n2w, n2b, c_inw, c_inb, c_ow, c_ob, n3w,
                       n3b, l1w, l1b, l2w, l2b, eps: float, nh: int, P: int, shared: bool):
    N, R = idx.shape
    d = tgt.shape[-1]
    o = F.linear(_self_attention(q, kc, vc).transpose(1, 2).reshape(q.shape[0], R, d), ow, ob)
    if shared:
        o = o.repeat_interleave(P, 0)
    t = tgt.gather(1, idx[..., None].expand(N, R, d)) + o
    cq, ck, cv = c_inw.chunk(3)
    cbq, cbk, cbv = c_inb.chunk(3)
    t2 = _layer_norm(t, n2w, n2b, eps)
    mask = None if memory_mask is None else ~memory_mask[:, None, None, :]
    ca = F.scaled_dot_product_attention(_heads(F.linear(t2, cq, cbq), N, nh), _heads(F.linear(memory, ck, cbk), N, nh),
                                        _heads(F.linear(memory, cv, cbv), N, nh), attn_mask=mask)
    t = t + F.linear(ca.transpose(1, 2).reshape(N, R, d), c_ow, c_ob)
    return t + F.linear(F.relu(F.linear(_layer_norm(t, n3w, n3b, eps), l1w, l1b)), l2w, l2b)


def _upsample_then_convolution_kernel(w):
    """3 x 3 conv after nearest 2x upsampling = 4 x 4 transposed conv with stride 2 (padding 1)"""
    a = torch.stack([w[:, :, 2], w[:, :, 1] + w[:, :, 2], w[:, :, 0] + w[:, :, 1], w[:, :, 0]], 2)
    a = torch.stack([a[..., 2], a[..., 1] + a[..., 2], a[..., 0] + a[..., 1], a[..., 0]], 3)
    return a.transpose(0, 1).contiguous()


@torch.compile(dynamic=False)
def pixel_masks_of_rows(f288, f144, enc, frame_of_row, m2, mb, w1, b1, k1, w2, b2, k2, g1w, g1b, g2w, g2b, eps: float,
                        groups: int):
    """the pixel decoder and mask product for the chosen rows and queries, the same arithmetic in fewer operations"""
    x1 = (F.conv_transpose2d(enc, k1, stride=2, padding=1) + F.conv2d(f144, w1, None, padding=1)[frame_of_row]
          + b1[None, :, None, None])
    p1 = F.relu(F.group_norm(x1, groups, g1w, g1b, eps))
    x2 = (F.conv_transpose2d(p1, k2, stride=2, padding=1) + F.conv2d(f288, w2, None, padding=1)[frame_of_row]
          + b2[None, :, None, None])
    p2 = F.relu(F.group_norm(x2, groups, g2w, g2b, eps))
    return torch.einsum("bqc,bchw->bqhw", m2.to(p2.dtype), p2) + mb[..., None, None].to(p2.dtype)


class CachedImageModel:
    """SAM 3.1's image model for `prompts` on any number of streams, one call per step.

    video_model: SAM 3.1's video model (predictor.model of build_sam3_multiplex_video_predictor). Its detector's
        modules get new forward functions here, so one video model serves one CachedImageModel.
    prompts: list of text prompts (the same for all streams).
    front: "original" = SAM 3.1's image model exactly as SAM 3.1 runs it; "cached" = the token cache.
    token_share: share of the trunk blocks and of the fusion-encoder tokens computed again on a cached step.
        1.0 = every step is a full pass (no reuse). Measured at 0.25 against 1.0 on the same tracker: see
        OPTIMIZED_VIDEO_TRACKING.md.
    cache_policy: name in CACHE_POLICIES: which tokens are computed again on a cached step.
    queries_kept: the mask head makes masks for this many best queries per (frame, prompt) row (cached front).
    compile_heads: torch.compile of the fusion encoder, the decoder and the mask head (cached front). The first
        steps of a run are slow (compiling).
    flash_attention_3: the fusion encoder's self-attention through the FlashAttention 3 hub kernel (cached front).
    """

    def __init__(self, video_model, prompts, front="cached", token_share=0.25, queries_kept=8, compile_heads=True,
                 cache_policy=DEFAULT_CACHE_POLICY, flash_attention_3=False):
        assert front in ("original", "cached"), front
        global FLASH_ATTENTION_3
        FLASH_ATTENTION_3 = flash_attention_3 and front == "cached"
        self.front, self.token_share, self.queries_kept = front, token_share, queries_kept
        self.policy = dict(CACHE_POLICIES[cache_policy])
        self.share_of_part = dict(trunk=token_share, encoder=token_share)    # tests set one part to 1.0
        self.record = None                                # a test sets a list: the choices of every cached step
        self.encoder_full_layers = []                     # per fusion-encoder layer: the layer on all tokens
        self.refreshed_rows = []                          # policy presence refresh: rows made new, per cached step
        self.detector = detector = video_model.detector
        self.new_object_score = video_model.new_det_thresh       # SAM 3.1 starts an object from this score
        self.prompts = list(prompts)
        self.prompt_count = len(self.prompts)
        self.mode = "original"                            # the mode of the current step: original | full | cached
        self.step_values = {}                             # values handed from one module to the next inside a step
        self.cache = {}                                   # the token cache (trunk blocks, encoder layers)
        self.sizes = {}
        self.necks = {}
        detector.segmentation_head.semantic_seg_head = NoOutput()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            self.text = detector.backbone.forward_text(self.prompts, device="cuda")
        ys, xs = torch.meshgrid(torch.arange(GRID), torch.arange(GRID), indexing="ij")
        window_id = ((ys // WINDOW) * (GRID // WINDOW) + xs // WINDOW).flatten().cuda()
        self.window_position = ((ys % WINDOW) * WINDOW + xs % WINDOW).flatten().cuda()
        self.all_positions = torch.arange(TOKENS, device="cuda")
        self.window_order = torch.argsort(window_id * WINDOW * WINDOW + self.window_position)
        self.window_place = torch.argsort(self.window_order)
        by, bx = torch.meshgrid(torch.arange(GRID // TOKEN_BLOCK), torch.arange(GRID // TOKEN_BLOCK), indexing="ij")
        iy, ix = torch.meshgrid(torch.arange(TOKEN_BLOCK), torch.arange(TOKEN_BLOCK), indexing="ij")
        self.block_tokens = ((by.flatten()[:, None] * TOKEN_BLOCK + iy.flatten()[None]) * GRID
                             + bx.flatten()[:, None] * TOKEN_BLOCK + ix.flatten()[None]).cuda()
        for number, block in enumerate(detector.backbone.vision_backbone.trunk.blocks):
            block.forward = self._cached_trunk_block(block, number, block.forward)
        self._constant_encoder_shapes(detector.transformer.encoder)
        self._plain_decoder_size(detector.transformer.decoder)
        self._geometry_once_per_frame(detector)
        self._mask_head_of_best_queries(detector)
        for number, layer in enumerate(detector.transformer.encoder.layers):
            layer.forward = self._cached_encoder_layer(layer, number, layer.forward)
        if front == "cached" and compile_heads:
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
            for module in (detector.transformer.encoder, detector.transformer.decoder, detector.segmentation_head):
                module.compile()
        # the tracker reads the necks of all streams as they come out of SAM 3.1's backbone (no copy per stream)
        forward_image = detector.backbone.forward_image

        def keep_necks(x):
            out = forward_image(x)
            self.necks["propagation"] = [level.tensors for level in out["sam2_backbone_out"]["backbone_fpn"]]
            self.necks["interactive"] = [level.tensors for level in out["interactive"]["backbone_fpn"]]
            self.necks["position"] = out["sam2_backbone_out"]["vision_pos_enc"][-1][:1]
            return out

        detector.backbone.forward_image = keep_necks

    # ------------------------------------------------------------------ token cache of the trunk
    def _cached_trunk_block(self, blk, number, original):
        attn = blk.attn
        window = blk.window_size > 0
        assert not window or blk.window_size == WINDOW
        assert isinstance(blk.ls1, torch.nn.Identity) and isinstance(blk.mlp.act, torch.nn.GELU)
        assert self.front == "original" or attn.freqs_cis is not None, "build with use_rope_real=False"
        weights = (blk.norm1.weight, blk.norm1.bias, attn.qkv.weight, attn.qkv.bias, attn.proj.weight, attn.proj.bias,
                   blk.norm2.weight, blk.norm2.bias, blk.mlp.fc1.weight, blk.mlp.fc1.bias, blk.mlp.fc2.weight,
                   blk.mlp.fc2.bias)
        key = f"block {number}"
        L, cache, step = TOKENS, self.cache, self.step_values

        def forward(x):
            B, H, W, C = x.shape
            nh, hd = attn.num_heads, C // attn.num_heads
            xf = x.reshape(B, L, C)
            if self.mode == "full" or self.share_of_part["trunk"] >= 1:     # the original block, keeping keys, values
                if number == 0:
                    cache["trunk"] = dict(reference=xf.clone(), age=xf.new_ones((B, len(self.block_tokens)),
                                                                                 dtype=torch.float32))
                    step.pop("set", None)
                q, k, v = attn.qkv(blk.norm1(xf)).reshape(B, L, 3, nh, hd).permute(2, 0, 3, 1, 4).unbind(0)
                q, k = _rotate(attn.freqs_cis, q, k,
                               (self.window_position if window else self.all_positions)[None].expand(B, L))
                if window:
                    q, k, v = (t[:, :, self.window_order].reshape(B, nh, -1, WINDOW * WINDOW, hd).transpose(1, 2)
                               .flatten(0, 1) for t in (q, k, v))
                    o = F.scaled_dot_product_attention(q, k, v)
                    o = o.reshape(B, -1, nh, WINDOW * WINDOW, hd).transpose(1, 2).reshape(B, nh, L, hd)[
                        :, :, self.window_place]
                    k, v = (t.reshape(B, -1, nh, WINDOW * WINDOW, hd).transpose(1, 2).reshape(B, nh, L, hd)
                            for t in (k, v))
                else:
                    o = F.scaled_dot_product_attention(q, k, v)
                x1 = xf + attn.proj(o.transpose(1, 2).reshape(B, L, C))
                y = x1 + blk.mlp(blk.norm2(x1))
                cache[key] = dict(k=k.contiguous(), v=v.contiguous())
                if number == LAST_TRUNK_BLOCK:
                    cache["trunk"]["final"] = y.clone()
                return y.reshape(B, H, W, C)
            trunk = cache["trunk"]
            if number == 0:                                          # the frame's one recompute set and block mask
                block_count = max(1, round(self.share_of_part["trunk"] * len(self.block_tokens)))
                change, age = trunk_block_change(xf, trunk["reference"], self.block_tokens), trunk["age"]
                blocks = choose_by_policy(change, age, block_count, self.policy, "trunk")
                if self.record is not None:
                    self.record.append(("trunk", change.cpu(), age.cpu(), blocks.cpu()))  # guard-ok: test record
                age += 1
                age.scatter_(1, blocks, 1.0)
                tok, wplace = tokens_of_blocks(blocks, self.block_tokens, self.window_place)
                R = tok.shape[1]
                q_window = wplace // (WINDOW * WINDOW)
                step["set"] = dict(tok=tok, wplace=wplace, rope_window=self.window_position[tok], mask=create_block_mask(
                    lambda b, h, q, kv: q_window[b, q] == kv // (WINDOW * WINDOW), B, None, R, L, device=x.device,
                    BLOCK_SIZE=FLEX_BLOCK))
                step["xs"] = xf.gather(1, tok[..., None].expand(B, R, C))
                put_rows(trunk["reference"], tok, step["xs"], 1)
            fs, st = step["set"], cache[key]
            place = fs["wplace"] if window else fs["tok"]
            q, k, v = trunk_queries_keys_values(step["xs"], fs["rope_window"] if window else fs["tok"], *weights[:4],
                                                attn.freqs_cis, eps=blk.norm1.eps, nh=nh)
            put_rows(st["k"], place, k, 2)
            put_rows(st["v"], place, v, 2)
            step["xs"] = trunk_block_rest(step["xs"], q, st["k"], st["v"], fs["mask"], *weights[4:],
                                          eps=blk.norm1.eps, window=window)
            if number == LAST_TRUNK_BLOCK:
                put_rows(trunk["final"], fs["tok"], step["xs"], 1)
                return trunk["final"].reshape(B, H, W, C)            # read within this step only
            return x                                                 # not read: the next block uses step["xs"]
        cached_path = torch.compiler.disable(forward)

        def entry(x):
            return original(x) if self.mode == "original" else cached_path(x)
        return entry

    # ------------------------------------------------------------------ token cache of the fusion encoder
    def _cached_encoder_layer(self, layer, number, original):
        """layer 0's self-attention input is the same for all prompt rows of a frame, so it runs once per frame"""
        sa, ca = layer.self_attn, layer.cross_attn_image
        shared = number == 0
        assert layer.pre_norm and layer.activation is F.relu and layer.pos_enc_at_attn
        assert not layer.pos_enc_at_cross_attn_queries and not layer.pos_enc_at_cross_attn_keys
        key = f"layer {number}"
        L, P, cache = TOKENS, self.prompt_count, self.cache

        def full_layer(tgt, memory, pos, memory_mask, shared):
            """the layer on all tokens. Returns the output, and the self-attention input, keys and values"""
            N, _, d = tgt.shape
            nh = sa.num_heads
            rows = N // P if shared else N
            src, spos = (tgt[::P], pos[::P]) if shared else (tgt, pos)
            wq, wk, wv = sa.in_proj_weight.chunk(3)
            bq, bk, bv = sa.in_proj_bias.chunk(3)
            t2 = layer.norm1(src)
            q, k, v = (_heads(F.linear(t2 + spos, wq, bq), rows, nh), _heads(F.linear(t2 + spos, wk, bk), rows, nh),
                       _heads(F.linear(t2, wv, bv), rows, nh))
            o = sa.out_proj(_self_attention(q, k, v).transpose(1, 2).reshape(rows, L, d))
            t = tgt + (o.repeat_interleave(P, 0) if shared else o)
            t = t + ca(query=layer.norm2(t), key=memory, value=memory, key_padding_mask=memory_mask)[0]
            return t + layer.linear2(layer.activation(layer.linear1(layer.norm3(t)))), src, k, v
        self.encoder_full_layers.append(full_layer)

        def forward(*args, **kw):
            kw.pop("act_ckpt_enable", None)
            tgt, memory, pos = kw["tgt"], kw["memory"], kw["query_pos"]
            assert kw.get("tgt_key_padding_mask") is None and tgt.shape[1] == L
            N, _, d = tgt.shape
            nh = sa.num_heads
            if self.mode == "full" or self.share_of_part["encoder"] >= 1:
                y, src, k, v = full_layer(tgt, memory, pos, kw.get("memory_key_padding_mask"), shared)
                cache[key] = dict(ref=src.clone(), out=y.clone(), k=k.contiguous(), v=v.contiguous(),
                                  age=src.new_ones((N // P, L), dtype=torch.float32))
                return y
            if number == 0:
                self.step_values["encoder input"] = (tgt, memory, pos, kw.get("memory_key_padding_mask"))
            st = cache[key]
            R = max(1, int(self.share_of_part["encoder"] * L))
            change = encoder_token_change(tgt, st["ref"], P=P, shared=shared)
            idx_f = choose_by_policy(change, st["age"], R, self.policy, "encoder")
            if self.record is not None:
                self.record.append((key, change.cpu(), st["age"].cpu(), idx_f.cpu()))  # guard-ok: test record
            st["age"] += 1
            st["age"].scatter_(1, idx_f, 1.0)
            idx, sidx, ss, q, k, v = encoder_queries_keys_values(
                tgt, pos, idx_f, layer.norm1.weight, layer.norm1.bias, sa.in_proj_weight, sa.in_proj_bias,
                eps=layer.norm1.eps, nh=nh, P=P, shared=shared)
            put_rows(st["k"], sidx, k, 2)
            put_rows(st["v"], sidx, v, 2)
            t = encoder_layer_rest(
                tgt, idx, q, st["k"], st["v"], memory, kw.get("memory_key_padding_mask"), sa.out_proj.weight,
                sa.out_proj.bias, layer.norm2.weight, layer.norm2.bias, ca.in_proj_weight, ca.in_proj_bias,
                ca.out_proj.weight, ca.out_proj.bias, layer.norm3.weight, layer.norm3.bias, layer.linear1.weight,
                layer.linear1.bias, layer.linear2.weight, layer.linear2.bias, eps=layer.norm1.eps, nh=nh, P=P,
                shared=shared)
            tolerance = self.policy.get("presence_refresh_drift") if number == LAST_ENCODER_LAYER else None
            candidates = cache.get("candidate rows") if number == LAST_ENCODER_LAYER else None
            if tolerance:
                drift = encoder_output_drift(t, st["out"], idx)
                if self.record is not None:
                    self.record.append(("drift", drift.cpu()))  # guard-ok: test record
            put_rows(st["out"], idx, t, 1)
            put_rows(st["ref"], sidx, ss, 1)
            if tolerance or candidates is not None:
                refresh = drift > tolerance if tolerance else candidates
                if tolerance and candidates is not None:
                    refresh = refresh | candidates
                rows = torch.nonzero(refresh).flatten()                 # one host read per step
                self.refreshed_rows.append(len(rows))
                if len(rows):
                    self._refresh_encoder_rows(rows)
            return st["out"]                                         # read within this step only
        cached_path = torch.compiler.disable(forward)

        def entry(*args, **kw):
            if self.mode == "original":
                kw.pop("act_ckpt_enable", None)
                return original(*args, **kw)
            return cached_path(*args, **kw)
        return entry

    def _refresh_encoder_rows(self, rows):
        """The fusion encoder in full (all tokens, all layers) for the (stream, prompt) rows `rows` of this frame, and
        their whole cache made new. One batched call; the row count is filled up to a fixed class."""
        tgt, memory, pos, memory_mask = self.step_values["encoder input"]
        capacity = next((c for c in REFRESH_ROW_CLASSES if c >= len(rows)), len(tgt))
        rows = torch.cat([rows, rows[:1].expand(min(capacity, len(tgt)) - len(rows))])
        x, memory, pos = tgt[rows], memory[rows], pos[rows]
        memory_mask = None if memory_mask is None else memory_mask[rows]
        for number, full_layer in enumerate(self.encoder_full_layers):
            st = self.cache[f"layer {number}"]
            x, src, k, v = full_layer(x, memory, pos, memory_mask, False)
            st["out"][rows] = x.to(st["out"].dtype)
            if number:               # layer 0's input, keys and values are shared by the prompts of a stream: kept
                st["ref"][rows], st["k"][rows], st["v"][rows] = (src.to(st["ref"].dtype), k.to(st["k"].dtype),
                                                                 v.to(st["v"].dtype))

    # ------------------------------------------------------------------ exact speed-ups
    def _constant_encoder_shapes(self, encoder):
        """SAM 3's encoder builds the feature-size table from Python lists on every call: made once on the GPU"""
        made, sizes = {}, self.sizes

        def prepare(srcs, masks, pos_embeds):
            assert masks is None or masks[0] is None
            src_flatten, pos_flatten, shapes = [], [], []
            for lvl, (src, pos_embed) in enumerate(zip(srcs, pos_embeds)):
                shapes.append(tuple(src.shape[-2:]))
                src_flatten.append(src.flatten(2).transpose(1, 2))
                pos_embed = pos_embed.flatten(2).transpose(1, 2)
                if encoder.level_embed is not None:
                    pos_embed = pos_embed + encoder.level_embed[lvl].view(1, 1, -1)
                pos_flatten.append(pos_embed)
            key = (tuple(shapes), src_flatten[0].shape[0], src_flatten[0].device)
            if key not in made:
                spatial = torch.tensor(shapes, dtype=torch.long, device=key[2])
                start = torch.cat((spatial.new_zeros((1,)), spatial.prod(1).cumsum(0)[:-1]))
                made[key] = (spatial, start, torch.ones((key[1], encoder.num_feature_levels, 2), device=key[2]))
            spatial, start, ratios = made[key]
            sizes["feature"] = shapes[0]
            return torch.cat(src_flatten, 1), None, torch.cat(pos_flatten, 1), start, ratios, spatial
        encoder._prepare_multilevel_features = prepare

    def _plain_decoder_size(self, decoder):
        """SAM 3's decoder compares sizes that are GPU tensors (a hidden wait per layer): plain Python sizes instead"""
        original, sizes = decoder._get_rpb_matrix, self.sizes

        def rpb(reference_boxes, feat_size):
            if isinstance(feat_size[0], torch.Tensor):
                feat_size = sizes["feature"]
            return original(reference_boxes, feat_size)
        decoder._get_rpb_matrix = rpb

    def _geometry_once_per_frame(self, detector):
        """with no boxes and no points the geometry encoder's output does not depend on the text: once per frame"""
        geo, P = detector.geometry_encoder, self.prompt_count
        original = geo.forward

        def forward(geo_prompt, img_feats, img_sizes, img_pos_embeds, **kw):
            rows = img_feats[-1].shape[1]
            if self.mode == "original" or rows % P:
                return original(geo_prompt=geo_prompt, img_feats=img_feats, img_sizes=img_sizes,
                                img_pos_embeds=img_pos_embeds, **kw)
            b = rows // P
            feats, masks = original(geo_prompt=detector._get_dummy_prompt(b), img_feats=[x[:, ::P] for x in img_feats],
                                    img_sizes=img_sizes, img_pos_embeds=[x[:, ::P] for x in img_pos_embeds], **kw)
            return feats.repeat_interleave(P, 1), masks.repeat_interleave(P, 0)
        geo.forward = forward

    def _mask_head_of_best_queries(self, detector):
        """masks only for the `queries_kept` best queries (SAM 3.1's score: sigmoid of pred_logits) of the (frame,
        prompt) rows that have one above SAM 3.1's detection score; the other rows get empty masks (nothing there
        passes SAM 3.1's threshold)"""
        head = detector.segmentation_head
        pd = head.pixel_decoder
        run_heads = detector._run_segmentation_heads
        original_forward = head.forward
        assert pd.interpolation_mode == "nearest" and not pd.shared_conv and head.presence_head is None
        kernels, step, L, kept = {}, self.step_values, TOKENS, self.queries_kept

        def heads(out, *args, **kw):
            if self.mode == "original":
                return run_heads(out, *args, **kw)
            probs = out["pred_logits"].sigmoid().squeeze(-1).float()
            keep_all = probs.topk(kept, dim=1).indices
            rows = torch.nonzero(probs.max(1).values > DETECTION_SCORE).flatten()        # one host read per step
            n = len(rows)
            padded = max(ROW_BUCKET, -(-n // ROW_BUCKET) * ROW_BUCKET)
            step["mask_rows"] = torch.cat([rows, rows.new_zeros(padded - n)])
            step["keep_all"], step["rows"] = keep_all, rows
            return run_heads(out, *args, **kw)

        def forward(backbone_feats, obj_queries, image_ids, encoder_hidden_states=None, prompt=None, prompt_mask=None,
                    **kw):
            if head.cross_attend_prompt is not None:
                t = head.cross_attn_norm(encoder_hidden_states)
                t = head.cross_attend_prompt(query=t, key=prompt, value=prompt, key_padding_mask=prompt_mask)[0]
                encoder_hidden_states = t + encoder_hidden_states
            rows, keep = step["mask_rows"], step["keep_all"][step["mask_rows"]]
            f288, f144, f72 = [f.tensors if hasattr(f, "tensors") else f for f in backbone_feats]
            enc_all = encoder_hidden_states.permute(1, 2, 0)[..., :L].reshape(-1, f72.shape[1], GRID, GRID)
            q = obj_queries[-1][rows]
            m = head.mask_predictor.mask_embed(q.gather(1, keep[..., None].expand(*keep.shape, q.shape[-1])))
            Wi = head.instance_seg_head.weight[:, :, 0, 0]
            if not kernels:
                kernels.update(k1=_upsample_then_convolution_kernel(pd.conv_layers[0].weight),
                               k2=_upsample_then_convolution_kernel(pd.conv_layers[1].weight))
            weights = (pd.conv_layers[0].weight, pd.conv_layers[0].bias, kernels["k1"], pd.conv_layers[1].weight,
                       pd.conv_layers[1].bias, kernels["k2"], pd.norms[0].weight, pd.norms[0].bias, pd.norms[1].weight,
                       pd.norms[1].bias)
            if kernels.get("warm") != len(image_ids):         # compile every row bucket now, not inside a timed step
                kernels["warm"] = len(image_ids)
                for size in range(ROW_BUCKET, len(image_ids) + 1, ROW_BUCKET):
                    r = torch.arange(size, device=rows.device)
                    pixel_masks_of_rows(f288, f144, enc_all[r], image_ids[r], (m @ Wi)[r % len(m)],
                                        (m @ head.instance_seg_head.bias)[r % len(m)], *weights, eps=pd.norms[0].eps,
                                        groups=pd.norms[0].num_groups)
            masks = pixel_masks_of_rows(f288, f144, enc_all[rows], image_ids[rows], m @ Wi,
                                        m @ head.instance_seg_head.bias, *weights, eps=pd.norms[0].eps,
                                        groups=pd.norms[0].num_groups)
            full = masks.new_full((len(image_ids), kept, *masks.shape[-2:]), -1e4)         # rows without detection
            full[step["rows"]] = masks[:len(step["rows"])]
            return {"pred_masks": full, "semantic_seg": None, "presence_logit": None}
        fast_path = torch.compiler.disable(forward)

        def entry(*args, **kw):
            if self.mode != "original":
                kw.pop("act_ckpt_enable", None)
                return fast_path(*args, **kw)
            return original_forward(*args, **kw)
        detector._run_segmentation_heads = heads
        head.forward = entry

    # ------------------------------------------------------------------ one step
    def step(self, frames, first):
        """SAM 3.1's image model once for S frames x P prompts.

        frames: (S, 1008, 1008, 3) uint8 on the GPU, one frame per stream.
        first: True on the first step of a run (the cached front then makes a full pass and fills its cache; the
            cache of an earlier run is dropped).
        Returns a dict. Rows g = stream * prompt_count + prompt; D = 200 queries (original) or queries_kept (cached):
          scores (G, D) float32          detection scores after SAM 3.1's NMS (suppressed ones near 0)
          boxes (G, D, 4) float32        xyxy in 0..1
          masks (G, D, 288, 288)         mask logits
          propagation_maps               the propagation neck, 3 tensors (S, 256, 288 / 144 / 72, ...)
          propagation_position           the neck's position encoding of the last level (1, 256, 72, 72)
          interactive_maps               the interactive neck, 3 tensors
        The tensors are valid until the next step."""
        detector, P, S = self.detector, self.prompt_count, len(frames)
        if self.front == "original":
            self.mode = "original"
        else:
            self.mode = "full" if first or self.token_share >= 1 else "cached"
            if first:
                self.cache.clear()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            if self.front == "original":                      # as sam3 io_utils.load_resource_as_video_frames
                x = (frames.permute(0, 3, 1, 2).double() / 255).half()
                x = (x - 0.5) / 0.5
            else:
                x = (frames.permute(0, 3, 1, 2).float() / 255 - 0.5) / 0.5
            backbone = detector.backbone.forward_image(x)
            backbone.update(self.text)
            find = FindStage(img_ids=torch.arange(S, device="cuda").repeat_interleave(P),
                             text_ids=torch.arange(P, device="cuda").repeat(S), input_boxes=None, input_boxes_mask=None,
                             input_boxes_label=None, input_points=None, input_points_mask=None)
            out = detector.forward_grounding(backbone_out=backbone, find_input=find,
                                             geometric_prompt=detector._get_dummy_prompt(S * P), find_target=None)
            if self.mode == "original":                       # all 200 queries
                keep = torch.arange(out["pred_logits"].shape[1], device="cuda").expand(S * P, -1)
            else:
                keep = self.step_values["keep_all"]                                      # (S * P, queries_kept)
            logits = out["pred_logits"].gather(1, keep[..., None])
            boxes_xyxy = out["pred_boxes_xyxy"].gather(1, keep[..., None].expand(*keep.shape, 4))
            masks = out["pred_masks"]                                                    # already the kept queries
            kept = nms_masks(pred_probs=logits.squeeze(-1).sigmoid(), pred_masks=masks, prob_threshold=DETECTION_SCORE,
                             iou_threshold=NMS_IOM, nms_use_iom=True)
            logits = logits.clone()
            logits[..., 0] -= 1e4 * (~kept).float()
            if self.mode != "original" and self.policy.get("candidate_refresh"):
                # rows with a detection that SAM 3.1 keeps and that does not start an object: the decision is near
                score = logits[..., 0].sigmoid()
                self.cache["candidate rows"] = ((score >= DETECTION_SCORE) & (score < self.new_object_score)).any(1)
        return dict(scores=logits[..., 0].sigmoid().float(), boxes=boxes_xyxy.float(), masks=masks,
                    propagation_maps=self.necks["propagation"], propagation_position=self.necks["position"],
                    interactive_maps=self.necks["interactive"])
