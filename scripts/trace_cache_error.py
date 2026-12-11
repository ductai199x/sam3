"""Measure the error of the cached front against a full pass on the SAME frame, per token. One stream, front only
(no tracker). On every frame: one cached step (the stream's running cache), then one full pass of the same frame
with a separate cache; the running cache is not changed by the full pass.

  CUDA_VISIBLE_DEVICES=<gpu> python scripts/trace_cache_error.py --video <video> --prompts "person,hand" \
      --checkpoint <sam3.1_multiplex.pt> --first-frame 3000 --frames 300 --output <trace.pt>

Saved per frame place f >= 1 (arrays over the 5,184 tokens, or the 324 token blocks of the trunk's choice):
  trunk_error (5184)        |cached - full| / |full| of the trunk output
  encoder_error (6, 5184)   the same for the output of each fusion-encoder layer, largest of the prompts
  trunk_change, trunk_age, trunk_chosen (324 / 324 / blocks)      the policy's inputs before the step, its choice
  encoder_change, encoder_age (6, 5184), encoder_chosen (6, n)    the same per encoder layer
  score_cached, score_full (prompts)    the best detection score of each prompt
  detections (prompts, queries, 3)      per detection of the full pass: its score, the best mask IoU with a
                            detection of the cached front (score > 0.05), the score of that detection
  drift (prompts), refreshed_rows       policy presence refresh: the drift of each prompt row, rows made new
  presence_cached, presence_full (prompts)   SAM 3's presence score of each prompt (the detection score is the
                            query score times this)
"""
import argparse
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--first-frame", type=int, default=3000)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--checkpoint")
    parser.add_argument("--knobs", default="", help="knobs of the cache policy, name=value;name=value")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    import numpy as np
    import torch
    from sam3.video_masks import GpuRunner, Settings, decode_chunks
    settings = Settings.preset("fast", checkpoint=args.checkpoint)
    prompts = [p.strip() for p in args.prompts.split(",")]
    P = len(prompts)
    runner = GpuRunner(settings, prompts)
    model = runner.image_model
    cache = model.cache
    import ast
    model.policy = {k: ast.literal_eval(v) for k, v in (knob.split("=", 1) for knob in args.knobs.split(";") if knob)}
    grounding, last = model.detector.forward_grounding, {}

    def keep_presence(**kw):
        out = grounding(**kw)
        last["presence"] = out["presence_logit_dec"].float().sigmoid().flatten()
        return out

    model.detector.forward_grounding = keep_presence

    def relative_error(cached, full):
        return ((cached.float() - full.float()).norm(dim=-1) / full.float().norm(dim=-1).clamp_min(1e-6))

    rows = []
    f = 0
    for chunk in decode_chunks(args.video, [list(range(args.first_frame, args.first_frame + args.frames))],
                               settings.decode_frames):
        for frames in chunk:
            model.record = []
            found = model.step(frames, first=f == 0)
            if f:
                score_cached, presence_cached = found["scores"].float().amax(1), last["presence"]
                all_cached, masks_cached = found["scores"].float().clone(), (found["masks"] > 0).flatten(2).float()
                trunk_cached = cache["trunk"]["final"].clone()
                layers_cached = [cache[f"layer {n}"]["out"].clone() for n in range(6)]
                record, running = model.record, dict(cache)
                drift = [entry[1].numpy() for entry in record if entry[0] == "drift"]
                refreshed = model.refreshed_rows[-1] if model.refreshed_rows else 0
                model.record = None
                cache.clear()
                share, model.token_share = model.token_share, 1.0          # a full pass with its own cache
                found = model.step(frames, first=False)
                model.token_share = share
                score_full = found["scores"].float().amax(1)
                all_full, masks_full = found["scores"].float(), (found["masks"] > 0).flatten(2).float()
                shared = masks_full @ masks_cached.transpose(1, 2)                       # (rows, full, cached)
                iou = shared / (masks_full.sum(2)[:, :, None] + masks_cached.sum(2)[:, None] - shared).clamp_min(1)
                iou = iou * (all_cached > 0.05)[:, None]
                best_iou, best = iou.max(2)
                detections = torch.stack([all_full, best_iou, all_cached.gather(1, best)], 2)
                trunk_error = relative_error(trunk_cached, cache["trunk"]["final"])[0]
                encoder_error = torch.stack([relative_error(layers_cached[n], cache[f"layer {n}"]["out"]).amax(0)
                                             for n in range(6)])
                cache.clear()
                cache.update(running)
                rows.append(dict(
                    drift=drift[0] if drift else None, refreshed_rows=refreshed,
                    detections=detections.half().cpu().numpy(),  # guard-ok: small trace for a test
                    trunk_error=trunk_error.half().cpu().numpy(),  # guard-ok: small trace for a test
                    encoder_error=encoder_error.half().cpu().numpy(),  # guard-ok: small trace for a test
                    score_cached=score_cached.cpu().numpy(),  # guard-ok: small trace for a test
                    score_full=score_full.cpu().numpy(),  # guard-ok: small trace for a test
                    presence_cached=presence_cached.cpu().numpy(),  # guard-ok: small trace for a test
                    presence_full=last["presence"].cpu().numpy(),  # guard-ok: small trace for a test
                    trunk_change=record[0][1][0].half().numpy(), trunk_age=record[0][2][0].short().numpy(),
                    trunk_chosen=record[0][3][0].short().numpy(),
                    encoder_change=np.stack([record[1 + n][1][0].half().numpy() for n in range(6)]),
                    encoder_age=np.stack([record[1 + n][2][0].short().numpy() for n in range(6)]),
                    encoder_chosen=np.stack([record[1 + n][3][0].short().numpy() for n in range(6)])))
            f += 1
    torch.save(dict(prompts=prompts, first_frame=args.first_frame, rows=rows), args.output)
    print(f"saved {len(rows)} frames to {args.output}", flush=True)


if __name__ == "__main__":
    main()
