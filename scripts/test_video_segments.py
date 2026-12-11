"""The 8 x 64-frame test of OPTIMIZED_VIDEO_TRACKING.md through sam3.video_masks, on one GPU.

  CUDA_VISIBLE_DEVICES=<gpu> python scripts/test_video_segments.py --video <video> --prompts "person,hand" \
      --preset fast --checkpoint <sam3.1_multiplex.pt> --save <result.pt> [--set name=value ...]
  python scripts/test_video_segments.py --same <result a.pt> <result b.pt>     (are two saved results equal?)

--set changes one knob of the preset, for example: --set front=original --set token_share=1.0
The saved file has results[(segment, prompt)][frame] = (object ids, scores, packed 288 x 288 masks, shape).
"""
import argparse
import ast
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import torch  # noqa: E402


def same(path_a, path_b):
    """compare two saved results: object ids and masks per (segment, prompt, frame)"""
    a = torch.load(path_a, weights_only=False)["results"]
    b = torch.load(path_b, weights_only=False)["results"]
    assert a.keys() == b.keys(), "the two files have different (segment, prompt) pairs"
    frames = ids_equal = masks_equal = pixels = 0
    for key in a:
        for x, y in zip(a[key], b[key]):
            frames += 1
            if len(x[0]) != len(y[0]) or not bool((torch.as_tensor(x[0]) == torch.as_tensor(y[0])).all()):
                continue
            ids_equal += 1
            different = int(np.unpackbits(np.bitwise_xor(x[2], y[2])).sum())
            pixels += different
            masks_equal += different == 0
    print(f"pair-frames {frames}: object ids equal in {ids_equal}, masks equal in {masks_equal}, "
          f"mask pixels that differ {pixels}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--same", nargs=2)
    parser.add_argument("--video")
    parser.add_argument("--prompts")
    parser.add_argument("--preset", default="fast")
    parser.add_argument("--checkpoint")
    parser.add_argument("--save")
    parser.add_argument("--segments", type=int, default=8)
    parser.add_argument("--frames", type=int, default=64)
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()
    if args.same:
        return same(*args.same)
    from sam3.video_masks import Settings, test_segments
    changes = {}
    for item in args.set:
        name, value = item.split("=", 1)
        try:
            changes[name] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            changes[name] = value
    settings = Settings.preset(args.preset, checkpoint=args.checkpoint, **changes)
    prompts = [p.strip() for p in args.prompts.split(",")]
    print(f"preset {args.preset} {changes}: {args.segments} segments x {args.frames} frames x {len(prompts)} prompts",
          flush=True)
    results, report, starts = test_segments(args.video, prompts, settings, args.segments, args.frames, save=args.save)
    if "front_ms" in report:
        print(f"per video frame, all {len(prompts)} prompts (frames 16-{args.frames - 1}): front "
              f"{report['front_ms']:.1f} ms, tracker with rules and output {report['tracker_ms']:.1f} ms, total "
              f"{report['front_ms'] + report['tracker_ms']:.1f} ms", flush=True)
        print(f"tracker ms per video frame, every step: {report['tracker_ms_of_step']}", flush=True)
    else:
        print(f"per video frame, all {len(prompts)} prompts: {report['total_ms']:.1f} ms", flush=True)
    for name in ("stats", "stage_ms", "tiles_computed", "tiles_in_all", "buckets_in_use"):
        if name in report:
            print(f"{name}: {report[name]}", flush=True)
    if args.save:
        print("saved", args.save, flush=True)


if __name__ == "__main__":
    main()
