"""Compare the runs of scripts/run_cache_policies.py with the reference run of the same folder (the same tracker
on SAM 3.1's original front, the same frames). No GPU.

  python scripts/compare_cache_policies.py <folder> [--reference "original front"] [--frames 300] [--by-prompt]

Per variant and stream (one stream = one continuous window of the video):
  missed       object-frames of the reference with no object of the variant at IoU > 0.5 (same prompt, same frame)
  extra        object-frames of the variant with no object of the reference at IoU > 0.5
  late objects objects of the reference that start on frame place 16 or later and are there on 8 frames or more.
               delay = frames from the object's first frame to the first frame on which the variant has an object
               at IoU > 0.5 with it. "never" = no such frame while the reference has the object.
--frames: compare only the first this many frames of every stream.
"""
import argparse
import glob
import os

import numpy as np
import torch

from sam3.video_masks import unpack_masks

WIDTH = 288
LATE_FROM, LATE_FRAMES = 16, 8


def iou_of(a_packed, b_packed):
    a = unpack_masks(a_packed, WIDTH).reshape(len(a_packed), -1).astype(np.float32)
    b = unpack_masks(b_packed, WIDTH).reshape(len(b_packed), -1).astype(np.float32)
    shared = a @ b.T
    return shared / np.maximum(a.sum(1)[:, None] + b.sum(1)[None] - shared, 1)


def compare_stream(reference, variant, stream, prompt_count, frames):
    missed = extra = object_frames = 0
    by_prompt = np.zeros((prompt_count, 3), np.int64)
    seen, matched = {}, {}                       # (prompt, id) -> [first frame, frames]; -> first matched frame
    for p in range(prompt_count):
        for f in range(frames):
            a_ids, _, a_packed = reference[(stream, p)][f]
            b_ids, _, b_packed = variant[(stream, p)][f]
            if len(a_ids) and len(b_ids):
                iou = iou_of(a_packed, b_packed)
                found = iou.max(1) > 0.5
                miss, more = int((~found).sum()), int((iou.max(0) <= 0.5).sum())
            else:
                found = np.zeros(len(a_ids), bool)
                miss, more = len(a_ids), len(b_ids)
            for x, there in zip(a_ids, found):
                seen.setdefault((p, int(x)), [f, 0])[1] += 1
                if there:
                    matched.setdefault((p, int(x)), f)
            by_prompt[p] += (miss, more, len(a_ids))
    late = {key: (first, matched.get(key)) for key, (first, count) in seen.items()
            if first >= LATE_FROM and count >= LATE_FRAMES}
    return dict(object_frames=int(by_prompt[:, 2].sum()), missed=int(by_prompt[:, 0].sum()),
                extra=int(by_prompt[:, 1].sum()), by_prompt=by_prompt, late=late)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--reference", default="original front")
    parser.add_argument("--frames", type=int)
    parser.add_argument("--by-prompt", action="store_true")
    parser.add_argument("--only", action="append", help="compare only the variant with this name (may repeat)")
    parser.add_argument("--late-objects", action="store_true", help="print every late object and its delay")
    args = parser.parse_args()
    reference = torch.load(os.path.join(args.folder, args.reference + ".pt"), weights_only=False)
    prompts, streams = reference["prompts"], reference["streams"]
    P = len(prompts)
    frames = args.frames or streams[0][1]
    print(f"reference: {args.reference} (front {reference['front_ms']:.1f} ms per video frame); streams {streams}; "
          f"frames compared per stream: {frames}; {P} prompts")
    for path in sorted(glob.glob(os.path.join(args.folder, "*.pt")), key=os.path.getmtime):
        if args.only and os.path.basename(path)[:-3] not in args.only:
            continue
        run = torch.load(path, weights_only=False)
        if run["name"] == args.reference:
            continue
        assert run["streams"] == streams and run["prompts"] == prompts
        parts = [compare_stream(reference["results"], run["results"], s, P, frames) for s in range(len(streams))]
        total = sum(r["object_frames"] for r in parts)
        missed, extra = sum(r["missed"] for r in parts), sum(r["extra"] for r in parts)
        delays = [None if got is None else got - first for r in parts for first, got in r["late"].values()]
        found = np.array([d for d in delays if d is not None])
        print(f"\n{run['name']}: front {run['front_ms']:.2f} ms, tracker {run['tracker_ms']:.2f} ms per video frame"
              f"\n  all streams: missed {missed} of {total} ({100 * missed / total:.2f} %), extra {extra}; late "
              f"objects {len(delays)}: delay mean {found.mean() if len(found) else 0:.1f}, median "
              f"{np.median(found) if len(found) else 0:.0f}, largest {found.max() if len(found) else 0}, more than "
              f"5 frames {int((found > 5).sum())}, never {len(delays) - len(found)}")
        for s, r in enumerate(parts):
            d = [None if got is None else got - first for first, got in r["late"].values()]
            f = np.array([x for x in d if x is not None])
            print(f"  frames {streams[s][0]} to {streams[s][0] + frames - 1}: missed {r['missed']} of "
                  f"{r['object_frames']} ({100 * r['missed'] / max(r['object_frames'], 1):.2f} %), extra "
                  f"{r['extra']}; late objects {len(d)}: delay mean {f.mean() if len(f) else 0:.1f}, more than 5 "
                  f"frames {int((f > 5).sum())}, never {len(d) - len(f)}")
            if args.by_prompt:
                print("    missed / extra by prompt: " + ", ".join(
                    f"{prompts[p]} {m}/{e}" for p, (m, e, _) in enumerate(r["by_prompt"]) if m or e))
            if args.late_objects:
                print("    late objects (prompt, first frame place, delay): " + ", ".join(
                    f"{prompts[p]} {first} {'never' if got is None else got - first}"
                    for (p, _), (first, got) in sorted(r["late"].items(), key=lambda item: item[1][0])))


if __name__ == "__main__":
    main()
