"""Compare joined segments with ONE continuous segment over the same frames (the same front and tracker, no
borders). Input: the file of scripts/save_segment_runs.py. No GPU.

  python scripts/compare_join_with_continuous_run.py <runs.pt> [--by-prompt] [--other-reference <trace.pt>]

Per run and join:
  missed       object-frames of the continuous run with no joined object at IoU > 0.5 (same prompt, same frame)
  extra        joined object-frames with no object of the continuous run at IoU > 0.5
  id switches  objects of the continuous run that map to 2 or more joined ids (IoU > 0.5 on a frame)
  merged ids   joined ids that map to 2 or more objects of the continuous run
  starts / ends at borders   joined ids with their first frame on the first frame after a border / their last frame
               on the last frame before it; "(reference: n)" = the same count in the continuous run at these frames
"""
import argparse

import numpy as np
import torch

from sam3.video_masks import join_segments, unpack_masks

WIDTH = 288


def iou_of(a_packed, b_packed):
    a = unpack_masks(a_packed, WIDTH).reshape(len(a_packed), -1).astype(np.float32)
    b = unpack_masks(b_packed, WIDTH).reshape(len(b_packed), -1).astype(np.float32)
    shared = a @ b.T
    return shared / np.maximum(a.sum(1)[:, None] + b.sum(1)[None] - shared, 1)


def first_and_last(frames, prompt_count):
    """{(prompt, id): [first frame place, last frame place]}"""
    seen = {}
    for place, per_prompt in enumerate(frames):
        for p in range(prompt_count):
            for x in per_prompt[p][0]:
                seen.setdefault((p, int(x)), [place, place])[1] = place
    return seen


def compare(reference, joined, prompt_count, border_places):
    """reference, joined: frames[frame place][prompt] = (ids, scores, packed masks)"""
    missed = extra = object_frames = joined_frames = 0
    of_reference, of_joined = {}, {}
    by_prompt = np.zeros((prompt_count, 2), np.int64)
    for place in range(len(reference)):
        for p in range(prompt_count):
            a_ids, _, a_packed = reference[place][p]
            b_ids, _, b_packed = joined[place][p]
            object_frames += len(a_ids)
            joined_frames += len(b_ids)
            if len(a_ids) and len(b_ids):
                iou = iou_of(a_packed, b_packed)
                miss, more = int((iou.max(1) <= 0.5).sum()), int((iou.max(0) <= 0.5).sum())
                for x, y in zip(*np.nonzero(iou > 0.5)):
                    of_reference.setdefault((p, int(a_ids[x])), set()).add(int(b_ids[y]))
                    of_joined.setdefault((p, int(b_ids[y])), set()).add(int(a_ids[x]))
            else:
                miss, more = len(a_ids), len(b_ids)
            missed += miss
            extra += more
            by_prompt[p] += (miss, more)
    spans = first_and_last(joined, prompt_count)
    reference_spans = first_and_last(reference, prompt_count)
    return dict(object_frames=object_frames, joined_frames=joined_frames, missed=missed, extra=extra,
                id_switches=sum(len(ids) > 1 for ids in of_reference.values()),
                merged_ids=sum(len(ids) > 1 for ids in of_joined.values()),
                starts=sum(first in border_places for first, _ in spans.values()),
                ends=sum(last + 1 in border_places for _, last in spans.values()),
                reference_starts=sum(first in border_places for first, _ in reference_spans.values()),
                reference_ends=sum(last + 1 in border_places for _, last in reference_spans.values()),
                by_prompt=by_prompt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs")
    parser.add_argument("--by-prompt", action="store_true")
    parser.add_argument("--other-reference", help="a file of scripts/trace_segment_start.py whose last group is one "
                        "stream over the same frames (for example the same tracker on the original front)")
    args = parser.parse_args()
    saved = torch.load(args.runs, weights_only=False)
    prompts, runs = saved["prompts"], saved["runs"]
    P = len(prompts)
    if args.other_reference:             # the last group of a trace file: one stream over the same frames
        trace = torch.load(args.other_reference, weights_only=False)
        assert trace["prompts"] == prompts and trace["groups"][-1] == [(saved["frames"][0], len(saved["frames"]))]
        reference = [[trace["results"][-1][(0, p)][place] for p in range(P)] for place in range(len(saved["frames"]))]
        print(f"reference: the continuous stream of {args.other_reference}", flush=True)
    else:
        reference = [[runs["continuous"]["segment_results"][0][p][place] for p in range(P)]
                     for place in range(len(saved["frames"]))]
    joins = {"every later object without a partner starts a new id": dict(new_ids_not_on="all"),
             "a later object without a partner that is on the last shared frame is dropped":
             dict(new_ids_not_on="last_shared_frame"),
             "a later object without a partner that is on any shared frame is dropped":
             dict(new_ids_not_on="shared_frames")}
    for name, run in runs.items():
        starts, steps = run["segment_starts"], run["segment_frames"]
        border_places = {starts[i - 1] + steps for i in range(1, len(starts))}
        for join_name, options in (joins.items() if len(starts) > 1 else [("", {})]):
            joined, _ = join_segments(run["segment_results"], starts, steps, P, WIDTH, **options)
            r = compare(reference, joined, P, border_places)
            print(f"\n{name}; {join_name}\n  segments {len(starts)} x {steps} frames, frames tracked "
                  f"{len(starts) * steps} for {len(reference)} video frames (+{len(starts) * steps - len(reference)})"
                  f"\n  object-frames: reference {r['object_frames']}, this run {r['joined_frames']}; missed "
                  f"{r['missed']} ({100 * r['missed'] / r['object_frames']:.2f} %), extra {r['extra']}; id switches "
                  f"{r['id_switches']}, merged ids {r['merged_ids']}; ids that start at borders {r['starts']} "
                  f"(reference: {r['reference_starts']}), ids that end at borders {r['ends']} (reference: "
                  f"{r['reference_ends']})", flush=True)
            if args.by_prompt:
                print("  missed / extra by prompt: " + ", ".join(
                    f"{prompts[p]} {m}/{e}" for p, (m, e) in enumerate(r["by_prompt"]) if m or e), flush=True)


if __name__ == "__main__":
    main()
