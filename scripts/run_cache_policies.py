"""Run the same tracker on the same frames with different fronts: SAM 3.1's original front (the reference), or the
cached front with different cache policies. Every stream is ONE continuous segment (a full pass on its first frame
only). One GPU, in this process. One result file per variant; scripts/compare_cache_policies.py compares them.

  CUDA_VISIBLE_DEVICES=<gpu> python scripts/run_cache_policies.py --video <video> --prompts "person,hand" \
      --checkpoint <sam3.1_multiplex.pt> --streams "3000:600,12000:600" --output-folder <folder> \
      --variant "most_changed" --variant "oldest 5;oldest_share=0.05" --variant "no cache;token_share=1.0"

--front original: one run with SAM 3.1's original front, saved as "original front.pt" (no --variant).
--variant "name;knob=value;...": the knobs of CACHE_POLICIES (sam3/cached_image_model.py), and for tests: policy=<a
  name in CACHE_POLICIES>, token_share, trunk_share, encoder_share (1.0 = this part is computed in full on every
  frame).
--record: also save, for every cached step, the change, the age and the chosen tokens of the trunk and of every
  fusion-encoder layer (large: use it with one stream and few frames).
Saved per variant: results[(stream, prompt)][frame] = (ids, scores, packed masks), best_score (frames, streams x
prompts) = the front's best detection score, front_ms and tracker_ms per video frame (mean of the frames from 16
on, with a wait for the GPU after each stage), record.
"""
import argparse
import ast
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--streams", required=True)
    parser.add_argument("--front", default="cached")
    parser.add_argument("--variant", action="append", default=[])
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--runs", type=int, default=1, help="runs per variant; the last one is saved")
    parser.add_argument("--checkpoint")
    parser.add_argument("--output-folder", required=True)
    args = parser.parse_args()
    import numpy as np
    import torch
    from sam3 import batched_tracking_rules
    from sam3.cached_image_model import CACHE_POLICIES
    from sam3.video_masks import GpuRunner, Settings, decode_chunks
    prompts = [p.strip() for p in args.prompts.split(",")]
    streams = [tuple(int(x) for x in stream.split(":")) for stream in args.streams.split(",")]
    steps = streams[0][1]
    frames_of_stream = [list(range(first, first + count)) for first, count in streams]
    if args.front == "original":
        settings = Settings.preset("fast", checkpoint=args.checkpoint, front="original", token_share=1.0)
        variants = [("original front", {})]
    else:
        settings = Settings.preset("fast", checkpoint=args.checkpoint)
        variants = []
        for text in args.variant:
            name, *knobs = text.split(";")
            variants.append((name, {k: ast.literal_eval(v) if k != "policy" else v
                                    for k, v in (knob.split("=", 1) for knob in knobs)}))
    runner = GpuRunner(settings, prompts)
    model = runner.image_model
    rules_step = batched_tracking_rules.BatchedTrackingRules.step
    best_score = []

    def traced_step(self, f, scores, *more):
        if len(best_score) <= f:
            best_score.append(scores.float().amax(1).cpu().numpy())  # guard-ok: small trace for a test
        return rules_step(self, f, scores, *more)

    batched_tracking_rules.BatchedTrackingRules.step = traced_step
    os.makedirs(args.output_folder, exist_ok=True)
    for name, knobs in variants:
        knobs = dict(knobs)
        if args.front != "original":
            share = knobs.pop("token_share", 0.25)
            model.token_share = share
            model.share_of_part = dict(trunk=knobs.pop("trunk_share", share), encoder=knobs.pop("encoder_share", share))
            model.policy = dict(CACHE_POLICIES[knobs.pop("policy")]) if "policy" in knobs else {}
            model.policy.update(knobs)
        for run in range(args.runs):
            best_score.clear()
            model.record = [] if args.record else None
            model.refreshed_rows = []
            results, report = runner.track(decode_chunks(args.video, frames_of_stream, settings.decode_frames), steps,
                                           len(streams), measure_time=True)
        saved = dict(prompts=prompts, streams=streams, name=name, front=args.front,
                     policy=None if args.front == "original" else dict(model.policy),
                     share_of_part=None if args.front == "original" else dict(model.share_of_part),
                     results={key: [(ids.numpy(), scores.numpy(), packed) for ids, scores, packed, _ in frames]
                              for key, frames in results.items()},
                     best_score=np.stack(best_score), front_ms=report["front_ms"], tracker_ms=report["tracker_ms"],
                     stats=dict(report["stats"]), front_ms_largest=report["front_ms_largest"],
                     refreshed_rows=np.array(model.refreshed_rows))
        refreshed = saved["refreshed_rows"] if len(model.refreshed_rows) else np.zeros(1)
        if args.record:
            saved["record"] = [(part, change.half().numpy(), age.short().numpy(), chosen.short().numpy())
                               for part, change, age, chosen in (e for e in model.record if len(e) == 4)]
        torch.save(saved, os.path.join(args.output_folder, name + ".pt"))
        print(f"{name}: rows made new per step: mean {refreshed.mean():.2f}, largest {refreshed.max()} of "
              f"{len(streams) * len(prompts)}; front largest {report['front_ms_largest']:.2f} ms", flush=True)
        print(f"{name}: front {report['front_ms']:.2f} ms, tracker {report['tracker_ms']:.2f} ms per video frame "
              f"({len(streams)} streams x {steps} frames); knobs {saved['policy']}, shares {saved['share_of_part']}",
              flush=True)


if __name__ == "__main__":
    main()
