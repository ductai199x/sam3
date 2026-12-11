"""Trace what the front finds and what the tracking rules hold on every frame, for streams that start at
different frames of the same video. Use: why does a segment that starts later have objects that the running
segment does not have? One GPU, in this process.

  CUDA_VISIBLE_DEVICES=<gpu> python scripts/trace_segment_start.py --video <video> --prompts "person,hand" \
      --groups "3142:87,3213:87;3000:300" --checkpoint <sam3.1_multiplex.pt> --output <trace.pt>

--groups: groups of streams, one tracking run per group (";" between groups); a stream is "first frame:frames"
("," between streams; all streams of a group have the same number of frames).
Saved: trace[group][frame of the stream] = dict of arrays per (stream, prompt) pair: best_score (the best
detection score of the front), above_new (detections with score >= SAM 3.1's new-object threshold), kept
(detections above SAM 3.1's detection threshold), count (objects in the table), ids, confirmed, first_frame.
"""
import argparse
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--groups", required=True)
    parser.add_argument("--preset", default="fast")
    parser.add_argument("--checkpoint")
    parser.add_argument("--output", required=True)
    parser.add_argument("--set", action="append", default=[], help="one knob of the preset, name=value")
    args = parser.parse_args()
    import ast
    import torch
    from sam3 import batched_tracking_rules
    from sam3.video_masks import GpuRunner, Settings, decode_chunks
    changes = {}
    for item in args.set:
        name, value = item.split("=", 1)
        try:
            changes[name] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            changes[name] = value
    settings = Settings.preset(args.preset, checkpoint=args.checkpoint, **changes)
    prompts = [p.strip() for p in args.prompts.split(",")]
    runner = GpuRunner(settings, prompts)
    rules_step = batched_tracking_rules.BatchedTrackingRules.step
    trace = {}

    def traced_step(self, f, scores, boxes, masks, *more):
        answer = rules_step(self, f, scores, boxes, masks, *more)
        trace[f] = dict(best_score=scores.float().amax(1).cpu().numpy(),  # guard-ok: small trace for a test
                        above_new=(scores >= self.new_score).sum(1).cpu().numpy(),  # guard-ok: small trace for a test
                        kept=(scores > self.detection_score).sum(1).cpu().numpy(),  # guard-ok: small trace for a test
                        count=self.count.copy(), ids=self.object_id.copy(),
                        confirmed=self.confirmed.cpu().numpy(),  # guard-ok: small trace for a test
                        first_frame=self.first_frame.cpu().numpy(),  # guard-ok: small trace for a test
                        stats=dict(self.stats))
        return answer

    batched_tracking_rules.BatchedTrackingRules.step = traced_step
    saved = dict(prompts=prompts, groups=[], trace=[], results=[])
    for group in args.groups.split(";"):
        streams = [tuple(int(x) for x in stream.split(":")) for stream in group.split(",")]
        steps = streams[0][1]
        frames_of_stream = [list(range(first, first + count)) for first, count in streams]
        trace = {}
        results, report = runner.track(decode_chunks(args.video, frames_of_stream, settings.decode_frames), steps,
                                       len(streams))
        saved["groups"].append(streams)
        saved["trace"].append(trace)
        saved["results"].append({key: [(ids.numpy(), scores.numpy(), packed) for ids, scores, packed, _ in frames]
                                 for key, frames in results.items()})
        print(f"group {streams}: {report['stats']}", flush=True)
        torch.save(saved, args.output)


if __name__ == "__main__":
    main()
