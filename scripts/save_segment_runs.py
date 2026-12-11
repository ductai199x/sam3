"""Save the runs for the test of the segment join: ONE continuous segment over the frames (the reference: the same
front and tracker, no borders) and the same frames cut into segments, for each overlap in --overlaps. The segment
results are saved before the join, so scripts/compare_join_with_continuous_run.py tests joins with no GPU.

  python scripts/save_segment_runs.py --video <video> --prompts "person,hand" --gpus 0,3 --streams-per-gpu 2 \
      --first-frame 3000 --frames 300 --overlaps 16,32,48 --checkpoint <sam3.1_multiplex.pt> --output <runs.pt>
"""
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--streams-per-gpu", type=int, default=2)
    parser.add_argument("--first-frame", type=int, default=0)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--overlaps", default="16")
    parser.add_argument("--preset", default="fast")
    parser.add_argument("--checkpoint")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    import torch
    from sam3.video_masks import Settings, VideoMasks
    settings = Settings.preset(args.preset, checkpoint=args.checkpoint, streams_per_gpu=args.streams_per_gpu)
    prompts = [p.strip() for p in args.prompts.split(",")]
    gpus = [int(g) for g in args.gpus.split(",")]
    masks = VideoMasks(settings, gpus, prompts)
    print(f"workers ready, model load seconds per GPU: {masks.load_seconds}", flush=True)
    frames = range(args.first_frame, args.first_frame + args.frames)
    saved = dict(prompts=prompts, frames=list(frames), runs={})

    def run(name, **options):
        result = masks.run(args.video, frames=frames, keep_segments=True, **options)
        saved["runs"][name] = dict(segment_results=result["segment_results"], segment_starts=result["segment_starts"],
                                   segment_frames=result["segment_frames"], seconds=result["seconds"],
                                   reports=result["reports"])
        print(f"{name}: {len(result['segment_starts'])} segments of {result['segment_frames']} frames (first frame "
              f"places {result['segment_starts']}), {result['seconds']:.1f} s", flush=True)
        torch.save(saved, args.output)

    run("continuous", segments=1)
    run("continuous, second run", segments=1)                    # the run-to-run difference of the reference
    for overlap in args.overlaps.split(","):
        run(f"overlap {int(overlap)}", overlap=int(overlap))
    masks.close()


if __name__ == "__main__":
    main()
