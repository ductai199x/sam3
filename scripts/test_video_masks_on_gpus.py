"""A short test of sam3.video_masks.VideoMasks on more than one GPU: the throughput and the joins at the segment
borders.

  python scripts/test_video_masks_on_gpus.py --video <video> --prompts "person,hand" --gpus 0,3 \
      --streams-per-gpu 2 --first-frame 3000 --frames 300 --preset fast --checkpoint <sam3.1_multiplex.pt> \
      [--runs 2] [--output <result.pt>] [--mask-size video] [--mask-format polygons]

The first run includes compiling (cached front). A second run on the same workers shows the steady throughput.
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
    parser.add_argument("--preset", default="fast")
    parser.add_argument("--checkpoint")
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--output")
    parser.add_argument("--mask-size", default="288")
    parser.add_argument("--mask-format", default="packed_bits")
    args = parser.parse_args()
    from sam3.video_masks import Settings, VideoMasks
    settings = Settings.preset(args.preset, checkpoint=args.checkpoint, streams_per_gpu=args.streams_per_gpu,
                               mask_size=args.mask_size, mask_format=args.mask_format)
    prompts = [p.strip() for p in args.prompts.split(",")]
    gpus = [int(g) for g in args.gpus.split(",")]
    masks = VideoMasks(settings, gpus, prompts)
    print(f"workers ready, model load seconds per GPU: {masks.load_seconds}", flush=True)
    frames = range(args.first_frame, args.first_frame + args.frames)
    for run in range(args.runs):
        result = masks.run(args.video, frames=frames, output=args.output if run == args.runs - 1 else None)
        objects = len({(prompt, object_id) for _, prompt, object_id in result["masks"]})
        print(f"run {run + 1}: {len(result['frames'])} frames x {len(prompts)} prompts on GPUs {gpus}: "
              f"{len(result['segment_starts'])} segments of {result['segment_frames']} frames (first frame places "
              f"{result['segment_starts']}), {result['seconds']:.1f} s, {result['frames_per_second']:.1f} video "
              f"frames per second; masks {len(result['masks'])}, objects (prompt, id) {objects}, mask size "
              f"{result['mask_size']}", flush=True)
        for gpu, report in result["reports"].items():
            print(f"  GPU {gpu}: {report['seconds']:.1f} s, {report['stats']}", flush=True)
        for border in result["borders"]:
            print(f"  border after frame place {border['frame_place']}: objects on that frame "
                  f"{border['earlier_objects']} (earlier segment) / {border['later_objects']} (later segment), "
                  f"ids that end {border['ids_ended']}, ids that start {border['ids_started']}", flush=True)
    masks.close()


if __name__ == "__main__":
    main()
