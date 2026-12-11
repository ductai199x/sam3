"""A short test of sam3.video_masks.VideoMasks on more than one GPU: the throughput and the joins at the segment
borders.

  python scripts/test_video_masks_on_gpus.py --video <video> --prompts "person,hand" --gpus 0,3 \
      --streams-per-gpu 2 --first-frame 3000 --frames 300 --preset fast --checkpoint <sam3.1_multiplex.pt> \
      [--runs 2] [--stage-times] [--output <result.pt>] [--mask-size video] [--mask-format polygons]

The first run includes compiling (cached front). A second run on the same workers shows the steady throughput.
--stage-times: one more run in which the workers time the decode, the front and the tracker (they wait for the
GPU after each one, so this run is a little slower than the runs before it).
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
    parser.add_argument("--stage-times", action="store_true")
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
    print(f"workers ready, model load seconds per GPU: {masks.load_seconds}; the GPU each worker is on: "
          f"{masks.gpu_uuid}", flush=True)
    frames = range(args.first_frame, args.first_frame + args.frames)
    runs = args.runs + args.stage_times
    for run in range(runs):
        timed = args.stage_times and run == runs - 1
        result = masks.run(args.video, frames=frames, output=args.output if run == runs - 1 else None,
                           stage_times=timed)
        objects = len({(prompt, object_id) for _, prompt, object_id in result["masks"]})
        steps, stages = result["segment_frames"], result["stage_seconds"]
        in_all = sum(stages.values())
        print(f"run {run + 1}{' (with stage times)' if timed else ''}: {len(result['frames'])} frames x "
              f"{len(prompts)} prompts on GPUs {gpus}: {len(result['segment_starts'])} segments of {steps} frames "
              f"(first frame places {result['segment_starts']}), {result['seconds']:.1f} s, "
              f"{result['frames_per_second']:.1f} video frames per second; with join, result tables and write "
              f"{in_all:.1f} s, {len(result['frames']) / in_all:.1f} video frames per second; masks "
              f"{len(result['masks'])}, objects (prompt, id) {objects}, mask size {result['mask_size']}", flush=True)
        print("  stage seconds of the main process: " + ", ".join(f"{name} {seconds:.2f}" for name, seconds in
                                                                  stages.items()), flush=True)
        streams_of = {gpu: 0 for gpu in gpus}
        per_gpu = -(-len(result["segment_starts"]) // len(gpus))
        for i in range(len(result["segment_starts"])):
            streams_of[gpus[i // per_gpu]] += 1
        for gpu, report in result["reports"].items():
            tracked = streams_of[gpu] * steps
            line = (f"  GPU {gpu}: {streams_of[gpu]} streams, {tracked} frames tracked in {report['seconds']:.1f} s "
                    f"= {tracked / report['seconds']:.1f} frames per second")
            if "decode_seconds" in report:
                other = report["seconds"] - report["decode_seconds"] - report["front_seconds"] - report["tracker_seconds"]
                line += (f"; decode {report['decode_seconds']:.1f} s, front {report['front_seconds']:.1f} s, tracker "
                         f"with rules and output masks {report['tracker_seconds']:.1f} s, other {other:.1f} s")
            print(line + f"; {report['stats']}", flush=True)
        for border in result["borders"]:
            print(f"  border after frame place {border['frame_place']}: objects on that frame "
                  f"{border['earlier_objects']} (earlier segment) / {border['later_objects']} (later segment), "
                  f"ids that end {border['ids_ended']}, ids that start {border['ids_started']}", flush=True)
    masks.close()


if __name__ == "__main__":
    main()
