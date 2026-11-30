#!/usr/bin/env python3
"""Replay a renderer recording on OpenGL and optionally compare it with Metal.

The recording comes from gen_gr_random.py (no retail payload) with display
reads at 2x. It is replayed twice on a hidden OpenGL context; both runs must
replay every op and capture the same frames, so a frame set from one run is a
stable reference for another backend. --depth24 generates a mixed-depth
recording with independently checked scanout pixels. --recording replays
an existing renderer recording. Any extra arguments go to
run_gl_render_thread.py (--cc, --sdl-include, --sdl-library). Exits 77 when
the host has no OpenGL context, like the other GL fixtures.
"""

import argparse
import pathlib
import random
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_gr_random  # noqa: E402


def depth24_recording():
    """Movie uploads, letterboxing, alternating buffers and the 15-bit handoff."""
    rng = random.Random(7)
    out = gen_gr_random.Recording(rng)
    # Zero both mirrors. The first 15-bit frame is explicitly drawn below.
    state = gen_gr_random.state(rng, 2)
    header = gen_gr_random.HEADER.size
    state = state[:header] + bytes(len(state) - header)
    out.data += b"PSXGRR1\0" + struct.pack("<II", 2, len(state)) + state

    def upload(x, y, w, h, pixels):
        out.op("TRANSFER_IN", x, y, w, h)
        out.data += pixels

    def scanout(x, y, w, h, origin, rows, skip, visible, mask=b"\xff" * 64, prefix=None):
        out.op("SCANOUT_RGB888", x, y, w, h, origin, rows, skip, visible)
        out.data += mask
        if prefix is None:
            out.data += bytes(16)
        else:
            x, y, width, data = prefix
            out.data += struct.pack("<4I", x, y, width, len(data) // 2) + data

    def hires(x, y, w, h):
        out.op("RENDER_DISPLAY_HIRES", w * 8, x, y, w, h, w * h * 4)

    out.op("FILL", 32, 0, 480, 240, 0x03E0)
    hires(32, 0, 320, 240)
    out.op("DISPLAY_MODE", 1, 32, 0, 320, 240)
    scanout(32, 0, 320, 240, 0, 0, 0, 320)
    for y in (0, 256, 0):
        out.op("DISPLAY_MODE", 1, 32, y, 320, 240)
        data = b"\x11\x52\xe9" + rng.randbytes(480 * 240 * 2 - 3)
        upload(32, y, 480, 240, data)
        scanout(32, y, 320, 240, 0, 240, 0, 320)
        scanout(32, y, 320, 240, 12, 200, 8, 313, b"\x55" * 64)

    # Peek at the first two words of an in-flight upload before it becomes
    # a renderer transfer. The following frame still uses committed VRAM.
    scanout(32, 0, 320, 240, 0, 240, 0, 320, prefix=(32, 0, 480, b"\x19\x2a\x3b\x4c"))
    scanout(32, 0, 320, 240, 0, 240, 0, 320)

    # This small upload overlaps the old movie band and must survive exit.
    upload(85, 90, 16, 16, struct.pack("<H", 0x7C1F) * (16 * 16))
    scanout(32, 0, 320, 240, 0, 240, 0, 320)
    out.op("DISPLAY_MODE", 0, 32, 0, 320, 240)
    hires(32, 0, 320, 240)
    out.op("FILL", 32, 0, 320, 240, 0x001F)
    hires(32, 0, 320, 240)

    # Physical VRAM rows wrap. Packed pixels past the right edge remain black.
    out.op("DISPLAY_MODE", 1, 1000, 510, 64, 576)
    upload(1000, 510, 24, 4, rng.randbytes(24 * 4 * 2))
    scanout(1000, 510, 64, 576, 280, 4, 1, 60)
    out.op("DISPLAY_MODE", 0, 1000, 510, 64, 576)
    out.op("END", 0)
    return out.data


def verify_depth24_frames(table, frames):
    depths = [int(row.split("\t")[-1]) for row in table.splitlines()[1:]]
    if depths != [15] + [24] * 10 + [15, 15, 24]:
        raise ValueError(f"unexpected replay depths: {depths}")

    def pixel(frame, x, y):
        _, dimensions, _, rgb = (frames / f"frame-{frame:05}.ppm").read_bytes().split(b"\n", 3)
        w, h = map(int, dimensions.split())
        if not (0 <= x < w and 0 <= y < h and len(rgb) == w * h * 3):
            raise ValueError(f"invalid PPM for frame {frame}")
        p = (y * w + x) * 3
        return tuple(rgb[p:p+3])

    for f, x, y, expected in (
        (1, 0, 0, (0, 0, 0)),
        (2, 0, 0, (17, 82, 233)),
        (3, 0, 11, (0, 0, 0)),
        (3, 0, 13, (0, 0, 0)),
        (3, 313, 12, (0, 0, 0)),
        (4, 0, 0, (17, 82, 233)),
        (8, 0, 0, (25, 42, 59)),
        (9, 0, 0, (17, 82, 233)),
        (11, 0, 0, (0, 0, 0)),
        (11, 106, 180, (248, 0, 248)),
        (13, 16, 281, (0, 0, 0)),
    ):
        actual = pixel(f, x, y)
        if actual != expected:
            raise ValueError(f"frame {f} pixel ({x},{y}): {actual} != {expected}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--seed", type=int, default=7)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--depth24", action="store_true", help="use the mixed 15-bit and RGB888 recording")
    source.add_argument("--recording", type=pathlib.Path, help="replay an existing GRR file")
    parser.add_argument("--metal-replay", type=pathlib.Path,
                        help="also compare every frame with this metal_parity_replay executable")
    parser.add_argument("--image-every", type=int, default=0,
                        help="save a PPM every N frames, or zero to keep only hashes")
    args, runner_args = parser.parse_known_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # A seed whose opening scale is 2 keeps the run short and upscaled.
    seed = args.seed
    while random.Random(seed).choice((1, 2, 4)) != 2:
        seed += 1
    recording = args.recording.resolve() if args.recording else out / (
        "depth24.grr" if args.depth24 else f"random-{seed}.grr")
    if not args.recording:
        recording.write_bytes(depth24_recording() if args.depth24 else
                              gen_gr_random.recording(seed, final_displays=8))
    image_every = str(1 if args.depth24 else args.image_every)
    tables = []
    for run in ("a", "b"):
        frames = out / f"frames-{run}"
        frames.mkdir(exist_ok=True)
        r = subprocess.run([sys.executable, str(HERE / "run_gl_render_thread.py"), "--single",
                            "--fixture", str(HERE / "test_gpu_parity_replay.c"),
                            "--output", str(out / "build"), *runner_args,
                            "--probe-args", str(recording), str(frames), image_every if run == "a" else "0"])
        if r.returncode:
            return r.returncode
        tables.append((frames / "frames.tsv").read_text())
    if tables[0] != tables[1] or tables[0].count("\n") < 2:
        print("FAIL the two OpenGL replays captured different frames, or none")
        return 1
    print(f"PASS {tables[0].count(chr(10)) - 1} frames identical across two replays")
    if args.depth24:
        try:
            verify_depth24_frames(tables[0], out / "frames-a")
        except ValueError as e:
            print(f"FAIL {e}")
            return 1
    if args.metal_replay:
        frames = out / "frames-metal"
        frames.mkdir(exist_ok=True)
        r = subprocess.run([str(args.metal_replay.resolve()), str(recording), str(frames), image_every])
        if r.returncode:
            return r.returncode
        expected = tables[0].splitlines()
        actual = (frames / "frames.tsv").read_text().splitlines()
        mismatches = [i for i, (a, b) in enumerate(zip(expected[1:], actual[1:])) if a != b]
        if expected != actual:
            print(f"FAIL OpenGL/Metal frame counts {len(expected)-1}/{len(actual)-1}, "
                  f"different frame indices: {mismatches}")
            return 1
        print(f"PASS {len(expected)-1} frames identical on OpenGL and Metal")
    return 0


if __name__ == "__main__":
    sys.exit(main())
