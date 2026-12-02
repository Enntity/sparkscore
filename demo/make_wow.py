# SPDX-License-Identifier: AGPL-3.0-only
"""Assemble the SparkScore Glitter release WOW video and updated README GIFs.

    python3 demo/make_wow.py

Requires fresh live Glitter clips in demo/out/:
  inbox.mp4, guard.mp4, typing.mp4, claims.mp4, packs.mp4,
  take-antfarm.mp4, take-village-charter.mp4, take-hn.mp4,
  take-firehose.mp4, take-watch.mp4

Outputs:
  demo/out/sparkscore-glitter-wow.mp4        (1920x1080, 30 fps, CRF 18 master)
  demo/out/sparkscore-glitter-wow-share.mp4  (1280x720, 30 fps, web/Discord <20 MB)
  docs/assets/demo-inbox.gif                 (960x540, 12 fps, <4.5 MB)
  docs/assets/demo-claims.gif                (960x540, 10 fps, <4.5 MB)
  docs/assets/demo-firehose.gif              (960x540, 8 fps, <4.5 MB)
  docs/assets/demo-watch.gif                 (960x540, 8 fps, <4.5 MB)
"""
import asyncio
import os
import pathlib
import shutil
import subprocess
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out"
ASSETS = ROOT / "docs" / "assets"
FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
FFPROBE = FFMPEG.replace("ffmpeg", "ffprobe")
FPS = 30
ENCODE = [
    "-c:v", "libx264", "-profile:v", "high", "-preset", "medium", "-crf", "18",
    "-pix_fmt", "yuv420p", "-color_range", "tv", "-colorspace", "bt709",
    "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart",
]


def probe(path):
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


async def render_cards(tmp: pathlib.Path):
    from playwright.async_api import async_playwright

    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        for name in ("intro", "act-worlds", "act-vision", "outro", "quad"):
            await page.goto(f"{(HERE / 'wow_cards.html').as_uri()}?card={name}")
            await page.wait_for_selector("body[data-ready]")
            await page.screenshot(path=str(tmp / f"card-{name}.png"), omit_background=(name == "quad"))
        await browser.close()


def make_still_clip(png: pathlib.Path, dur: float, out_mp4: pathlib.Path, fade_in=0.35, fade_out=0.35):
    vf = [
        f"fps={FPS}",
        "scale=1920:1080:in_range=pc:out_range=tv",
        f"fade=t=in:st=0:d={fade_in:.2f}",
        f"fade=t=out:st={max(0, dur - fade_out):.2f}:d={fade_out:.2f}",
        "format=yuv420p",
    ]
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-loop", "1", "-t", f"{dur:.2f}", "-i", str(png),
         "-vf", ",".join(vf), "-r", str(FPS), *ENCODE, str(out_mp4)],
        check=True,
    )


def cut_segment(src: pathlib.Path, start: float, dur: float, out_mp4: pathlib.Path, fade=0.28):
    total = probe(src)
    start = max(0.0, min(start, max(0.0, total - 1.0)))
    dur = min(dur, total - start)
    vf = [
        f"trim=start={start:.3f}:duration={dur:.3f}",
        "setpts=PTS-STARTPTS",
        "scale=1920:1080",
        f"fade=t=in:st=0:d={fade:.2f}",
        f"fade=t=out:st={max(0, dur - fade):.2f}:d={fade:.2f}",
        "format=yuv420p",
    ]
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-i", str(src),
         "-vf", ",".join(vf), "-r", str(FPS), *ENCODE, str(out_mp4)],
        check=True,
    )


def make_quad_finale(sources, quad_png: pathlib.Path, dur: float, out_mp4: pathlib.Path):
    """Build a synchronized 2x2 quad-screen showcase with glowing border overlay."""
    inputs = []
    filters = []
    for i, (src, start) in enumerate(sources):
        total = probe(src)
        st = max(0.0, min(start, max(0.0, total - dur - 0.5)))
        inputs += ["-ss", f"{st:.2f}", "-t", f"{dur:.2f}", "-i", str(src)]
        filters.append(f"[{i}:v]scale=960:540,fps={FPS},setpts=PTS-STARTPTS[q{i}]")
    inputs += ["-loop", "1", "-t", f"{dur:.2f}", "-i", str(quad_png)]
    filters.append("[q0][q1]hstack=inputs=2[top]")
    filters.append("[q2][q3]hstack=inputs=2[bot]")
    filters.append("[top][bot]vstack=inputs=2[grid]")
    filters.append(
        f"[grid][4:v]overlay=0:0:shortest=1,"
        f"fade=t=in:st=0:d=0.35,fade=t=out:st={max(0, dur - 0.45):.2f}:d=0.45,format=yuv420p[out]"
    )
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", *inputs, "-filter_complex", ";".join(filters),
         "-map", "[out]", "-r", str(FPS), *ENCODE, str(out_mp4)],
        check=True,
    )


def make_gif(src: pathlib.Path, start: float, dur: float, fps: int, out_gif: pathlib.Path, width: int = 900, colors: int = 128):
    total = probe(src)
    st = max(0.0, min(start, max(0.0, total - dur - 0.2)))
    d = min(dur, total - st)
    vf = (
        f"fps={fps},scale={width}:-1:flags=lanczos,split[s0][s1];"
        f"[s0]palettegen=max_colors={colors}:stats_mode=diff[p];"
        f"[s1][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle"
    )
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-ss", f"{st:.2f}", "-t", f"{d:.2f}", "-i", str(src),
         "-vf", vf, str(out_gif)],
        check=True,
    )
    print(f"GIF {out_gif.name}: {out_gif.stat().st_size / 1e6:.2f} MB ({d:.1f}s @ {fps} fps)")


def main():
    with tempfile.TemporaryDirectory(prefix="sparkscore-wow-") as td:
        tmp = pathlib.Path(td)
        asyncio.run(render_cards(tmp))

        segs = []
        def add_card(name, dur):
            p = tmp / f"seg-{len(segs):02d}-{name}.mp4"
            make_still_clip(tmp / f"card-{name}.png", dur, p)
            segs.append(p)

        def add_cut(clip_name, start, dur):
            src = OUT / clip_name
            if not src.exists():
                raise FileNotFoundError(f"Missing live clip: {src}")
            p = tmp / f"seg-{len(segs):02d}-{clip_name}"
            cut_segment(src, start, dur, p)
            segs.append(p)

        # Pick dynamic action offsets inside each live Glitter recording
        d_packs = probe(OUT / "packs.mp4")
        d_fire = probe(OUT / "take-firehose.mp4")
        d_watch = probe(OUT / "take-watch.mp4")
        d_ant = probe(OUT / "take-antfarm.mp4")
        d_vil = probe(OUT / "take-village-charter.mp4")
        d_hn = probe(OUT / "take-hn.mp4")
        d_claims = probe(OUT / "claims.mp4")
        d_typing = probe(OUT / "typing.mp4")
        d_guard = probe(OUT / "guard.mp4")

        # 1. Intro card
        add_card("intro", 4.2)

        # 2. Core single-pass decisions: Inbox -> Guardrail -> Typing -> Claims (12q) -> Packs (12K)
        add_cut("inbox.mp4", 1.2, 6.8)
        add_cut("guard.mp4", max(1.0, d_guard * 0.28), 7.5)
        add_cut("typing.mp4", max(2.0, d_typing * 0.32), 7.2)
        add_cut("claims.mp4", max(1.0, d_claims - 13.5), 7.8)
        add_cut("packs.mp4", max(1.0, d_packs - 16.5), 9.5)

        # 3. Autonomous Worlds & Live Feeds
        add_card("act-worlds", 2.2)
        add_cut("take-antfarm.mp4", min(8.0, d_ant * 0.3), 7.5)
        add_cut("take-village-charter.mp4", min(d_vil * 0.55, max(0.0, d_vil - 20.0)), 8.5)
        add_cut("take-hn.mp4", min(14.0, d_hn * 0.25), 7.2)

        # 4. Native Vision: Photo Firehose & Watching a Film Live
        add_card("act-vision", 2.2)
        # Show the 125-photo re-sort in 2.1 s (right after first full-speed pass!)
        add_cut("take-firehose.mp4", max(20.0, d_fire * 0.42), 9.5)
        # Show Tears of Steel action/battle scene at 4.6 fps
        add_cut("take-watch.mp4", max(18.0, d_watch * 0.62), 8.5)

        # 5. Quad-screen climax: all 4 worlds/modalities running simultaneously
        quad_mp4 = tmp / f"seg-{len(segs):02d}-quad.mp4"
        make_quad_finale(
            [
                (OUT / "take-antfarm.mp4", min(14.5, d_ant * 0.5)),
                (OUT / "take-village-charter.mp4", min(d_vil * 0.68, max(0.0, d_vil - 16.0))),
                (OUT / "take-firehose.mp4", max(10.0, d_fire * 0.78)),
                (OUT / "take-watch.mp4", max(10.0, d_watch * 0.72)),
            ],
            tmp / "card-quad.png",
            8.5,
            quad_mp4,
        )
        segs.append(quad_mp4)

        # 6. Outro Release Scorecard
        add_card("outro", 5.5)

        # Concat all segments seamlessly
        lst = tmp / "concat.txt"
        with open(lst, "w") as f:
            for s in segs:
                f.write(f"file '{s}'\n")
        master = OUT / "sparkscore-glitter-wow.mp4"
        subprocess.run(
            [FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
             "-c", "copy", "-movflags", "+faststart", str(master)],
            check=True,
        )
        print(f"WOW master: {master} ({probe(master):.1f}s, {master.stat().st_size / 1e6:.1f} MB)")

        # Web / Discord shareable cut (1280x720, crisp CRF 23, faststart)
        share = OUT / "sparkscore-glitter-wow-share.mp4"
        subprocess.run(
            [FFMPEG, "-y", "-loglevel", "error", "-i", str(master),
             "-vf", "scale=1280:720:flags=lanczos", "-c:v", "libx264", "-profile:v", "high",
             "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
             str(share)],
            check=True,
        )
        print(f"WOW share : {share} ({probe(share):.1f}s, {share.stat().st_size / 1e6:.1f} MB)")

        # Regenerate the 4 README animated GIFs from the fresh live Glitter clips (each <= 4.5 MB for fast GitHub load)
        make_gif(OUT / "inbox.mp4", 1.0, 5.5, 10, ASSETS / "demo-inbox.gif", width=880, colors=128)
        make_gif(OUT / "claims.mp4", max(1.0, d_claims - 12.0), 4.8, 9, ASSETS / "demo-claims.gif", width=880, colors=128)
        make_gif(OUT / "take-firehose.mp4", max(20.0, d_fire * 0.44), 8.5, 8, ASSETS / "demo-firehose.gif", width=880, colors=128)
        make_gif(OUT / "take-watch.mp4", max(18.0, d_watch * 0.65), 6.5, 7, ASSETS / "demo-watch.gif", width=880, colors=128)


if __name__ == "__main__":
    main()
