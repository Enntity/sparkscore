# SPDX-License-Identifier: AGPL-3.0-only
"""Assemble the SparkScore Glitter release WOW video (3D-only, with soundtrack)
and updated README GIFs.

    python3 demo/make_wow.py
    python3 demo/make_wow.py --skip-gifs

Requires fresh live Glitter clips in demo/out/:
  inbox.mp4, guard.mp4, typing.mp4, claims.mp4, packs.mp4,
  take-village.mp4, take-village-charter.mp4, take-hn.mp4,
  take-firehose.mp4, take-watch.mp4

Audio:
  Uses demo/out/wow-soundtrack.wav (or --music PATH) as the musical bed and
  layers subtle, beat-synced transition SFX (soft swells, crystalline chimes,
  and low-end blooms) aligned to every act card and the quad-screen finale,
  mastered to -15 LUFS stereo AAC 48 kHz. If no music bed is present, falls
  back to a synthesized D-minor ambient electronic pulse.

Outputs:
  demo/out/sparkscore-glitter-wow.mp4        (1920x1080, 30 fps, CRF 18, AAC stereo)
  demo/out/sparkscore-glitter-wow-share.mp4  (1280x720, 30 fps, web/Discord, AAC stereo)
  docs/assets/demo-inbox.gif                 (880w, 10 fps, <4.5 MB)
  docs/assets/demo-claims.gif                (880w,  9 fps, <4.5 MB)
  docs/assets/demo-firehose.gif              (880w,  8 fps, <4.5 MB)
  docs/assets/demo-watch.gif                 (880w,  7 fps, <4.5 MB)
"""
import argparse
import asyncio
import math
import pathlib
import shutil
import subprocess
import tempfile
import wave

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out"
ASSETS = ROOT / "docs" / "assets"
FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
FFPROBE = FFMPEG.replace("ffmpeg", "ffprobe")
FPS = 30
SR = 48000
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
        [FFMPEG, "-y", "-loglevel", "error", "-loop", "1", "-t", f"{dur:.3f}", "-i", str(png),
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
        inputs += ["-ss", f"{st:.2f}", "-t", f"{dur:.3f}", "-i", str(src)]
        filters.append(f"[{i}:v]scale=960:540,fps={FPS},setpts=PTS-STARTPTS[q{i}]")
    inputs += ["-loop", "1", "-t", f"{dur:.3f}", "-i", str(quad_png)]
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


def _load_wav_stereo_f32(path: pathlib.Path, target_samples: int, tmp: pathlib.Path) -> np.ndarray:
    """Decode any audio file to 48 kHz stereo float32 via ffmpeg."""
    raw_wav = tmp / "music-48k.wav"
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-i", str(path),
         "-ar", str(SR), "-ac", "2", "-c:a", "pcm_s16le", str(raw_wav)],
        check=True,
    )
    with wave.open(str(raw_wav), "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    arr = pcm.reshape(-1, 2).astype(np.float32) / 32768.0
    if len(arr) >= target_samples:
        return arr[:target_samples].copy()
    out = np.zeros((target_samples, 2), dtype=np.float32)
    out[:len(arr)] = arr
    return out


def _synth_fallback_bed(total_dur: float) -> np.ndarray:
    """Clean D-minor electronic pulse fallback if no external soundtrack WAV exists."""
    n = int(round(total_dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    out = np.zeros((n, 2), dtype=np.float64)
    # Warm pad chords (Dm9 -> Bbmaj7 -> Fmaj7 -> Csus4)
    chords = [
        [146.83, 220.00, 261.63, 329.63],
        [116.54, 174.61, 220.00, 293.66],
        [174.61, 220.00, 261.63, 329.63],
        [130.81, 196.00, 261.63, 293.66],
    ]
    bar = 4.0 * 60.0 / 116.0  # 116 BPM
    for ci, freqs in enumerate(chords):
        mask = ((t // (bar * 2)) % len(chords)) == ci
        for fi, f in enumerate(freqs):
            pan = 0.35 + 0.3 * (fi / max(1, len(freqs) - 1))
            sig = np.sin(2 * math.pi * f * t) * 0.06
            out[mask, 0] += sig[mask] * (1 - pan)
            out[mask, 1] += sig[mask] * pan
    # Crisp 16th-note pulse
    step = 60.0 / 116.0 / 4.0
    arp = [293.66, 349.23, 440.00, 523.25, 440.00, 349.23, 329.63, 440.00]
    phase = (t % step) / step
    env = np.exp(-phase * 7.5)
    idx = (t // step).astype(np.int64) % len(arp)
    freqs_t = np.array(arp)[idx]
    arp_sig = np.sin(2 * math.pi * np.cumsum(freqs_t) / SR) * env * 0.08
    out[:, 0] += arp_sig * 0.65
    out[:, 1] += arp_sig * 0.75
    return out.astype(np.float32)


def _add_sfx(buf: np.ndarray, t_sec: float, sig: np.ndarray):
    i0 = int(round(t_sec * SR))
    if i0 < 0:
        sig = sig[-i0:]
        i0 = 0
    i1 = min(len(buf), i0 + len(sig))
    if i1 > i0:
        buf[i0:i1] += sig[: i1 - i0]


def _make_chime(freqs, dur=1.4, gain=0.07):
    """Glassy stereo bell shimmer in D minor."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    sig = np.zeros((n, 2), dtype=np.float64)
    for k, f in enumerate(freqs):
        attack = np.minimum(1.0, t / 0.018)
        decay = np.exp(-t * (2.6 + 0.45 * k))
        env = attack * decay
        w = (np.sin(2 * math.pi * f * t) + 0.25 * np.sin(2 * math.pi * f * 2.0 * t)) * env
        pan = 0.25 + 0.5 * (k / max(1, len(freqs) - 1))
        sig[:, 0] += w * (1 - pan)
        sig[:, 1] += w * pan
    return (sig * gain).astype(np.float32)


def _make_riser_impact(riser_dur=0.85, impact_dur=1.1, gain=0.11):
    """Smooth filtered air swell leading into a tight warm sub-bloom."""
    rng = np.random.default_rng(20261201)
    n_r = int(round(riser_dur * SR))
    t_r = np.arange(n_r, dtype=np.float64) / SR
    # Smoothly rising tone + airy filtered sheen
    f_sweep = 146.83 * (2.0 ** (1.5 * (t_r / riser_dur) ** 2))
    phase = 2 * math.pi * np.cumsum(f_sweep) / SR
    env_r = (t_r / riser_dur) ** 2.4 * np.sin(math.pi * 0.5 * (t_r / riser_dur))
    noise = rng.standard_normal(n_r)
    # 1-pole high-pass / band-shape via simple running diff & smooth
    air = np.convolve(noise, np.ones(16) / 16.0, mode="same") - np.convolve(noise, np.ones(96) / 96.0, mode="same")
    riser = (0.45 * np.sin(phase) + 0.35 * air) * env_r * gain * 0.65

    n_i = int(round(impact_dur * SR))
    t_i = np.arange(n_i, dtype=np.float64) / SR
    f_sub = 98.0 * np.exp(-t_i * 4.5) + 46.0
    sub = np.sin(2 * math.pi * np.cumsum(f_sub) / SR) * np.exp(-t_i * 3.8) * np.minimum(1.0, t_i / 0.008)
    bloom = (np.sin(2 * math.pi * 293.66 * t_i) * 0.35 + np.sin(2 * math.pi * 440.0 * t_i) * 0.25) * np.exp(-t_i * 3.2)
    impact = (sub * 0.85 + bloom * 0.35) * gain

    total = np.zeros((n_r + n_i, 2), dtype=np.float32)
    total[:n_r, 0] = riser * 0.92
    total[:n_r, 1] = riser * 1.08
    total[n_r:, 0] = impact
    total[n_r:, 1] = impact
    return total


def _make_tick(gain=0.025):
    """Whisper-soft UI transition air tick between clips."""
    n = int(round(0.14 * SR))
    t = np.arange(n, dtype=np.float64) / SR
    env = np.minimum(1.0, t / 0.004) * np.exp(-t * 32.0)
    w = (np.sin(2 * math.pi * 587.33 * t) * 0.6 + np.sin(2 * math.pi * 880.0 * t) * 0.4) * env * gain
    return np.stack([w, w], axis=1).astype(np.float32)


def build_soundtrack(total_dur: float, cues: dict, music_path: pathlib.Path | None, tmp: pathlib.Path) -> pathlib.Path:
    """Layer synced transition SFX onto the musical bed and master to -15 LUFS."""
    n_samples = int(round(total_dur * SR))
    if music_path and music_path.exists():
        bed = _load_wav_stereo_f32(music_path, n_samples, tmp)
    else:
        bed = _synth_fallback_bed(total_dur)

    # Gentle opening fade-in (0.4s) and clean tail fade-out (1.2s)
    fi = min(n_samples, int(0.4 * SR))
    fo = min(n_samples, int(1.2 * SR))
    bed[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
    bed[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]

    # Subtle transition SFX aligned to the edit's exact timestamps
    sfx = np.zeros_like(bed)
    _add_sfx(sfx, 0.05, _make_chime([293.66, 440.00, 587.33, 659.25], dur=2.0, gain=0.065))
    for t_cut in cues.get("cuts", []):
        _add_sfx(sfx, t_cut, _make_tick(gain=0.022))
    for t_act in cues.get("acts", []):
        _add_sfx(sfx, t_act, _make_chime([440.00, 587.33, 880.00], dur=1.4, gain=0.055))
    for t_drop in cues.get("drops", []):
        _add_sfx(sfx, max(0.0, t_drop - 0.85), _make_riser_impact(0.85, 1.15, gain=0.105))
    if "outro" in cues:
        _add_sfx(sfx, cues["outro"], _make_chime([293.66, 349.23, 440.00, 587.33], dur=2.2, gain=0.055))

    mix = np.clip(bed * 0.92 + sfx, -0.98, 0.98)
    raw_mix = tmp / "soundtrack-raw.wav"
    pcm = (mix * 32767.0).astype(np.int16)
    with wave.open(str(raw_mix), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())

    master_wav = tmp / "soundtrack-master.wav"
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-i", str(raw_mix),
         "-af", "loudnorm=I=-15:TP=-1.5:LRA=11", "-ar", str(SR), "-ac", "2", str(master_wav)],
        check=True,
    )
    return master_wav


def make_gif(src: pathlib.Path, start: float, dur: float, fps: int, out_gif: pathlib.Path, width: int = 880, colors: int = 128):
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
    ap = argparse.ArgumentParser(description="Assemble the 3D-only SparkScore Glitter WOW video with audio.")
    ap.add_argument("--music", type=pathlib.Path, default=OUT / "wow-soundtrack.wav",
                    help="Optional stereo instrumental soundtrack WAV/MP3 (default: demo/out/wow-soundtrack.wav)")
    ap.add_argument("--skip-gifs", action="store_true", help="Skip regenerating the 4 README animated GIFs")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="sparkscore-wow-") as td:
        tmp = pathlib.Path(td)
        asyncio.run(render_cards(tmp))

        segs = []
        cursor = 0.0
        cues = {"cuts": [], "acts": [], "drops": []}

        def add_card(name, dur, is_act=False, is_outro=False):
            nonlocal cursor
            p = tmp / f"seg-{len(segs):02d}-{name}.mp4"
            make_still_clip(tmp / f"card-{name}.png", dur, p)
            if is_act:
                cues["acts"].append(cursor)
            if is_outro:
                cues["outro"] = cursor
            segs.append(p)
            cursor += dur

        def add_cut(clip_name, start, dur, is_drop=False):
            nonlocal cursor
            src = OUT / clip_name
            if not src.exists():
                raise FileNotFoundError(f"Missing live clip: {src}")
            p = tmp / f"seg-{len(segs):02d}-{clip_name}"
            cut_segment(src, start, dur, p)
            if is_drop:
                cues["drops"].append(cursor)
            else:
                cues["cuts"].append(cursor)
            segs.append(p)
            cursor += dur

        d_packs = probe(OUT / "packs.mp4")
        d_fire = probe(OUT / "take-firehose.mp4")
        d_watch = probe(OUT / "take-watch.mp4")
        d_vil = probe(OUT / "take-village.mp4")
        d_vilc = probe(OUT / "take-village-charter.mp4")
        d_hn = probe(OUT / "take-hn.mp4")
        d_claims = probe(OUT / "claims.mp4")
        d_typing = probe(OUT / "typing.mp4")
        d_guard = probe(OUT / "guard.mp4")

        # Beat-locked 109.0 s 3D-only timeline (58.0 s drop on 3D Charter, 92.0 s peak on Quad Finale)
        # 1. Intro card (0.0 - 4.6 s)
        add_card("intro", 4.6)

        # 2. Core single-pass decisions (4.6 - 45.6 s)
        add_cut("inbox.mp4", 1.0, 7.4)
        add_cut("guard.mp4", max(1.0, d_guard * 0.28), 7.8)
        add_cut("typing.mp4", max(2.0, d_typing * 0.32), 7.6)
        add_cut("claims.mp4", max(1.0, d_claims - 13.5), 8.2)
        add_cut("packs.mp4", max(1.0, d_packs - 16.5), 10.0)

        # 3. Autonomous 3D Village & Live Feeds (45.6 - 75.0 s)
        add_card("act-worlds", 2.4, is_act=True)
        # 3D Village: "Fire at the mill! Bring buckets!" at 44 ms/decision (48.0 - 58.0 s)
        add_cut("take-village.mp4", min(76.5, max(0.0, d_vil - 12.0)), 10.0)
        # 3D Village + 10.5K Charter of Emberfall live rule edit — lands right on the 58.0 s drop! (58.0 - 67.5 s)
        add_cut("take-village-charter.mp4", min(122.0, max(0.0, d_vilc - 15.0)), 9.5, is_drop=True)
        # Live 24-hour Hacker News at ~23 ms/judgement (67.5 - 75.0 s)
        add_cut("take-hn.mp4", min(14.0, d_hn * 0.25), 7.5)

        # 4. Native ViT Vision: Photo Firehose & Live Film (75.0 - 92.0 s)
        add_card("act-vision", 2.4, is_act=True)
        add_cut("take-firehose.mp4", max(20.0, d_fire * 0.42), 8.1)
        add_cut("take-watch.mp4", max(18.0, d_watch * 0.62), 6.5)

        # 5. Quad-screen climax — lands right on the 92.0 s climax peak! (92.0 - 102.0 s)
        quad_dur = 10.0
        cues["drops"].append(cursor)
        quad_mp4 = tmp / f"seg-{len(segs):02d}-quad.mp4"
        make_quad_finale(
            [
                (OUT / "take-hn.mp4", min(20.0, d_hn * 0.28)),
                (OUT / "take-village-charter.mp4", min(139.0, max(0.0, d_vilc - 14.0))),
                (OUT / "take-firehose.mp4", max(10.0, d_fire * 0.78)),
                (OUT / "take-watch.mp4", max(10.0, d_watch * 0.72)),
            ],
            tmp / "card-quad.png",
            quad_dur,
            quad_mp4,
        )
        segs.append(quad_mp4)
        cursor += quad_dur

        # 6. Outro Release Scorecard — resolves with the final chord (102.0 - 109.0 s)
        add_card("outro", 7.0, is_outro=True)

        # Concat video stream
        lst = tmp / "concat.txt"
        with open(lst, "w") as f:
            for s in segs:
                f.write(f"file '{s}'\n")
        video_only = tmp / "wow-video-only.mp4"
        subprocess.run(
            [FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
             "-c", "copy", str(video_only)],
            check=True,
        )
        total_dur = probe(video_only)

        # Build beat-locked stereo soundtrack + subtle transition SFX
        soundtrack = build_soundtrack(total_dur, cues, args.music, tmp)

        # Mux 1080p master with 48 kHz stereo AAC audio
        master = OUT / "sparkscore-glitter-wow.mp4"
        subprocess.run(
            [FFMPEG, "-y", "-loglevel", "error", "-i", str(video_only), "-i", str(soundtrack),
             "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
             "-c:a", "aac", "-b:a", "192k", "-ar", str(SR), "-ac", "2",
             "-shortest", "-movflags", "+faststart", str(master)],
            check=True,
        )
        print(f"WOW master: {master} ({probe(master):.1f}s, {master.stat().st_size / 1e6:.1f} MB)")

        # Web / Discord shareable cut (1280x720, CRF 23, 128k stereo AAC, faststart)
        share = OUT / "sparkscore-glitter-wow-share.mp4"
        subprocess.run(
            [FFMPEG, "-y", "-loglevel", "error", "-i", str(master),
             "-vf", "scale=1280:720:flags=lanczos", "-c:v", "libx264", "-profile:v", "high",
             "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-b:a", "128k", "-ar", str(SR), "-ac", "2",
             "-movflags", "+faststart", str(share)],
            check=True,
        )
        print(f"WOW share : {share} ({probe(share):.1f}s, {share.stat().st_size / 1e6:.1f} MB)")

        if not args.skip_gifs:
            make_gif(OUT / "inbox.mp4", 1.0, 5.5, 10, ASSETS / "demo-inbox.gif", width=880, colors=128)
            make_gif(OUT / "claims.mp4", max(1.0, d_claims - 12.0), 4.8, 9, ASSETS / "demo-claims.gif", width=880, colors=128)
            make_gif(OUT / "take-firehose.mp4", max(20.0, d_fire * 0.44), 8.5, 8, ASSETS / "demo-firehose.gif", width=880, colors=128)
            make_gif(OUT / "take-watch.mp4", max(18.0, d_watch * 0.65), 6.5, 7, ASSETS / "demo-watch.gif", width=880, colors=128)


if __name__ == "__main__":
    main()
