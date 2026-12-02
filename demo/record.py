# SPDX-License-Identifier: AGPL-3.0-only
"""Record demo scenes in autoplay to H.264 clips with headless Chromium.

    python3 demo/record.py inbox guard typing claims title:intro title:outro
    python3 demo/record.py --montage
    python3 demo/record.py title:s5 packs title:packs --cut knowledge-packs   # the knowledge-pack feature video
    python3 demo/record.py --take firehose      # firehose.html played by a take (keys, as a presenter would)
    python3 demo/record.py --take watch         # watch.html: the video dashboard through the film's scenes

Needs demo/serve.py running (default http://127.0.0.1:8780) and Python
Playwright. Frames come from a CDP screencast at high JPEG quality and are
re-timed to constant 30 fps by their capture timestamps, then encoded with
ffmpeg (H.264 high, yuv420p, CRF 18, faststart). Clips go to demo/out/.
"""

import argparse
import asyncio
import base64
import json
import os
import shutil
import subprocess
import tempfile
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
FPS = 30
ENCODE = ["-c:v", "libx264", "-profile:v", "high", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-color_range", "tv",
          "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart"]


async def capture(url, frames_dir, tail_ms=700, timeout_s=180, drive=None, ready="window.__ready === true", channel=None):
    """Screencast `url` from `ready` until the page says it is done (autoplay), or until `drive(page)`, a
    take that presses the keys, returns. `channel` "chrome" uses the installed Chrome (H.264 decoded by
    the hardware, which a video page needs to keep its pace while recorded)."""
    from playwright.async_api import async_playwright

    async with async_playwright() as p:
        args = ["--force-color-profile=srgb", "--disable-background-timer-throttling", "--disable-renderer-backgrounding"]
        if channel:
            args.append("--window-size=1920,1080")  # Chrome's headless window, or it screencasts 1920x993
        browser = await p.chromium.launch(channel=channel, args=args)
        page = await browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        cdp = await page.context.new_cdp_session(page)
        frames = []

        def on_frame(params):
            frames.append(params["metadata"]["timestamp"])
            n = len(frames) - 1
            with open(os.path.join(frames_dir, f"{n:06d}.jpg"), "wb") as f:
                f.write(base64.b64decode(params["data"]))
            ack = asyncio.ensure_future(cdp.send("Page.screencastFrameAck", {"sessionId": params["sessionId"]}))
            ack.add_done_callback(lambda t: t.cancelled() or t.exception())  # acks racing the close are fine

        cdp.on("Page.screencastFrame", on_frame)
        await page.goto(url)
        await page.wait_for_function(ready, timeout=30000)
        await cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 95, "maxWidth": 1920, "maxHeight": 1080, "everyNthFrame": 1})
        if drive:
            await asyncio.wait_for(drive(page), timeout_s)
        else:
            await page.wait_for_function("window.__demoDone === true", timeout=timeout_s * 1000, polling=100)
        await asyncio.sleep(tail_ms / 1000)
        await cdp.send("Page.stopScreencast")
        calls = await page.evaluate("window.__calls")
        err = await page.evaluate("window.__demoError || null")
        await browser.close()
    if err or errors:
        raise RuntimeError(f"page error: {err or errors}")
    return frames, calls


def encode(frames, frames_dir, out_path, skip_s=0.0, fade=True):
    """Re-time screencast frames (capture timestamps) to constant FPS."""
    t0 = frames[0] + skip_s
    end = frames[-1]
    n_out = int((end - t0) * FPS)
    concat = os.path.join(frames_dir, "list.ffconcat")
    k = 0
    with open(concat, "w") as f:
        f.write("ffconcat version 1.0\n")
        last = None
        for i in range(n_out):
            t = t0 + i / FPS
            while k + 1 < len(frames) and frames[k + 1] <= t:
                k += 1
            f.write(f"file {k:06d}.jpg\nduration {1 / FPS:.6f}\n")
            last = k
        f.write(f"file {last:06d}.jpg\n")
    dur = n_out / FPS
    vf = ["scale=in_range=pc:out_range=tv", "format=yuv420p"]  # JPEG frames are full range; H.264 for the web is limited range
    if fade:
        vf = [f"fade=t=in:st=0:d=0.35", f"fade=t=out:st={max(0, dur - 0.45):.3f}:d=0.45"] + vf
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", concat,
                    "-vf", ",".join(vf), "-r", str(FPS), *ENCODE, out_path], check=True)
    return dur


def warm(base):
    """One untimed request first, so the GPU leaves its idle clocks before the
    clip starts; a serving box under traffic is never idle. Not recorded."""
    body = json.dumps({"model": "sparkscore-d3", "state": "Warm-up.",
                       "questions": {"q": {"type": "noul", "instructions": "Is this a warm-up?"}}}).encode()
    req = urllib.request.Request(f"{base}/v1/systemone", body, {"content-type": "application/json"})
    for _ in range(3):
        urllib.request.urlopen(req, timeout=60).read()


def record(name, base):
    scene, _, card = name.partition(":")
    if scene != "title":
        warm(base)
    query = f"scene={scene}&autoplay=1&lead=400" + (f"&card={card}" if card else "")
    if scene == "title":
        query += "&hold=" + ("5200" if card in ("outro", "packs") else "3600")
    out_path = os.path.join(OUT, f"{scene}-{card}.mp4" if card else f"{scene}.mp4")
    with tempfile.TemporaryDirectory(prefix="sparkscore-frames-") as tmp:
        frames, calls = asyncio.run(capture(f"{base}/?{query}", tmp))
        span = frames[-1] - frames[0]
        dur = encode(frames, tmp, out_path, skip_s=0.3 if scene != "title" else 0.0)
    with open(out_path.replace(".mp4", ".calls.json"), "w") as f:
        json.dump(calls, f)
    print(f"{out_path}: {dur:.1f}s, {len(frames)} frames captured ({len(frames) / span:.1f}/s), {len(calls)} live calls")


async def firehose_take(page):
    """The firehose video: three photos one at a time (titled slow motion), play to 125, two re-sorts and a
    look at the best match, play to 250, two more re-sorts; captions tell the story (take_overlay.js), with
    the numbers measured as it runs. Each photo is new to a freshly started server."""
    await page.add_script_tag(path=os.path.join(HERE, "take_overlay.js"))
    ov = lambda js: page.evaluate(f"window.__ov.{js}")
    cap = lambda kicker, text, slow=False: ov(f"caption({json.dumps(kicker)}, {json.dumps(text)}, {json.dumps(slow)})")

    async def until(*states, timeout_s=180):
        await page.wait_for_function(f"{json.dumps(states)}.includes(mode)", timeout=timeout_s * 1000, polling=50)

    async def resort(key):
        t0 = asyncio.get_running_loop().time()
        await page.keyboard.press(key)
        await until("done")
        return asyncio.get_running_loop().time() - t0

    async def play():
        await ov("fast()")
        await page.keyboard.press("Space")
        t0 = asyncio.get_running_loop().time()
        await asyncio.sleep(2.0)
        return t0

    # Slow motion: one photo at a time.
    await ov("slow(true)")
    await asyncio.sleep(0.8)
    await cap("Slow motion", "Each photo is read by d3-ultra and answered: is there a dog in it?", slow=True)
    await asyncio.sleep(1.2)
    for _ in range(3):
        await page.keyboard.press("n")
        await until("next")
        await asyncio.sleep(2.8)
    await ov("hide()")

    # Full speed to 125.
    t0 = await play()
    await cap("Full speed", "Now the real rate: every photo read live, on one DGX Spark")
    await until("stopped", "done")
    secs = asyncio.get_running_loop().time() - t0
    n = await page.evaluate("shown.length")
    await ov("live(false)")
    await cap(f"{n} photos in", f"Read and answered in {secs:.0f} s. Each photo is remembered: now ask them something new")
    await asyncio.sleep(3.2)

    # Re-sorts from memory.
    await cap("New question", "Every photo answered again, from memory. The top 9 on the left")
    dt = await resort("1")
    await cap("Re-sorted", f"{n} photos, a new question, {dt:.1f} s")
    await asyncio.sleep(3.0)
    await cap("Another one", "Is someone playing a sport?")
    dt = await resort("2")
    await asyncio.sleep(1.0)
    await cap("Check it", "Hover any photo to see it, and its answer, up close")
    x, y = await page.evaluate("(() => { const r = ranked()[0].tile.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; })()")
    await page.mouse.move(x, y, steps=12)
    await asyncio.sleep(2.8)
    await page.mouse.move(1900, 1060, steps=8)

    # Double the library at full speed.
    await cap("Double it", "More photos the Spark has never seen")
    await asyncio.sleep(2.2)
    await ov("hide()")
    t0 = await play()
    await cap("Full speed", "New photos stream in live; the bucket stays sorted as they land")
    await until("stopped", "done")
    secs = asyncio.get_running_loop().time() - t0
    n2 = await page.evaluate("shown.length")
    await ov("live(false)")
    await cap(f"{n2} photos", f"{n2 - n} more read in {secs:.0f} s. Two more questions, across all {n2}")
    await asyncio.sleep(3.0)
    dt = await resort("3")
    await cap("Re-sorted", f"{n2} photos, answered from memory in {dt:.1f} s")
    await asyncio.sleep(2.8)
    await cap("Last one", "Is there a vehicle in the photo?")
    dt = await resort("4")
    await cap("SparkScore on one DGX Spark", f"Any question, the whole library, {n2 / dt:.0f} photos a second. Nothing sped up")
    await asyncio.sleep(4.0)


async def watch_take(page):
    """The video dashboard: about 15 s of each of the film's six scenes (keys 1-6), with captions placed like
    subtitles over the film so the dashboard stays clear."""
    await page.add_script_tag(path=os.path.join(HERE, "take_overlay.js"))
    await page.evaluate("document.querySelector('#ov .cap').style.bottom = '500px'")
    cap = lambda kicker, text: page.evaluate(f"window.__ov.caption({json.dumps(kicker)}, {json.dumps(text)})")
    fps = lambda: page.evaluate("document.getElementById('fps').textContent")
    scenes = [
        ("1", "Live", "Every frame the Spark can take is asked ten questions in one request"),
        ("2", "Action", "Weapons, people, setting and tension, read from each frame"),
        ("3", "Faces", "Emotion as a distribution, not a label: watch the river below"),
        ("4", "Cuts", "Answers trail their frame by a quarter second: the corner shows the frame answered"),
        ("5", "Battle", "Fire, robots and fighting light up as they appear"),
        ("6", "One DGX Spark", None),
    ]
    await asyncio.sleep(1.0)
    for key, kicker, text in scenes:
        await page.keyboard.press(key)
        await asyncio.sleep(2.5)
        await cap(kicker, text or f"{await fps()} frames a second, ten answers each, as the film plays. Nothing sped up")
        await asyncio.sleep(13.0)
    await page.evaluate("window.__ov.hide()")
    await asyncio.sleep(1.0)


async def antfarm_take(page):
    """The 2D ant farm: 160 villagers waking, then four town-crier events (Fire, Wolves, Festival, Dragon)
    with a live overlay showing SparkScore's Glitter throughput."""
    await page.add_script_tag(path=os.path.join(HERE, "take_overlay.js"))
    cap = lambda kicker, text: page.evaluate(f"window.__ov.caption({json.dumps(kicker)}, {json.dumps(text)})")
    await asyncio.sleep(2.5)
    await cap("The Ant Farm", "160 villagers — every move is a live calibrated decision on one DGX Spark")
    await asyncio.sleep(5.5)
    await page.evaluate("window.__antfarm.announce('Fire at the mill! Bring buckets!', 'mill')")
    await cap("Town crier: Fire!", "Every villager decides in real time: help, watch, flee, or keep working")
    await asyncio.sleep(6.5)
    await page.evaluate("window.__antfarm.announce('Wolves have been seen at the farm!', 'farm')")
    await cap("Wolves at the farm", "Traits, hunger, energy and distance all shift each villager's probabilities")
    await asyncio.sleep(6.0)
    await page.evaluate("window.__antfarm.announce('The harvest festival begins in the square: music, dancing and free cider!', 'square')")
    await cap("Harvest festival", "No scripts, no hardcoded behavior trees — calibrated probabilities, sampled live")
    await asyncio.sleep(6.0)
    await page.evaluate("window.__ov.hide()")
    await asyncio.sleep(1.0)


# name -> (page, take, ready condition, browser channel)
TAKES = {
    "firehose": ("firehose.html", firehose_take, "typeof all !== 'undefined' && all.length > 0", None),
    "watch": ("watch.html", watch_take, "document.getElementById('video').readyState >= 1", "chrome"),
    "antfarm": ("antfarm.html", antfarm_take, "window.__ready === true", None),
    "hn": ("hn.html?demo=1", None, "window.__ready === true", None),
    "village": ("village.html?demo=1", None, "window.__ready === true", "chrome"),
    "village-charter": ("village.html?demo=law&skip=1", None, "window.__ready === true", "chrome"),
}


def take(name, base):
    page_path, drive, ready, channel = TAKES[name]
    warm(base)
    out_path = os.path.join(OUT, f"take-{name}.mp4")
    with tempfile.TemporaryDirectory(prefix="sparkscore-frames-") as tmp:
        frames, _ = asyncio.run(capture(f"{base}/{page_path}", tmp, tail_ms=500, timeout_s=900, drive=drive, ready=ready,
                                        channel=channel))
        dur = encode(frames, tmp, out_path)
    print(f"{out_path}: {dur:.1f}s, {len(frames)} frames captured ({len(frames) / (frames[-1] - frames[0]):.1f}/s)")


# Cuts: (clip, start s, end s) from the recorded clips, each with a short
# fade, joined with dips to black.
CUTS = {
    "montage": [
        ("title-intro", 0.0, None),
        ("inbox", 0.0, 19.5),
        ("guard", 0.0, 16.5),
        ("typing", 4.5, None),
        ("claims", 1.0, 22.0),
        ("title-outro", 0.0, None),
    ],
    "knowledge-packs": [
        ("title-s5", 0.0, None),
        ("packs", 0.0, None),
        ("title-packs", 0.0, None),
    ],
}


def probe(path):
    out = subprocess.run([FFMPEG.replace("ffmpeg", "ffprobe"), "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True, check=True)
    return float(out.stdout)


def montage(cut="montage"):
    clips = CUTS[cut]
    inputs, parts = [], []
    for k, (clip, start, end) in enumerate(clips):
        path = os.path.join(OUT, f"{clip}.mp4")
        end = probe(path) if end is None else end
        d = end - start
        inputs += ["-i", path]
        parts.append(f"[{k}:v]trim=start={start}:end={end},setpts=PTS-STARTPTS,"
                     f"fade=t=in:st=0:d=0.3,fade=t=out:st={d - 0.35:.3f}:d=0.35[v{k}]")
    graph = ";".join(parts) + ";" + "".join(f"[v{k}]" for k in range(len(clips))) + f"concat=n={len(clips)}:v=1:a=0,format=yuv420p[out]"
    out_path = os.path.join(OUT, f"sparkscore-{cut}.mp4")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", *inputs, "-filter_complex", graph, "-map", "[out]", "-r", str(FPS), *ENCODE, out_path], check=True)
    print(f"{out_path}: {probe(out_path):.1f}s")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("scenes", nargs="*")
    ap.add_argument("--base", default="http://127.0.0.1:8780")
    ap.add_argument("--montage", action="store_true", help="cut the montage from recorded clips")
    ap.add_argument("--cut", choices=sorted(CUTS), help="cut a named sequence from recorded clips")
    ap.add_argument("--take", choices=sorted(TAKES), help="record a presenter-driven page by its take")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for name in args.scenes:
        record(name, args.base)
    if args.montage:
        montage()
    if args.cut:
        montage(args.cut)
    if args.take:
        take(args.take, args.base)


if __name__ == "__main__":
    main()
