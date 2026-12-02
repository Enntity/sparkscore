# Image demos

Four pages that score images with d3-ultra on one DGX Spark through SparkScore's `/v1/systemone`
(`images`: base64 data URLs, as d3-ultra's own server takes them).

- `camera.html`: a camera programmed by a sentence. Up to four typed yes/no questions are asked of
  every frame in one request, so every question reads the same image, encoded once. The page shows a
  live probability trace per question and flags a question while it is above 50%.
  - Sources: the camera (Chrome asks for permission; `localhost` counts as a secure origin), the
    sample photos, or a video file.
  - `?source=photos` starts on the sample photos. `?inflight=N` sets the frames in flight (default 1 on
    Glitter: 6.4 fps at 154 ms answer lag; `?inflight=2` pipelines at 6.5 fps). Ephemeral frames send
    `"remember": false` so they do not bloat the pack store.
- `photos.html`: ask your photos. One yes/no question is asked of every photo in the library, 16
  requests in flight, which the engine merges into shared passes. The wall re-sorts itself by the
  answer as results arrive.
  - Drop a folder of your own photos on the page to replace the library. Photos larger than 1280 px
    are downscaled in the browser first. `?n=N` uses the first N library photos (default 120).
- `firehose.html`: the library arriving, driven by the presenter. `N` (or →) brings in the next photo,
  large, with its answer; it stays up until the next key. `Space` plays at full speed to the next stop
  (125, 250, 500): the engine answers a pass of photos at a time and the page lets them out one by
  one at the measured rate, each large for a moment, then thrown into a bucket of thumbnails sorted by
  the answer. `Space` again pauses. `1`-`6` (or the question chips, or Enter on a typed question)
  re-sort the whole bucket live while the left panel fills with the top 9 matches. Hovering a
  thumbnail shows it large with its answer. `R` resets, `H` hides the key line.
  - `?stops=125,250,500` the play stops, `?q=` the first question.
  - `python3 demo/record.py --take firehose` records a take to `demo/out/take-firehose.mp4` (headless
    Chromium at 1920x1080, the recorder pressing the keys: three photos one at a time, play to 125,
    two re-sorts and a hover, play to 250, two more re-sorts), with video overlays drawn over the page
    while it records (`take_overlay.js`: a slow-motion title, full-speed transitions, captions whose
    numbers the take measures). Start a fresh server first.
  - The footer counts photos read for the first time apart from photos answered from memory. The
    server remembers every photo it has read (the pack store), so a take that should read every photo
    fresh needs a restarted server.

- `watch.html`: a film read live. Each frame the page can get answered is asked ten questions in one
  request (`"remember": false`: a frame is read, not kept): emotion and action as distributions, the
  setting, how many people, how tense, and five yes/no flags. The dashboard follows the film: bars, a
  stacked emotion river over the last 30 s of film, a strip of moments (what changed, at film time), and
  in the corner the frame the answers are about (they trail it by ~0.2 s on Glitter). Keys: `Space`
  play / pause, `←` `→` 10 s, `1`-`6` jump to a scene, `H` hides the key line. `?src=` another video,
  `?inflight=` frames in flight (default 1 on Glitter: 4.6 fps at 218 ms lag). The film is Tears of Steel
  (Blender Foundation, mango.blender.org, CC BY 3.0): `python3 demo/videos/fetch.py` downloads it and cuts
  it to its story. `python3 demo/record.py --take watch` records the dashboard through the six scenes (in
  the installed Chrome, which decodes H.264 in hardware and keeps the pace while recording).

## Run

On the Spark, SparkScore with the photo library on: a 20 GiB pack store in UMA pinned memory (about 400
photos) and 300 GiB of NVMe behind it. `install/glitter-source.json` pins the Glitter build with native
ViT vision, UMA+NVMe FP8 pack storage, and async NVMe read-ahead (~30 s from source, ~1.4 s warm boot):

    STORE_GB=20 STORE_DIR=~/sparkscore-store STORE_DISK_GB=300 ./start.sh

Unlike Atlas, Glitter's pack store lives in UMA pinned host memory (directly GPU-readable on GB10) and does
not consume finite sequence slots, while concurrent HTTP workers overlap NVMe reloads with active GPU passes.

On the machine with the browser:

    ssh -f -N -L 18015:127.0.0.1:8015 <spark>
    python3 demo/photos/fetch.py 500        # once: COCO val2017 photos, CC BY / CC BY-SA
    python3 demo/videos/fetch.py            # once, for watch.html: Tears of Steel, CC BY 3.0
    python3 demo/serve.py --port 8780 --upstream http://127.0.0.1:18015

Then open http://localhost:8780/camera.html, http://localhost:8780/photos.html,
http://localhost:8780/firehose.html or http://localhost:8780/watch.html. A browser opens six connections a host, so the image pages spread
their calls over `localhost`, `s1.localhost` and `s2.localhost` (all loopback; `serve.py` answers
them with CORS for loopback origins only).

## Measured (2026-12-01, Glitter on one DGX Spark)

- **Camera** (640×360 frames, 4 questions, `remember: false`): **6.44 frames/s** and **154 ms** lag with 1
  frame in flight (**6.55 frames/s** with 2 in flight) — vs 3.2 / 4.3 frames/s on Atlas.
- **Photos**: 120 COCO photos (~640×480), 1 question, 16 in flight: **15.5–17.0 s** (**7.0–7.7 photos/s**
  saving packs; **7.95 photos/s** with `remember: false`) — vs 20.1 s (6.0 photos/s) on Atlas.
- **Video dashboard (`watch.html`)**, 640×267 frames, 10 questions each: **4.58–4.62 frames/s**
  (46 decisions/s) with **218 ms** answer lag at 1 in flight (431 ms at 2 in flight) — vs 3.0–3.7 frames/s
  and ~600 ms lag on Atlas.
- **Firehose**, fresh server: new photos stream in at **6.7–7.7 photos/s**; re-sorting 125 or 250 photos
  from UMA RAM runs at **58–60 photos/s** (125 photos in **2.1 s**, 250 in **4.3 s** — vs 4.4 s / 33–37/s
  on Atlas); re-sorting 125 photos spilled to cold NVMe SSD with async read-ahead runs at **52.4 photos/s**
  (2.38 s — vs 31.5–34/s on Atlas), bit-identical (`max |Δp| = 0.000000`).

## Credits

The sample photos are COCO val2017 images under CC BY 2.0 or CC BY-SA 2.0. `photos/manifest.json`
lists each photo's license and Flickr source, and each tile's tooltip shows them.

The film in `watch.html` is Tears of Steel, (CC) Blender Foundation, mango.blender.org, under CC BY 3.0;
the page credits it on the video.
