# SPDX-License-Identifier: AGPL-3.0-only
"""Render SparkScore release charts from charts.html with headless Chromium.

    python3 docs/assets/render_charts.py

Writes chart-benchmark.png (1800 x 840) and chart-demos.png (1800 x 920)
next to this file.
"""
import asyncio
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
CHARTS = {
    "benchmark": ("chart-benchmark.png", 1800, 840),
    "demos": ("chart-demos.png", 1800, 920),
}


async def render():
    from playwright.async_api import async_playwright

    async with async_playwright() as p:
        browser = await p.chromium.launch()
        for key, (fname, w, h) in CHARTS.items():
            page = await browser.new_page(viewport={"width": w, "height": h}, device_scale_factor=2)
            await page.goto(f"{(HERE / 'charts.html').as_uri()}?chart={key}")
            await page.wait_for_selector("body[data-ready]")
            out = HERE / fname
            await page.screenshot(path=str(out))
            print(out)
        await browser.close()


if __name__ == "__main__":
    asyncio.run(render())
