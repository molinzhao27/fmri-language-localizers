"""Optional offline integration check. Set FMRI_VIEWER_HTML to a generated
participant viewer and install Playwright with Chromium to run this test.
"""
import os
from pathlib import Path
import unittest


@unittest.skipUnless(os.environ.get("FMRI_VIEWER_HTML"), "requires a local 3D viewer")
class RulerTest(unittest.TestCase):
    def test_distance_and_contrast_change(self):
        from playwright.sync_api import sync_playwright

        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH"))
            page = browser.new_page()
            page.goto(Path(os.environ["FMRI_VIEWER_HTML"]).resolve().as_uri())
            canvas = page.locator("#view canvas")
            canvas.wait_for()
            page.locator("#measure").click()
            # Keep an actual visible cortical triangle but supply known 3D hits.
            # Snapping to its vertices or measuring pixels would fail this check.
            page.evaluate("""() => {
                const real = THREE.Raycaster.prototype.intersectObjects;
                const offsets = [[0,0,0], [3,4,12], [0,0,0], [0,30,40]];
                THREE.Raycaster.prototype.intersectObjects = function(...args) {
                    const hits = real.apply(this, args);
                    hits[0].point.set(...offsets.shift());
                    return hits;
                };
            }""")
            for expected in ("13.0 mm", "5.00 cm"):
                canvas.click()
                page.locator("#pointB").wait_for(state="hidden")
                canvas.click()
                page.locator("#pointB").wait_for()
                self.assertEqual(page.locator("#rulerLabel").inner_text(), expected)
                self.assertIn("V", page.locator("#rulerTicks").get_attribute("d"))
                page.locator("#swap").click()
                self.assertEqual(page.locator("#rulerLabel").inner_text(), expected)
            page.locator("#clearMeasure").click()
            page.locator("#ruler").wait_for(state="hidden")
            browser.close()
