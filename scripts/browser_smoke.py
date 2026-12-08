"""Optional real-browser smoke test. Requires playwright and installed Chrome."""
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8502"


def main():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 900}, accept_downloads=True)
        # The complete OCR/edit/export flow must work with external network blocked.
        context.route("**/*", lambda route: route.continue_() if urlparse(route.request.url).hostname in {"127.0.0.1", "localhost"} else route.abort())
        page = context.new_page()
        page.goto(URL)
        expect(page.get_by_role("heading", name="MensaSnap", exact=True)).to_be_visible(timeout=30000)
        page.get_by_text("Try example", exact=True).click()
        page.get_by_role("button", name="Read menu text", exact=True).click()
        editor = page.get_by_role("textbox", name="Recognized text — you can correct it")
        expect(editor).to_be_visible(timeout=30000)
        assert "Bánh mì" in editor.input_value()
        correction = "Phở gà 35k\nBánh mì 20k"
        editor.fill(correction)
        editor.press("Tab")
        page.get_by_text("German", exact=True).click()
        link = page.get_by_role("link", name="Open German translation ↗")
        expect(link).to_be_visible()
        query = parse_qs(urlparse(link.get_attribute("href")).query)
        assert query["text"] == [correction] and query["tl"] == ["de"]
        with page.expect_download() as download_info:
            page.get_by_role("button", name="Save text (.txt)", exact=True).click()
        download = download_info.value
        assert Path(download.path()).read_text(encoding="utf-8") == correction

        # Exercise a real file upload, not just the bundled example button.
        page.get_by_text("Upload photo", exact=True).click()
        expect(editor).to_have_count(0)
        buffer = BytesIO()
        Image.open(ROOT / "sample_images/menu-3rd.jpg").crop((115, 890, 575, 1070)).save(buffer, format="PNG")
        page.locator('input[type="file"]').set_input_files({"name": "coffee.png", "mimeType": "image/png", "buffer": buffer.getvalue()})
        page.get_by_role("button", name="Read menu text", exact=True).click()
        expect(editor).to_have_value("Đen 15k\nSữa 20k\nBạc xỉu 20k", timeout=30000)
        expect(page.locator('[data-testid="stException"]')).to_have_count(0)
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
        output = ROOT / "output/browser-smoke.png"
        output.parent.mkdir(exist_ok=True)
        page.screenshot(path=str(output), full_page=True)
        print("PASS: real OCR, edits, translation link, UTF-8 download, file upload, offline flow, mobile width")
        print(f"Screenshot: {output}")
        browser.close()


if __name__ == "__main__":
    main()
