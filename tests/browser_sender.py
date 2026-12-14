import os
import threading

from playwright.sync_api import sync_playwright
from test_sender import SenderTests
from werkzeug.serving import make_server

case = SenderTests()
case.setUp()
try:
    app = case.app
    server = make_server("127.0.0.1", 0, app)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH"))
        page = b.new_page(viewport={"width": 1350, "height": 850})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_default_timeout(4500)
        page.goto("http://127.0.0.1:" + str(server.server_port))
        page.on("dialog", lambda d: d.accept())
        page.locator("#jobs").click()
        page.locator("#upload").set_input_files(
            dict(
                name="demo.jsonl",
                mimeType="application/json",
                buffer=b'{"prompt":"one"}\n{"prompt":"two"}\n{"prompt":"three"}',
            )
        )
        page.get_by_text("已选 3 / 3 条原始请求").wait_for()
        page.locator("#first").fill("2")
        page.locator("#nodes button").first.click()
        page.locator("#send").click()
        page.get_by_text("全部采集").wait_for(timeout=18000)
        assert case.received == ["two", "three"]
        if output := os.getenv("SCREENSHOT"):
            page.screenshot(path=output)
        page.locator("#samples").click()
        page.locator("#rows tr strong").first.wait_for()
        assert page.locator("#rows tr").count() == 2
        assert not errors, errors
        b.close()
        print("PASS")
finally:
    server.shutdown()
    server.server_close()
    case.doCleanups()
