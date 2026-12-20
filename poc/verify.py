import json, os, sys, time, uuid
from pathlib import Path
from playwright.sync_api import sync_playwright

base = "http://127.0.0.1:18565"
with sync_playwright() as playwright:
    browser = playwright.chromium.launch(
        executable_path=os.environ.get("CHROMIUM", "/usr/bin/chromium"),
        args=["--disable-dev-shm-usage"],
    )
    page = browser.new_page(viewport=dict(width=1180, height=920))
    client = page.request
    if len(sys.argv) > 1:
        latest = json.loads(Path("last.json").read_text())
        assert (
            client.post(
                base + "/api/login",
                data={"user": "analyst", "password": os.environ["DEMO_ANALYST"]},
            ).status
            == 401
        )
        assert client.post(
            base + "/api/login",
            data={"user": "admin", "password": os.environ["DEMO_ADMIN"]},
        ).ok
        print("PASS analyst stays disabled after restart")
        saved = client.get(base + "/api/jobs/" + latest["id"]).json()
        assert saved == latest
        print("PASS persisted result after Spring restart")
        browser.close()
        sys.exit()
    assert client.get(base + "/api/jobs/" + str(uuid.uuid4())).status == 401
    page.goto(base)
    page.fill("input", os.environ["DEMO_ANALYST"])
    page.click("button")
    page.wait_for_selector("select")
    assert client.post(base + "/api/disable", data={}).status == 403
    print("PASS anonymous denial, analyst login, analyst administration denial")
    results = []
    for mode in ["schedule", "model"]:
        for fleet in ["A", "B"]:
            page.locator("select").first.select_option(fleet)
            page.locator("select").last.select_option(mode)
            start = time.monotonic()
            with page.expect_response("**/api/analyses") as pending:
                page.click("button")
            response = pending.value
            assert response.status == 202
            body = response.request.post_data_json
            run = response.json()["id"]
            page.locator("article").nth(len(results)).wait_for(timeout=65000)
            result = client.get(base + "/api/jobs/" + run).json()
            assert result["segments"] == 138 and result["status"] == "succeeded"
            assert abs(result["km"] - 43.678389) < 1e-7
            print(
                json.dumps(dict(result, elapsed=time.monotonic() - start)), flush=True
            )
            results.append(result)
    page.screenshot(path="browser.png", full_page=True)
    page.reload()
    page.fill("input", os.environ["DEMO_ANALYST"])
    page.click("button")
    page.wait_for_selector("article")
    assert client.get(base + "/api/jobs/" + run).json() == result
    print("PASS reopen result by URL")
    Path("last.json").write_text(json.dumps(result))
    assert client.post(base + "/api/analyses", data=body).json()["id"] == run
    assert client.post(base + "/api/analyses", data=dict(body, fleet="A")).status == 409
    print("PASS duplicate returns original run, changed request rejected")
    admin = playwright.request.new_context()
    assert admin.post(
        base + "/api/login",
        data={"user": "admin", "password": os.environ["DEMO_ADMIN"]},
    ).ok
    assert admin.post(base + "/api/disable", data={}).ok
    assert client.get(base + "/api/jobs/" + run).status == 403
    print("PASS administrator action and invalidation of active analyst session")
    browser.close()
