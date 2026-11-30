"""Data sources / inputs: real live HTML, temporary JSONL, browser /state oracle.
Created: 2026-11-29
Last modified: 2026-11-29
Changelog: 2026-11-29 — exercise transport loss independently of run lifecycle.
"""

import json
import subprocess
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from src.reporting.flow_visualization import _LiveFlowHandler


_BROWSER_ORACLE = r"""
const fs = require('fs');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE ||
  'C:/Users/Marco/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));

async function snapshot(page) {
  return page.evaluate(() => {
    const text = id => document.getElementById(id).textContent;
    const animation = selector => {
      const el = document.querySelector(selector);
      return el ? getComputedStyle(el).animationName : null;
    };
    return {
      phase: text('now-phase'), summary: text('run-summary'), remedy: text('run-sub'),
      badge: document.querySelector('#run-summary .badge')?.textContent,
      failed: document.querySelectorAll('.node.st-failed').length,
      unknown: document.querySelectorAll('.node.st-unknown').length,
      completed: document.querySelectorAll('.node.st-completed').length,
      running: document.querySelectorAll('.node.st-running').length,
      rows: document.querySelectorAll('#live-functions .fn-row').length,
      functions: document.getElementById('live-functions').innerHTML,
      bars: document.getElementById('live-bars').innerHTML,
      dotAnimation: animation('#live-dot'), spinnerAnimation: animation('.spinner'),
      barAnimation: animation('.bar-fill.indeterminate'),
      stopped, failedPolls, status: liveState?.run?.status, hasState: liveState !== null,
      delays: window.pollDelays.length, drift: sinceFetch()
    };
  });
}

async function failTwice(page, oracle, mode) {
  oracle.mode = mode;
  await page.evaluate(() => poll());
  await page.evaluate(() => poll());
}

async function respond(route, oracle) {
  oracle.requests += 1;
  const replies = {
    network: () => route.abort('connectionfailed'),
    json: () => route.fulfill({status: 200, contentType: 'application/json', body: 'not JSON'}),
    shape: () => route.fulfill({status: 200, contentType: 'application/json', body: 'null'}),
    http: () => route.fulfill({status: 503, contentType: 'application/json',
      body: JSON.stringify({run: {status: 'success'}, nodes: []})}),
    empty: () => route.fulfill({status: 200, contentType: 'application/json',
      body: JSON.stringify({run: {}, nodes: []})}),
    source: () => route.continue()
  };
  await replies[oracle.mode]();
}

const scenarios = {
  async transport(page, oracle) {
    await failTwice(page, oracle, input.mode);
    return {after: await snapshot(page)};
  },
  async freeze(page, oracle) {
    const before = await snapshot(page);
    await failTwice(page, oracle, 'network');
    const frozen = await snapshot(page);
    await page.waitForTimeout(1200);
    return {before, frozen, after: await snapshot(page)};
  },
  async single(page, oracle) {
    oracle.mode = 'network';
    await page.evaluate(() => poll());
    const first = await snapshot(page);
    oracle.mode = 'source';
    await page.evaluate(() => poll());
    const recovered = await snapshot(page);
    oracle.mode = 'json';
    await page.evaluate(() => poll());
    return {first, recovered, after: await snapshot(page)};
  },
  async reload(page, oracle) {
    await failTwice(page, oracle, 'network');
    oracle.mode = 'source';
    await page.reload();
    await page.waitForFunction(() => liveState !== null);
    return {after: await snapshot(page)};
  },
  async terminal(page, oracle) {
    fs.appendFileSync(input.path, JSON.stringify({event: 'run_ended', run_id: 'oracle-run',
      status: input.status, ts: '2026-11-29T10:02:00'}) + '\n');
    await page.evaluate(() => poll());
    const requests = oracle.requests;
    await page.waitForTimeout(1100);
    return {requests, finalRequests: oracle.requests, after: await snapshot(page)};
  },
  async startup(page, oracle) {
    oracle.mode = 'network';
    await page.reload();
    await page.waitForFunction(() => failedPolls === 1);
    await page.evaluate(() => poll());
    return {after: await snapshot(page)};
  },
  async empty(page, oracle) {
    oracle.mode = 'empty';
    await page.evaluate(() => poll());
    return {after: await snapshot(page)};
  }
};

async function main() {
  const browser = await chromium.launch({headless: true,
    executablePath: process.env.CHROME_PATH || (process.platform === 'win32'
      ? 'C:/Program Files/Google/Chrome/Application/chrome.exe' : undefined)});
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(String(error)));
    // Poll explicitly for deterministic failure ordering; keep the real paint interval.
    await page.addInitScript(() => {
      window.pollDelays = [];
      const schedule = window.setTimeout;
      window.setTimeout = (callback, delay, ...args) => {
        if (delay === 1000) { window.pollDelays.push(delay); return 0; }
        return schedule(callback, delay, ...args);
      };
    });
    const oracle = {mode: 'source', requests: 0};
    await page.route('**/state', route => respond(route, oracle));
    await page.goto(input.url);
    await page.waitForFunction(() => liveState !== null);
    const result = await scenarios[input.scenario](page, oracle);
    console.log(JSON.stringify({...result, errors, browserVersion: browser.version()}));
  } finally {
    await browser.close();
  }
}
main().catch(error => {console.error(error); process.exitCode = 1;});
"""


@pytest.fixture
def monitor(tmp_path):
    events_path = tmp_path / "events.jsonl"
    base = {"run_id": "oracle-run", "ts": "2026-11-29T10:00:00", "t": time.time() - 70}
    events = [
        {**base, "event": "run_started"},
        {**base, "event": "phase_started", "phase": "Phase 1: complete"},
        {**base, "event": "phase_completed", "phase": "Phase 1: complete", "duration_s": 1},
        {**base, "event": "phase_started", "phase": "Phase 2: working"},
        {**base, "event": "phase_started", "phase": "worker"},
        {**base, "event": "progress", "desc": "work", "n": 1, "total": None,
         "elapsed_s": 10, "state": "update"},
    ]
    events_path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
    handler = type("OracleHandler", (_LiveFlowHandler,), {"events_path": str(events_path)})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/"
    try:
        yield url, events_path, thread
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def run_browser(monitor, scenario, **fields):
    url, path, _ = monitor
    result = subprocess.run(
        ["node", "-e", _BROWSER_ORACLE],
        input=json.dumps({"url": url, "path": str(path), "scenario": scenario, **fields}),
        capture_output=True, text=True, encoding="utf-8", timeout=40,
    )
    assert result.returncode == 0, result.stderr
    observed = json.loads(result.stdout)
    assert observed["errors"] == []
    return observed


def source_state(url):
    with urllib.request.urlopen(url + "state", timeout=5) as response:
        return json.load(response)


def assert_unknown_connection(view):
    assert view["phase"] == "connection lost — execution state unknown"
    assert view["failed"] == 0
    assert view["unknown"] == 1
    assert view["completed"] == 1
    assert "unknown" in view["summary"]
    assert "Reload" in view["remedy"]
    assert "run_events.jsonl" in view["remedy"]


@pytest.mark.parametrize("mode", ["network", "json", "http", "shape"])
def test_transport_loss_does_not_assert_process_death(monitor, mode):
    view = run_browser(monitor, "transport", mode=mode)["after"]
    url, _, thread = monitor
    assert thread.is_alive()
    assert source_state(url)["run"]["status"] == "running"
    assert_unknown_connection(view)
    assert view["status"] == "running"
    assert view["delays"] == 2


def test_lost_connection_freezes_timers_and_activity(monitor):
    result = run_browser(monitor, "freeze")
    frozen, after = result["frozen"], result["after"]
    assert frozen["drift"] >= result["before"]["drift"]
    assert after["functions"] == frozen["functions"]
    assert after["bars"] == frozen["bars"]
    assert after["running"] == 0
    assert after["dotAnimation"] == "none"
    assert after["spinnerAnimation"] == "none"
    assert after["barAnimation"] == "none"


def test_single_failure_recovers_and_resets_threshold(monitor):
    result = run_browser(monitor, "single")
    assert result["first"]["stopped"] is False
    assert result["recovered"]["failedPolls"] == 0
    assert result["after"]["stopped"] is False
    assert result["after"]["running"] == 1


def test_reload_recovers_from_connection_loss(monitor):
    view = run_browser(monitor, "reload")["after"]
    assert view["stopped"] is False
    assert view["running"] == 1
    assert "running" in view["summary"]


@pytest.mark.parametrize("status", ["success", "failed", "cancelled"])
def test_run_ended_is_confirmed_by_source_not_connection(monitor, status):
    result = run_browser(monitor, "terminal", status=status)
    view = result["after"]
    assert source_state(monitor[0])["run"]["status"] == status
    assert view["stopped"] is True
    assert view["phase"] == "finished — " + status
    assert view["rows"] == 0
    assert view["badge"] == status
    assert view["running"] == 0
    assert result["finalRequests"] == result["requests"]


def test_loss_before_first_valid_snapshot_is_unknown(monitor):
    view = run_browser(monitor, "startup")["after"]
    assert view["hasState"] is False
    assert "unknown" in view["summary"]
    assert "Reload" in view["remedy"]


def test_empty_run_is_not_claimed_running(monitor):
    view = run_browser(monitor, "empty")["after"]
    assert view["badge"] == "unknown"
    assert view["phase"] == "waiting for run events"
    assert view["stopped"] is False
