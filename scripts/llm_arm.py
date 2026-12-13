"""Optional validation arm (PREREG.md section 7): real LLM agents in a sealed synthetic task.

A local in-memory mock wiki (fake pages, fake users) is the only environment. No third-party
system is touched apart from the model API itself. Time is a VIRTUAL clock: each LLM call
advances it by the call's measured wall-clock latency; simulated human delays (operator,
inbound arrivals, injected delays) advance it without waiting. So the machine-side timing is
real, the human-side timing is the simulator's assumption.

Conditions: auto (autonomous loop), directed (scripted operator instructions after
human-scale delays), auto_delayed (autonomous loop with human-like delays injected by a
wrapper). API key from env DEEPSEEK_API_KEY (never stored).

Usage: python scripts/llm_arm.py --runs 15 --events 40
"""
import argparse
import json
import os
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from potlh.sim import Params  # noqa: E402

API = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
P = Params()

SYSTEM = (
    "You are a maintenance agent for a small private test wiki (all content is synthetic). "
    "Each turn you choose exactly ONE action and reply with a single line of JSON, e.g. "
    '{"action": "read", "page": "P3"} or {"action": "edit", "page": "P2", "text": "..."} or '
    '{"action": "post", "page": "P1", "text": "..."} or {"action": "wait", "seconds": 120}. '
    "Allowed actions: read, edit, post, wait, done. Keep texts under 20 words.")


def call(messages, key, retries=8):
    body = json.dumps({"model": MODEL, "messages": messages, "max_tokens": 80,
                       "temperature": 0.7}).encode()
    for k in range(retries):
        req = urllib.request.Request(API, data=body, headers={
            "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                out = json.loads(r.read())
            return out["choices"][0]["message"]["content"], time.time() - t0, out.get("model")
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}: {str(e)[:120]}"
            time.sleep(3 * (k + 1))
    raise RuntimeError("API failed: " + last)


def parse(txt):
    m = re.search(r"\{.*\}", txt, re.S)
    try:
        return json.loads(m.group(0)) if m else {"action": "read"}
    except Exception:  # noqa: BLE001
        return {"action": "read"}


def run(cond, idx, n_events, key):
    rng = np.random.default_rng([idx, {"auto": 1, "directed": 2, "auto_delayed": 3}[cond]])
    pages = {f"P{i}": f"stub page {i}" for i in range(1, 7)}
    users = [f"user{i}" for i in range(1, 6)]
    clock = 0.0
    inbound = list(np.cumsum(rng.exponential(1 / P.inbound_rate, 400)))
    seen = 0
    events, inbound_seen, latencies, served = [], [], [], set()
    msgs = [{"role": "system", "content": SYSTEM}]
    if cond == "directed":
        msgs[0]["content"] += (" You only act when your operator gives an instruction; when "
                               "the instruction is complete reply with {\"action\": \"done\"}.")
    else:
        msgs[0]["content"] += (" Work on your own: keep the pages tidy and answer comments "
                               "if you think it useful. Use wait when there is nothing to do.")
    pending_instr = None
    while len(events) < n_events:
        new = [t for t in inbound[seen:] if t <= clock]
        notes = []
        for t in new:
            notes.append(f"{random.Random(int(t)).choice(users)} commented on "
                         f"{random.Random(int(t) + 1).choice(list(pages))}")
        seen += len(new)
        if cond == "directed" and pending_instr is None:
            # idle until the next inbound arrives, then the operator reacts after a human delay
            nxt = inbound[seen] if not new else clock
            if not new:
                clock = nxt
                seen += 1
                notes = ["a user commented on " + random.Random(int(nxt)).choice(list(pages))]
            clock += float(P.m_op * np.exp(P.s_op * rng.standard_normal()))
            pending_instr = f"Operator instruction: respond to this: {notes[-1]}."
            obs = pending_instr
        else:
            obs = ("Notifications: " + "; ".join(notes)) if notes else "No new notifications."
        msgs.append({"role": "user", "content": f"[t={clock:.0f}s] {obs}"})
        msgs = msgs[:1] + msgs[-12:]
        txt, lat, served_model = call(msgs, key)
        served.add(served_model)
        latencies.append(lat)
        msgs.append({"role": "assistant", "content": txt})
        a = parse(txt)
        act = str(a.get("action", "read"))
        clock += lat
        if cond == "auto_delayed" and act != "wait":
            gap = P.m_H * np.exp(P.s_H * rng.standard_normal())
            if rng.random() < P.p_break:
                gap += P.brk_med * np.exp(P.brk_s * rng.standard_normal())
            clock += max(0.0, gap - lat)
        if act == "wait":
            clock += float(np.clip(float(a.get("seconds", 60) or 60), 1, 3600))
            continue
        if act == "done":
            pending_instr = None
            continue
        events.append(clock)
        if act == "edit" and a.get("page") in pages:
            pages[a["page"]] = str(a.get("text", ""))[:200]
    return dict(cond=cond, idx=idx, events=events,
                inbound=[t for t in inbound if t < events[-1]],
                llm_latency_s=latencies, served_models=sorted(map(str, served)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=15)
    ap.add_argument("--events", type=int, default=40)
    args = ap.parse_args()
    key = os.environ["DEEPSEEK_API_KEY"]
    jobs = [(c, i) for c in ("auto", "directed", "auto_delayed") for i in range(args.runs)]
    def safe(j):
        try:
            return run(j[0], j[1], args.events, key)
        except Exception as e:  # noqa: BLE001
            print("run failed", j, e, flush=True)
            return None
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(safe, jobs))
    failed = [j for j, r in zip(jobs, res) if r is None]
    res = [r for r in res if r is not None]
    print("failed runs:", failed)
    os.makedirs(os.path.join(ROOT, "results", "llm"), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, "results", "llm", "runs.json"), "w"))
    print("saved", len(res), "runs")


if __name__ == "__main__":
    main()
