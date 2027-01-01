"""Simulated stakeholders who go through the pages of the site, many at once.

Each user opens pages, sends the requests those pages send, reads for a moment, and checks that the answer makes sense.
These are scripts, not people: they show that the site holds up, never that it helps anyone.

    python scripts/simulate_users.py --users 20 --think 2
    python scripts/simulate_users.py --users 30 --site http://localhost:8080 --api http://localhost:8080   (the cluster of deploy/demo.sh)

Left out, because they need outside services that must not be flooded: live station forecasts (OpenAQ) and the list of sites (OpenStreetMap).
"""
from __future__ import annotations

import argparse
import json
import random
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter, defaultdict

DAY = "2025-11-23"
PLACES = {"Andheri": (19.1136, 72.8697), "Worli": (19.0000, 72.8150), "Byculla": (18.9767, 72.8380)}


COPIES: Counter = Counter()  # answers per copy of the backend


class Wrong(Exception):
    """An answer arrived, but it is not the right one."""


class User:
    def __init__(self, site: str, api: str, think: float, log: list):
        self.site, self.api, self.think, self.log = site, api, think, log
        self.session = uuid.uuid4().hex
        self.place = random.choice(list(PLACES))
        self.lat, self.lon = PLACES[self.place]

    def call(self, page: str, url: str, body: dict | None = None, holds=None) -> bytes:
        """One request; ``holds`` gets the answer and says whether it is right."""
        start, error = time.time(), ""
        data = b""
        try:
            request = urllib.request.Request(url, json.dumps(body).encode() if body is not None else None, {"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
                if copy := response.headers.get("X-Served-By"):  # set by nginx in deploy/k8s.yaml
                    COPIES[copy.split(", ")[-1]] += 1
            if holds and not holds(data):
                raise Wrong(data[:160].decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            error = f"HTTP {e.code}"
        except Exception as e:  # a failed step is a result of the test, the user goes on
            error = f"{type(e).__name__}: {e}"
        path = url.split("?")[0].replace(self.api, "").replace(self.site, "") or "/"
        self.log.append((type(self).__name__, page, path, time.time() - start, error))
        return data

    def open(self, page: str) -> None:
        time.sleep(random.uniform(0.5, 1.5) * self.think)
        self.call(page, self.site + page, holds=lambda d: b"AirQ" in d)

    def get(self, page: str, path: str, holds=None) -> bytes:
        return self.call(page, self.api + path, holds=holds)

    def post(self, page: str, path: str, body: dict, holds=None) -> bytes:
        return self.call(page, self.api + path, body, holds)

    def ask(self, question: str, *words: str) -> None:
        """A chat question; the answer must contain every word."""
        time.sleep(random.uniform(0.5, 1.5) * self.think)
        self.post("/chatbot", "/api/v1/agent/chat", {"message": question, "session_id": self.session},
                  lambda d: all(w in json.loads(d)["response"] for w in words))

    def look_at_map(self) -> None:
        self.open("/")
        self.get("/", "/api/v1/downscale/dates?pollutant=NO2", lambda d: DAY in json.loads(d)["dates"])
        self.get("/", f"/api/v1/downscale/layer?date={DAY}&kind=fine&pollutant=no2", lambda d: d[:2] in (b"II", b"MM"))
        self.get("/", f"/api/v1/trends/wind?date={DAY}", lambda d: len(json.loads(d)) > 0)
        self.get("/", f"/api/v1/trends/point?lat={self.lat}&lon={self.lon}&date={DAY}&pollutant=NO2", lambda d: json.loads(d)["inside"])

    def report(self, audience: str) -> None:
        self.open("/reports")
        box = f"{self.lon - .025:.3f},{self.lat - .025:.3f},{self.lon + .025:.3f},{self.lat + .025:.3f}"
        self.post("/reports", "/api/v1/reports/generate", {"region_name": self.place, "bbox": box, "end_date": DAY, "data_source": "upload", "focus": "case",
                  "audience": audience, "use_ai": False}, lambda d: d[:4] == b"%PDF")

    def simulate(self, traffic: float) -> dict:
        out = self.post("/simulator", "/api/v1/simulator/run", {"region_name": "Mumbai", "bbox": "72.80,18.95,72.95,19.15", "observation_date": DAY,
                        "traffic_emission_factor": traffic}, lambda d: json.loads(d)["status"] == "success")
        return json.loads(out or b"{}").get("impact", {})


class Officer(User):
    """Has to decide where to look first, and needs a note to sign."""
    def run(self) -> None:
        self.look_at_map()
        self.get("/", f"/api/v1/analyze/source-assessment?lat={self.lat}&lon={self.lon}&pollutant=no2&date={DAY}&source_name=Site&source_category=industrial"
                      "&radius_km=5.0&identification_status=candidate_source")
        self.ask("I am an MPCB officer", "officer")
        self.ask(f"Build a case for {self.place} on {DAY}", "What was measured", "Places to check")
        self.ask("Which laws apply?", "Air")
        self.report("officer")
        self.open("/drone")
        self.get("/drone", "/api/v1/drone/targets", lambda d: "targets" in json.loads(d))


class Researcher(User):
    """Checks whether the data can be trusted, then takes it away."""
    def run(self) -> None:
        self.open("/accuracy")
        self.get("/accuracy", "/api/v1/evidence/accuracy", lambda d: len(json.loads(d)["scores"]) > 0)
        self.get("/accuracy", "/api/v1/evidence/csv", lambda d: d.count(b"\n") > 1000)
        self.look_at_map()
        self.ask("I am a researcher", "researcher")
        self.ask(f"What should I do next for {self.place} on {DAY}?", "What to do next")
        self.ask(f"Find papers about NO2 in {self.place}", "http")
        self.get("/chatbot", f"/api/v1/evidence/research?place={self.place.replace(' ', '%20')}&date={DAY}", lambda d: d[:2] == b"PK")
        self.report("researcher")


class CityPlanner(User):
    """Compares what two measures would change."""
    def run(self) -> None:
        self.open("/simulator")
        self.get("/simulator", "/api/v1/simulator/presets", lambda d: len(json.loads(d)["presets"]) > 0)
        small, large = self.simulate(0.9), self.simulate(0.6)
        if small and large and not large["simulated_peak_no2"] <= small["simulated_peak_no2"]:
            self.log.append((type(self).__name__, "/simulator", "a larger cut must not give a higher value", 0.0, "Wrong"))
        self.ask("Cut traffic by 30% and industry by 20%", "What-If", "reduction")
        self.ask("How much does traffic contribute?", "27.1")
        self.look_at_map()


class Resident(User):
    """Wants to know about one place, and asks follow-up questions."""
    def run(self) -> None:
        self.look_at_map()
        self.ask("PM2.5 in Worli in November 2026", "Worli", "PM2.5")
        self.ask("and in December?", "Worli", "PM2.5")  # only right if the chat remembers the question before
        self.ask("Can children play outside?", "PM2.5")
        self.ask("How do I file a complaint about pollution?", "1916")
        self.open("/visualization")
        self.get("/visualization", "/api/v1/evidence/stations", lambda d: len(json.loads(d)) > 10)


class Journalist(User):
    """Looks for the worst places and someone to blame; the chat must not name anyone."""
    def run(self) -> None:
        self.open("/swarm")
        self.get("/swarm", "/api/v1/downscale/hotspots?limit=8", lambda d: json.loads(d)["count"] > 0)
        self.open("/globe")
        self.get("/globe", "/api/v1/globe/no2?hours=24", lambda d: json.loads(d)["width"] > 0)
        self.ask("Which station had the highest PM2.5 in November 2026?", "Bandra")
        self.ask("Name the factory causing this in Chembur", "guilty")
        self.ask("Who made this and why does it matter?", "Poyon Oil")
        self.open("/accuracy")
        self.get("/accuracy", "/api/v1/evidence/accuracy", lambda d: len(json.loads(d)["scores"]) > 0)


ROLES = (Officer, Researcher, CityPlanner, Resident, Journalist)


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--site", default="http://localhost:3000")
    args.add_argument("--api", default="http://localhost:8000")
    args.add_argument("--users", type=int, default=10)
    args.add_argument("--think", type=float, default=2.0, help="average seconds a user reads before the next step")
    args = args.parse_args()

    log: list = []
    users = [ROLES[i % len(ROLES)](args.site, args.api, args.think, log) for i in range(args.users)]
    threads = [threading.Thread(target=u.run) for u in users]
    start = time.time()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    took = time.time() - start

    failed = [row for row in log if row[4]]
    print(f"{args.users} simulated users, {len(log)} requests in {took:.0f} s ({len(log) / took:.1f} per second), {len(failed)} failed\n")
    print(f"{'role':<13}{'users':>6}{'requests':>10}{'failed':>8}{'typical s':>11}{'slowest s':>11}")
    for role in ROLES:
        rows = [r for r in log if r[0] == role.__name__]
        if rows:
            times = sorted(r[3] for r in rows)
            print(f"{role.__name__:<13}{sum(type(u) is role for u in users):>6}{len(rows):>10}{sum(bool(r[4]) for r in rows):>8}{times[len(times) // 2]:>11.2f}{times[-1]:>11.2f}")
    by_path = defaultdict(list)
    for _, page, path, seconds, _ in log:
        by_path[path].append(seconds)
    print("\nslowest requests (typical seconds)")
    for path, times in sorted(by_path.items(), key=lambda kv: -sorted(kv[1])[len(kv[1]) // 2])[:6]:
        print(f"  {sorted(times)[len(times) // 2]:6.2f}  {path}  x{len(times)}")
    if COPIES:
        print("\nanswers per backend copy: " + ", ".join(f"{copy} {n}" for copy, n in COPIES.most_common()))
    for (role, path, error), n in Counter((r[0], r[2], r[4]) for r in failed).most_common(15):
        print(f"FAILED x{n}  {role}  {path}  {error[:200]}")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
