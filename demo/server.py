"""FL-DNA backend (Tornado) for the Grafana dashboard.

It runs the Flower federation, collects the nodes' events and exposes them to Prometheus at /metrics.
Grafana (http://localhost:3000) is the only user interface; its control panel embeds /control from here,
which calls /api/start, /api/stop and polls /api/status without reloading the dashboard.
The old web pages are kept in demo/_old_ui/ (not served).

Run (from Capstone_Code/):  sh demo/run_demo.sh
"""
import asyncio
import atexit
import json
import signal
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import tornado.ioloop
import tornado.web

sys.path.insert(0, str(Path(__file__).resolve().parent))
from federation_control import Federation  # noqa: E402
import dataset_scoring as data_run  # noqa: E402
import prometheus_metrics as metrics  # noqa: E402
import quiz  # noqa: E402
import recovery_lab  # noqa: E402
import tradeoff  # noqa: E402

GRAFANA = "http://localhost:3000/d/fldna-main"
FED = Federation("http://127.0.0.1:8501/api/fl/event")
atexit.register(FED.stop)
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))   # run atexit (stop organization/server processes) on kill
POOL = ThreadPoolExecutor(2)
LAB = recovery_lab.Lab()
atexit.register(LAB.shutdown)
SCREEN = None
RUNNER = data_run.Runner()
MODES = {"dna", "dp", "unprotected"}


async def in_pool(fn, *args):
    return await asyncio.get_running_loop().run_in_executor(POOL, fn, *args)


class Home(tornado.web.RequestHandler):
    def get(self):
        self.redirect(GRAFANA)


P_MAX = 0.7   # decoder (o - 2p) / (1 - 4p/3) needs p < 0.75
USER_STOPPED = {"value": False}


def parse_config(body):
    """Validates a start request; raises ValueError with a message the control panel shows."""
    mode = body.get("mode", "dna")
    if mode not in MODES:
        raise ValueError("cơ chế phải là dna, dp hoặc unprotected")
    try:
        p, rounds = float(body.get("p", 0.35)), int(body.get("rounds", 50))
    except (TypeError, ValueError):
        raise ValueError("p hoặc số vòng không phải là số")
    if not 0.0 <= p <= P_MAX:
        raise ValueError(f"p phải nằm trong 0 đến {str(P_MAX).replace('.', ',')}")
    if not 1 <= rounds <= 200:
        raise ValueError("số vòng phải từ 1 đến 200")
    return mode, round(p, 4), rounds


def summary():
    """Compact live state for the control panel."""
    s = FED.state(0, None, {})
    cfg, status = s["config"], s["status"]
    rnd, f1, per, mut, sent = 0, None, {}, None, 0
    for e in s["events"]:
        if e.get("node") == "server" and e["kind"] == "evaluated":
            rnd, f1 = e["round"], e["mean_f1"]
            per = {str(b): v["f1"] for b, v in e["organizations"].items()}
        elif e.get("node", "").startswith("organization") and e["kind"] == "sent":
            sent += 1
            if e.get("letters"):
                mut = e["changed"] / e["letters"]
    if cfg is None:
        phase = "idle"
    elif s["running"]:
        phase = "running" if all(status[n] == 1 for n in status) and rnd > 0 else "starting"
    elif all(v == 2 for v in status.values()) and rnd == cfg["rounds"]:
        phase = "done"
    elif USER_STOPPED["value"]:
        phase = "stopped"
    else:
        phase = "error"
    error = None
    if phase == "error" or (s["running"] and any(v == 3 for v in status.values())):
        bad = [n for n, v in status.items() if v == 3] or ["server"]
        error = {n: [x["s"] for x in s["logs"][n]["lines"][-4:]] for n in bad}
    return {"phase": phase, "run": s["run"], "config": cfg, "status": status, "round": rnd, "mean_f1": f1, "organization_f1": per,
            "mutated": mut, "updates": sent, "elapsed": s["elapsed"], "error": error}


class Json(tornado.web.RequestHandler):
    def reply(self, obj, code=200):
        self.set_status(code)
        self.set_header("Content-Type", "application/json; charset=utf-8")
        self.set_header("Cache-Control", "no-store")
        self.write(json.dumps(obj, ensure_ascii=False))


class Start(Json):
    async def post(self):
        try:
            mode, p, rounds = parse_config(json.loads(self.request.body or b"{}"))
        except json.JSONDecodeError:
            return self.reply({"error": "dữ liệu gửi lên không hợp lệ"}, 400)
        except ValueError as e:
            return self.reply({"error": str(e)}, 400)
        USER_STOPPED["value"] = False
        await in_pool(FED.start, mode, p, rounds)
        self.reply(summary())


class Stop(Json):
    async def post(self):
        USER_STOPPED["value"] = True
        await in_pool(FED.stop)
        self.reply(summary())


class Status(Json):
    async def get(self):
        self.reply(await in_pool(summary))


class Page(tornado.web.RequestHandler):
    def initialize(self, name, ctype="text/html"):
        self.name, self.ctype = name, ctype

    def get(self):
        self.set_header("Cache-Control", "no-cache")
        self.set_header("Content-Type", f"{self.ctype}; charset=utf-8")
        self.write((Path(__file__).resolve().parent / self.name).read_text(encoding="utf-8"))


class DatasetsView(tornado.web.RequestHandler):
    """demo/data/datasets_view.json, built once by prepare_datasets_view.py."""
    def get(self):
        self.set_header("Content-Type", "application/json; charset=utf-8")
        self.write((Path(__file__).resolve().parent / "data/datasets_view.json").read_bytes())


class QuizDraw(Json):
    async def get(self):
        try:
            n = int(self.get_argument("n", "10"))
            seed = self.get_argument("seed", None)
            seed = int(seed) if seed not in (None, "") else None
            if seed is not None and not 0 <= seed < 2 ** 63:
                raise ValueError("seed phải là số nguyên không âm")
            one = self.get_argument("at_least_one", "0") == "1"
            self.reply(await in_pool(quiz.draw, n, seed, one))
        except ValueError as e:
            self.reply({"error": str(e) if "phải" in str(e) else "số giao dịch hoặc seed không phải là số nguyên"}, 400)


class QuizLine(Json):
    async def get(self):
        try:
            self.reply(await in_pool(quiz.lookup, int(self.get_argument("line"))))
        except ValueError as e:
            self.reply({"error": str(e) if "dòng" in str(e) else "số dòng phải là số nguyên"}, 400)


class Tradeoff(Json):
    async def get(self):
        self.reply(await in_pool(tradeoff.load))


class DataRunStart(Json):
    def post(self):
        try:
            b = json.loads(self.request.body or b"{}")
            self.reply(RUNNER.start(b.get("mode", "seeds"), b.get("dataset", "paysim"), b.get("split", "test2")))
        except (json.JSONDecodeError, ValueError):
            self.reply({"error": "yêu cầu chạy không hợp lệ"}, 400)


class DataRunStop(Json):
    def post(self):
        RUNNER.cancel()
        self.reply(RUNNER.status())


class DataRunStatus(Json):
    def get(self):
        self.reply(RUNNER.status())


def parse_recovery(body):
    try:
        index, p = int(body.get("index", 0)), float(body.get("p", 0.35))
    except (TypeError, ValueError):
        raise ValueError("giao dịch hoặc p không phải là số")
    mode = body.get("mode", "dna")
    if mode not in MODES:
        raise ValueError("cơ chế phải là dna, dp hoặc unprotected")
    if not 0 <= index < 39:
        raise ValueError("giao dịch phải từ 1 đến 39")
    if not 0.0 <= p <= P_MAX:
        raise ValueError(f"p phải nằm trong 0 đến {str(P_MAX).replace('.', ',')}")
    return index, mode, round(p, 4)


class RecoveryStart(Json):
    async def post(self):
        try:
            index, mode, p = parse_recovery(json.loads(self.request.body or b"{}"))
            self.reply(await in_pool(LAB.start, index, mode, p))
        except json.JSONDecodeError:
            self.reply({"error": "dữ liệu gửi lên không hợp lệ"}, 400)
        except ValueError as e:
            self.reply({"error": str(e)}, 400)


class RecoveryStatus(Json):
    def get(self):
        self.reply(LAB.status())


class RecoveryTargets(Json):
    async def get(self):
        self.reply(await in_pool(LAB.targets))


class Event(tornado.web.RequestHandler):
    def post(self):
        FED.event(json.loads(self.request.body))
        self.write("ok")


class State(tornado.web.RequestHandler):
    async def get(self):
        self.write(await in_pool(FED.state, int(self.get_argument("since", 0)), None, {}))


class Metrics(tornado.web.RequestHandler):
    def get(self):
        self.set_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
        self.write(metrics.render(FED, SCREEN, LAB))


def main(port=8501):
    global SCREEN
    app = tornado.web.Application([
        (r"/", Home), (r"/control", Page, {"name": "control.html"}), (r"/recovery", Page, {"name": "recovery.html"}),
        (r"/data", Page, {"name": "datasets.html"}),
        (r"/tradeoff", Page, {"name": "tradeoff.html"}), (r"/api/tradeoff", Tradeoff),
        (r"/i18n.js", Page, {"name": "i18n.js", "ctype": "text/javascript"}),
        (r"/quiz", Page, {"name": "quiz.html"}), (r"/api/quiz/draw", QuizDraw), (r"/api/quiz/line", QuizLine), (r"/api/datasets", DatasetsView),
        (r"/api/datarun/start", DataRunStart), (r"/api/datarun/stop", DataRunStop), (r"/api/datarun/status", DataRunStatus),
        (r"/metrics", Metrics),
        (r"/api/recovery/start", RecoveryStart), (r"/api/recovery/status", RecoveryStatus),
        (r"/api/recovery/targets", RecoveryTargets),
        (r"/api/start", Start), (r"/api/stop", Stop), (r"/api/status", Status),
        (r"/api/fl/event", Event), (r"/api/fl", State),
    ])
    app.listen(port, address="127.0.0.1")
    SCREEN = metrics.Screening()
    print(f"FL-DNA backend sẵn sàng (cổng {port}). Giao diện: {GRAFANA}", flush=True)
    tornado.ioloop.IOLoop.current().start()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8501)
