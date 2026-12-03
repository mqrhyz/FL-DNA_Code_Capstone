"""Starts and watches the Flower federation (1 server + 3 organization processes) for the dashboard.

Each process is a real OS process; they talk to each other only through Flower's gRPC channel on 127.0.0.1:<port>.
The dashboard collects (a) the events each node posts to /api/fl/event and (b) each process's own log output.
"""
import os
import re
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

DEMO = Path(__file__).resolve().parent
ROOT = DEMO.parent
NODES = ("server", "organization1", "organization2", "organization3")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
# Flower prints a multi-line notice that start_server()/start_client() are the legacy entry points, and gRPC prints
# fork notices; they are hidden from the dashboard log (still visible when the scripts are run by hand).
NOISE = re.compile(r"DEPRECATED|deprecated|flower-superlink|flower-supernode|Instead, use|To view usage|--help|--insecure|"
                   r"entirely in future|^\s*Flower\.?$|fork_posix|Other threads are currently|fork\(\) handlers|"
                   r"start_client\(\)|start_server\(\)|SuperNode|^\s*\$ flower|Using `start_|"
                   r"^\s*(Using|Instead|For more)|^INFO :\s*$")


class Federation:
    def __init__(self, dash_url):
        self.dash = dash_url
        self.lock = threading.Lock()
        self.run_id, self.procs, self.events, self.logs, self.config, self.started, self.stopped = 0, {}, [], {}, None, None, set()
        self.ended = None
        self._reset_logs()

    def _reset_logs(self):
        self.logs = {n: deque(maxlen=400) for n in NODES}
        self.log_seq = {n: 0 for n in NODES}

    def running(self):
        return any(p.poll() is None for p in self.procs.values())

    def state(self, since=0, run_id=None, log_since=None):
        with self.lock:
            fresh = run_id != self.run_id
            ev = self.events if fresh else self.events[since:]
            logs = {}
            for n in NODES:
                seq0 = 0 if fresh or not log_since else int(log_since.get(n, 0))
                lines = list(self.logs[n])
                first = self.log_seq[n] - len(lines)
                logs[n] = {"seq": self.log_seq[n], "lines": lines[max(0, seq0 - first):]}
            alive = {n: (p.poll() is None) for n, p in self.procs.items()}
            if self.procs and not any(alive.values()) and self.ended is None and len(self.procs) == len(NODES):
                self.ended = time.time()   # freeze the clock once every process has exited
            # 0 not started, 1 running, 2 finished its rounds (exit 0), 3 stopped or failed (other exit code)
            status = {n: (0 if n not in self.procs else 1 if alive[n] else 3 if n in self.stopped
                          else 2 if self.procs[n].returncode == 0 else 3)
                      for n in NODES}
            return {"status": status, "run": self.run_id, "reset": fresh, "next": len(self.events), "events": ev, "logs": logs,
                    "alive": alive, "running": any(alive.values()), "config": self.config,
                    "elapsed": None if self.started is None else (self.ended or time.time()) - self.started}

    def event(self, e):
        with self.lock:
            if self.config is not None:
                self.events.append(e)

    def stop(self):
        with self.lock:
            for n, p in self.procs.items():
                if p.poll() is None:
                    self.stopped.add(n)   # Flower exits with code 0 on SIGTERM, so remember who was stopped
                    p.terminate()
            procs = list(self.procs.values())
        for p in procs:
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()

    def start(self, mode="dna", p=0.35, rounds=50, port=8080):
        self.stop()
        with self.lock:
            self.run_id += 1
            self.events, self.procs, self.started, self.stopped, self.ended = [], {}, time.time(), set(), None
            self.config = {"mode": mode, "p": p, "rounds": rounds, "port": port}
            self._reset_logs()
            run = self.run_id
        env = {**os.environ, "PYTHONPATH": str(DEMO / "_flower"), "PYTHONUNBUFFERED": "1", "NO_COLOR": "1",
               "GRPC_VERBOSITY": "ERROR", "GRPC_ENABLE_FORK_SUPPORT": "0"}
        py = sys.executable
        self._spawn(run, "server", [py, str(DEMO / "flnet/server.py"), "--port", str(port), "--rounds", str(rounds),
                                    "--dash", self.dash], env)
        threading.Thread(target=self._organizations, args=(run, py, env, mode, p, port), daemon=True).start()
        return self.state(0, run)

    def _organizations(self, run, py, env, mode, p, port):
        time.sleep(2.5)   # let the server open its port first, as an operator would
        for b in (1, 2, 3):
            if run != self.run_id:
                return
            self._spawn(run, f"organization{b}", [py, str(DEMO / "flnet/organization.py"), "--organization", str(b), "--server",
                                          f"127.0.0.1:{port}", "--mode", mode, "--p", str(p), "--dash", self.dash], env)
            time.sleep(0.6)

    def _spawn(self, run, node, cmd, env):
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        with self.lock:
            self.procs[node] = proc
        self._log(run, node, f"$ {Path(cmd[1]).relative_to(ROOT)} {' '.join(c for c in cmd[2:] if not c.startswith('http'))}")
        threading.Thread(target=self._pump, args=(run, node, proc), daemon=True).start()

    def _log(self, run, node, line):
        with self.lock:
            if run == self.run_id:
                self.logs[node].append({"t": time.strftime("%H:%M:%S"), "s": line})
                self.log_seq[node] += 1

    def _pump(self, run, node, proc):
        for line in proc.stdout:
            line = ANSI.sub("", line.rstrip())
            if line.strip() and "--dash" not in line and not NOISE.search(line):
                self._log(run, node, line)
        self._log(run, node, f"[tiến trình kết thúc, mã {proc.wait()}]")
