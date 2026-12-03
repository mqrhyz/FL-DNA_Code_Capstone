"""Coordinating server of the FL-DNA federation (Flower server, gRPC).

Waits for the 3 organizations, sends the global weights (linear layers only, BatchNorm stays local), receives protected
updates, averages them with FedAvg weighted by each organization's number of transactions, then asks the organizations to evaluate.
The server never receives transactions; it only sees what each organization sends.

Run:  python demo/flnet/server.py --port 8080 --rounds 50
"""
import argparse
import time

import numpy as np

from common import K, Reporter, domains, initial_model

import flwr as fl  # noqa: E402
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--dash", default="")
    a = ap.parse_args()
    report = Reporter(a.dash, "server")
    model = initial_model()
    _, allowed = domains(model)
    init = [model.state_dict()[n].numpy() for n in allowed]
    started = {}

    class Strategy(fl.server.strategy.FedAvg):
        def configure_fit(self, server_round, parameters, client_manager):
            started[server_round] = time.time()
            report("round_start", round=server_round, clients=client_manager.num_available())
            return super().configure_fit(server_round, parameters, client_manager)

        def aggregate_fit(self, server_round, results, failures):
            # Inspect what actually arrived: the payload must be exactly the shared model tensors (same count,
            # shapes and float32 dtype as the global model), plus the row count and two scalar metrics.
            checks = {}
            for _, r in results:
                arrays = parameters_to_ndarrays(r.parameters)
                shapes_ok = len(arrays) == len(init) and all(x.shape == g.shape and x.dtype == np.float32 for x, g in zip(arrays, init))
                meta = sorted(r.metrics)
                checks[int(r.metrics["organization"])] = {
                    "tensors": len(arrays), "values": int(sum(x.size for x in arrays)), "bytes": int(sum(x.nbytes for x in arrays)),
                    "model_values": int(sum(g.size for g in init)), "meta": meta, "num_examples": int(r.num_examples),
                    "ok": bool(shapes_ok and meta == ["organization", "loss"])}
            agg = super().aggregate_fit(server_round, results, failures)
            weights = {int(r.metrics["organization"]): int(r.num_examples) for _, r in results}
            report("aggregated", round=server_round, received=len(results), failures=len(failures), weights=weights,
                   checks=checks, seconds=time.time() - started[server_round])
            return agg

        def aggregate_evaluate(self, server_round, results, failures):
            per = {int(r.metrics["organization"]): {k: v for k, v in r.metrics.items()} for _, r in results}
            report("evaluated", round=server_round, organizations=per, mean_f1=float(np.mean([v["f1"] for v in per.values()])),
                   seconds=time.time() - started[server_round])
            return super().aggregate_evaluate(server_round, results, failures)

    strategy = Strategy(fraction_fit=1.0, fraction_evaluate=1.0, min_fit_clients=K, min_evaluate_clients=K,
                        min_available_clients=K, initial_parameters=ndarrays_to_parameters(init),
                        on_fit_config_fn=lambda r: {"server_round": r}, on_evaluate_config_fn=lambda r: {"server_round": r},
                        fit_metrics_aggregation_fn=lambda m: {}, evaluate_metrics_aggregation_fn=lambda m: {})
    report("online", port=a.port, rounds=a.rounds, params=int(sum(x.size for x in init)), tensors=len(init))
    print(f"[server] chờ {K} tổ chức kết nối tại {a.host}:{a.port}, {a.rounds} vòng, {sum(x.size for x in init):,} tham số chia sẻ", flush=True)
    fl.server.start_server(server_address=f"{a.host}:{a.port}", config=fl.server.ServerConfig(num_rounds=a.rounds),
                           strategy=strategy)
    report("finished")


if __name__ == "__main__":
    main()
