"""HAMZA AI • local Lyme study dashboard. Run python dashboard.py."""

import argparse, json, secrets, tempfile, threading, webbrowser
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import pandas as pd
from threadpoolctl import threadpool_limits
from src.dataset import ROOT, config, validate
from src.model import CLASSIC
from src.train import experiment
from src.evaluate import summaries

TOKEN = secrets.token_hex(24)
CFG = config()
labels = CLASSIC + list(CFG["checkpoints"])
ref = pd.read_csv(ROOT / "reference_results/metrics.csv")
names = dict(zip(labels, ref.Model[:11]))
parameters = {
    "ada": ["Estimators", "adaboostclassifier__n_estimators", 100, 1, 500],
    "forest": ["Trees", "randomforestclassifier__n_estimators", 100, 1, 500],
    "logistic": ["Regularization C", "logisticregression__C", 1, 0.001, 100],
    "mlp": [
        "Initial learning rate",
        "mlpclassifier__learning_rate_init",
        0.01,
        0.00001,
        0.5,
    ],
    "svm": ["Regularization C", "linearsvc__C", 1, 0.001, 100],
    "knn": ["Neighbors", "kneighborsclassifier__n_neighbors", 5, 1, 99],
    "qda": ["Regularization", "quadraticdiscriminantanalysis__reg_param", 0.1, 0, 1],
    "nb": ["Smoothing alpha", "multinomialnb__alpha", 1, 0.001, 100],
}
paper = dict(
    source="Published",
    rows=ref.values.tolist(),
    countries=[
        ["United States", 9827],
        ["United Kingdom", 55],
        ["Canada", 43],
        ["Australia", 14],
    ],
    symptoms=pd.read_csv(ROOT / "reference_results/symptoms.csv").values.tolist(),
)
PAGE = (
    (ROOT / "dashboard.html")
    .read_text(encoding="utf8")
    .replace("__DATA__", json.dumps([names, parameters, paper]))
)


def run(q):
    name = q["model"]
    size = q["size"]
    if name not in names or size not in ("smoke", "data"):
        raise ValueError("Unknown model or dataset")

    def number(key, low, high, kind=int):
        x = kind(q[key])
        if not low <= x <= high:
            raise ValueError("Check " + key)
        return x

    c = dict(CFG, seed=number("seed", 0, 999999))
    if name in CLASSIC:
        _, key, default, lo, hi = parameters[name]
        kind = int if key.endswith(("estimators", "neighbors")) else float
        c.update(
            features=number("features", 128, 10000),
            classifier_options={key: number("param", lo, hi, kind)},
        )
    else:
        c.update(
            lr=number("lr", 1e-7, 0.001, float),
            epochs=number("epochs", 1, 10),
            microbatch=number("micro", 1, 64),
        )
    if name != "svm":
        c.update(threshold=number("threshold", 0.01, 0.99, float))
    d = pd.read_csv(
        ROOT / "data" / ("smoke.csv" if size == "smoke" else "full.csv"),
        dtype={"fold": "Int64"},
        keep_default_na=False,
        na_values={"fold": [""]},
    )
    validate(d, size == "smoke")
    result = dict(source="Synthetic", settings=c, rows=[], details={}, records=len(d))
    views = {
        "Plain": ["plain"],
        "Enhanced": ["enhanced"],
        "Paired": ["plain", "enhanced"],
    }[q["view"]]
    for view in views:
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            try:
                frame = experiment(
                    name, view, d, c, out, "cuda" if cuda() else "cpu", False
                )
            except OSError as exc:
                if name not in CLASSIC and not exc.errno:
                    raise ValueError(
                        "Checkpoint unavailable for "
                        + names[name]
                        + ". See the setup guide or select Logistic regression."
                    ) from exc
                raise
            path = out / (name + "_" + view)
            table = pd.read_csv(path / "predictions.csv")
            summaries(d, table.prediction, out)
            means = (
                frame[["accuracy", "f1_positive", "precision", "recall"]].mean() * 100
            )
            result["rows"].append([view.title(), names[name], *means.tolist()])
            result["details"][view.title()] = dict(
                folds=frame.reset_index().to_dict("records"),
                ensemble=json.loads((path / "ensemble.json").read_text()),
                countries=pd.read_csv(out / "countries.csv")[
                    ["country", "predicted_positive"]
                ].values.tolist(),
                symptoms=pd.read_csv(out / "symptoms.csv")[
                    ["term", "symptom_tweet_count"]
                ].values.tolist(),
            )
    return result


def cuda():
    import torch

    return torch.cuda.is_available()


class Handler(BaseHTTPRequestHandler):
    def reply(self, data, kind="application/json", code=200):
        body = data.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.headers.get("Host") != self.server.host or self.path != "/":
            return self.send_error(404)
        self.reply(PAGE.replace("__TOKEN__", TOKEN), "text/html")

    def do_POST(self):
        if (
            self.path != "/run"
            or self.headers.get("Host") != self.server.host
            or self.headers.get("X-Lyme") != TOKEN
        ):
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 8192:
                raise ValueError("Invalid request size.")
            with threadpool_limits(1):
                output = run(json.loads(self.rfile.read(length)))
            result = json.dumps(output, allow_nan=False)
        except Exception as exc:
            self.reply(json.dumps({"error": str(exc)}), code=400)
            return
        self.reply(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.host = "127.0.0.1:" + str(server.server_port)
        url = "http://" + server.host + "/"
        print("Lyme dashboard", url, "\nPress Ctrl+C to stop.", flush=True)
        if not args.no_browser:
            threading.Timer(0.4, webbrowser.open, args=[url]).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
