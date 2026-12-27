"""Run from project root with python -m src.train."""

import argparse, hashlib, json, platform, random, time
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
import torch
import joblib
from threadpoolctl import threadpool_limits
from .dataset import config, generate, tokenize, ROOT
from .model import CLASSIC, classical, pretrained, optimizer
from .evaluate import metrics, ensemble, differences, summaries


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf8")


def seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def neural(model, tok, d, view, fit, val, test, c, path, device, resume):
    """R6–R7. Select best epoch on validation BCE, resume at epoch boundaries."""
    model.to(device)
    enc, rate = tokenize(tok, d[view], c["length"])
    meta = dict(
        config=model.encoder.config.to_dict(),
        revision=getattr(model.encoder.config, "_commit_hash", None),
        tokenizer=type(tok).__name__,
        settings=tok.init_kwargs,
        parameters=sum(x.numel() for x in model.parameters()),
        truncated_fraction=rate,
    )
    write(path / "encoder.json", meta)
    y = torch.tensor(d.label.values, dtype=torch.float32, device=device)
    opt = optimizer(model, c)
    loss = torch.nn.BCEWithLogitsLoss()
    best = float("inf")
    start = 0
    last = path / "last.pt"
    chosen = path / "best.pt"
    if resume and last.exists():
        state = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start, best = state["epoch"], state["best"]
        torch.set_rng_state(state["rng"])
        np.random.set_state(state["numpy"])
        random.setstate(state["python"])
        if device == "cuda":
            torch.cuda.set_rng_state_all(state["cuda"])
        del state

    def forward(idx):
        return model(**{k: v[idx].to(device) for k, v in enc.items()})

    micro = c["microbatch"]

    @torch.no_grad()
    def infer(idx):
        model.eval()
        return torch.cat(
            [forward(idx[i : i + micro]) for i in range(0, len(idx), micro)]
        )

    for epoch in range(start, c["epochs"]):
        t = time.monotonic()
        model.train()
        order = np.random.permutation(fit)
        total = 0.0
        for i in range(0, len(order), c["batch"]):
            batch = order[i : i + c["batch"]]
            opt.zero_grad()
            for j in range(0, len(batch), micro):
                idx = batch[j : j + micro]
                value = loss(forward(idx), y[idx])
                total += value.item() * len(idx)
                (value * (len(idx) / len(batch))).backward()
            opt.step()
        logits = infer(val)
        bce = loss(logits, y[val]).item()
        if not np.isfinite(bce):
            raise ValueError("Nonfinite validation BCE")
        write(
            path / f"epoch{epoch+1}.json",
            dict(
                train_loss=total / len(fit),
                validation_loss=bce,
                seconds=time.monotonic() - t,
                **metrics(
                    d.label.iloc[val],
                    (logits.sigmoid().cpu().numpy() >= c["threshold"]),
                ),
            ),
        )
        if bce < best:
            best = bce
            torch.save(model.state_dict(), chosen)
        torch.save(
            dict(
                epoch=epoch + 1,
                best=best,
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                rng=torch.get_rng_state(),
                numpy=np.random.get_state(),
                python=random.getstate(),
                cuda=torch.cuda.get_rng_state_all() if device == "cuda" else [],
            ),
            path / "tmp.pt",
        )
        (path / "tmp.pt").replace(last)
    model.load_state_dict(torch.load(chosen, map_location="cpu", weights_only=True))
    return [infer(idx).sigmoid().cpu().numpy() for idx in (val, test)]


def experiment(name, view, d, c, out, device, resume):
    path = out / (name + "_" + view)
    path.mkdir(exist_ok=True)
    test = d.index[d.split == "test"].to_numpy()
    dev = d.index[d.split != "test"].to_numpy()
    margin = name == "svm"
    oof = np.full(len(d), np.nan)
    scores, rows = [], []
    threshold = 0 if margin else c["threshold"]

    def pred(s):
        return (s > 0 if margin else s >= threshold).astype(int)

    for k in range(10):
        t = time.monotonic()
        sub = path / str(k)
        sub.mkdir(exist_ok=True)
        seed(c["seed"] + k)
        fit = d.index[d.fold != k].to_numpy()
        val = d.index[d.fold == k].to_numpy()
        assert len(fit) + len(val) == len(dev) and np.isnan(oof[val]).all()
        if name in CLASSIC:
            model = classical(name, c, c["seed"] + k, len(fit))
            model.set_params(**c.get("classifier_options", {}))
            model.fit(d[view].iloc[fit], d.label.iloc[fit])
            joblib.dump(model, sub / "model.joblib")
            write(sub / "options.json", model.get_params())
            a, b = [
                (
                    model.decision_function(d[view].iloc[i])
                    if margin
                    else model.predict_proba(d[view].iloc[i])[:, 1]
                )
                for i in (val, test)
            ]
        else:
            tok, model = pretrained(name, c)
            a, b = neural(model, tok, d, view, fit, val, test, c, sub, device, resume)
            del model
        oof[val] = a
        scores.append(b)
        rows.append(dict(fold=k, **metrics(d.label.iloc[test], pred(b))))
        write(
            sub / "validation.json",
            dict(seconds=time.monotonic() - t, **metrics(d.label.iloc[val], pred(a))),
        )
    assert np.isfinite(oof[dev]).all()
    frame = pd.DataFrame(rows).set_index("fold")
    frame.to_csv(path / "test_folds.csv")
    scores = np.stack(scores)
    pd.DataFrame(scores.T, index=d.synthetic_id.iloc[test]).to_csv(
        path / "test_scores.csv"
    )
    p = ensemble(scores, margin, c["threshold"])
    final = np.zeros(len(d), int)
    final[dev] = pred(oof[dev])
    final[test] = p
    d[["synthetic_id", "split", "fold", "label"]].assign(
        oof_score=oof, prediction=final
    ).to_csv(path / "predictions.csv", index=False)
    write(path / "ensemble.json", metrics(d.label.iloc[test], p))
    if (name, view) == ("bertweet", "enhanced"):
        summaries(d, final, path / "descriptive")
    return frame


def audit(d, out):
    # Flag near matches across families after removing up to two adjacent words.
    seen = {}
    hits = set()
    for row in d.itertuples():
        words = row.plain.lower().split()
        for i in range(len(words)):
            key = " ".join(words[:i] + words[i + 2 :])
            other = seen.setdefault(key, (row.family_id, row.synthetic_id))
            if other[0] != row.family_id:
                hits.add((other[1], row.synthetic_id))
    pd.DataFrame(sorted(hits), columns=["first", "second"]).to_csv(
        out / "near_pairs.csv", index=False
    )
    write(
        out / "audit.json",
        dict(
            rows=len(d),
            near_pairs=len(hits),
            countries=d.country.nunique(),
            emoji_by_label=d.plain.ne(d.enhanced).groupby(d.label).mean().to_dict(),
            splits=d.split.value_counts().to_dict(),
            folds={str(k): int(v) for k, v in d.fold.value_counts().items()},
        ),
    )


def run(c, mode, resume=False):
    small = mode == "smoke"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
    out = Path(c["output"]) / mode
    out.mkdir(parents=True, exist_ok=True)
    d = generate(c, small)
    raw = d.to_csv(index=False).encode()
    manifest = dict(
        config=c,
        sha256=hashlib.sha256(raw).hexdigest(),
        device=device,
        python=platform.python_version(),
        platform=platform.platform(),
        deterministic="warn_only",
        versions={
            s.split("==")[0]: version(s.split("==")[0])
            for s in (ROOT / "requirements.txt").read_text().splitlines()
        },
    )
    mp = out / "manifest.json"
    if mp.exists() and json.loads(mp.read_text()) != manifest:
        raise ValueError("Use a fresh output directory for changed settings")
    write(mp, manifest)
    (out / "corpus.csv").write_bytes(raw)
    audit(d, out)
    summaries(d, d.label, out / "ground_truth")
    if mode == "data":
        return
    jobs = [(m, "plain") for m in CLASSIC] if mode != "transformers" else []
    if mode in ("full", "transformers"):
        jobs += [(m, v) for m in c["checkpoints"] for v in ("plain", "enhanced")]
    rows, status, plain = [], {}, {}
    for name, view in jobs:
        key = name + "_" + view
        print(key, flush=True)
        try:
            frame = experiment(name, view, d, c, out, device, resume)
        except OSError as e:
            if (
                name in CLASSIC
                or isinstance(e, (PermissionError, FileExistsError))
                or e.errno
            ):
                raise
            status[key] = "unavailable: " + str(e)
            write(out / "status.json", status)
            continue
        status[key] = "completed"
        write(out / "status.json", status)
        if view == "plain":
            plain[name] = frame
        elif name in plain:
            differences(plain[name].iloc[:, :6], frame.iloc[:, :6]).to_csv(
                out / (name + "_paired_pp.csv")
            )
        for stat, vals in [("mean", frame.mean()), ("sd", frame.std())]:
            rows.append(
                dict(model=name, view=view, stat=stat, **vals.iloc[:6].to_dict())
            )
        table = pd.DataFrame(rows)
        table.to_csv(out / "summary.csv", index=False)
        md = [
            "# Synthetic test scores (%)",
            "",
            "| " + " | ".join(table.columns) + " |",
            "|" + "---|" * len(table.columns),
        ]
        for row in table.values:
            md.append(
                "| "
                + " | ".join(list(row[:3]) + [f"{100*x:.1f}" for x in row[3:]])
                + " |"
            )
        (out / "summary.md").write_text("\n".join(md))
    if any(x != "completed" for x in status.values()):
        raise SystemExit("Incomplete run. See status.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=["data", "smoke", "classic", "transformers", "full"]
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(1):
        run(config(), args.mode, args.resume)
