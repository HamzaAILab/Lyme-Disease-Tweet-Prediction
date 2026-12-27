"""R8–R9, pp. 6–8. All scores stored as fractions unless suffixed pp."""

import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from .dataset import TERMS, phrase


def metrics(y, p):
    tn, fp, fn, tp = map(int, confusion_matrix(y, p, labels=[0, 1]).ravel())

    def div(a, b):
        if b:
            return a / b
        warnings.warn("Undefined metric set to zero")
        return 0.0

    f = div(2 * tp, 2 * tp + fp + fn)
    g = div(2 * tn, 2 * tn + fp + fn)
    return dict(
        accuracy=(tn + tp) / len(y),
        precision=div(tp, tp + fp),
        recall=div(tp, tp + fn),
        f1_positive=f,
        f1_macro=(f + g) / 2,
        f1_weighted=(f * (tp + fn) + g * (tn + fp)) / len(y),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
    )


def ensemble(scores, margin=False, threshold=0.5):
    return (
        (scores > 0).mean(0) > 0.5 if margin else scores.mean(0) >= threshold
    ).astype(int)


def differences(a, b):
    return (b - a) * 100


def summaries(d, p, out):
    """One count per post per term. Local flags only."""
    out.mkdir(exist_ok=True, parents=True)
    x = d[["synthetic_id", "country"]].assign(positive=np.asarray(p, dtype=int))
    x[x.positive == 1].to_csv(out / "local_flags.csv", index=False)
    z = x.groupby("country").positive.agg(all_tweets="size", predicted_positive="sum")
    z["share_all_pct"] = 100 * z.predicted_positive / len(x)
    z["within_country_pct"] = 100 * z.predicted_positive / z.all_tweets
    z.to_csv(out / "countries.csv")
    rows = []
    for term, aliases in TERMS.items():
        hit = d.plain.str.contains(phrase(aliases))
        rows.append((term, hit.sum(), (hit & x.positive.eq(1)).sum()))
    pd.DataFrame(rows, columns=["term", "all_rows", "symptom_tweet_count"]).to_csv(
        out / "symptoms.csv", index=False
    )
