"""R1–R7, article pp. 5–7 and Fig. 1. See BLUEPRINT.md for assumptions."""

import torch
from torch import nn
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.decomposition import TruncatedSVD
from sklearn.naive_bayes import MultinomialNB

CLASSIC = "ada forest logistic mlp svm knn qda nb".split()


def classical(name, c, seed, n):
    """R1–R2. Fit all transformations inside a fold."""
    models = dict(
        ada=AdaBoostClassifier(n_estimators=100, learning_rate=0.01, random_state=seed),
        forest=RandomForestClassifier(n_estimators=100, random_state=seed),
        logistic=LogisticRegression(
            solver="liblinear", max_iter=1000, random_state=seed
        ),
        mlp=MLPClassifier(learning_rate_init=0.01, random_state=seed),
        svm=LinearSVC(max_iter=5000, random_state=seed),
        knn=KNeighborsClassifier(),
        qda=QuadraticDiscriminantAnalysis(reg_param=0.1),
        nb=MultinomialNB(),
    )
    steps = [TfidfVectorizer(max_features=c["features"])]
    if name == "qda":
        steps.append(
            TruncatedSVD(
                min(c["projection"], n // 2 - 1, c["features"]), random_state=seed
            )
        )
    return make_pipeline(*steps, models[name])


class Binary(nn.Module):
    """R3–R6. Native encoder followed by first-token binary logit."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.config.hidden_size, 1)

    def forward(self, **batch):
        cls_state = self.encoder(**batch).last_hidden_state[:, 0, :]
        return self.head(cls_state).squeeze(-1)


def pretrained(name, c):
    from transformers import (
        AutoModel,
        AlbertTokenizer,
        DistilBertTokenizer,
        BertweetTokenizer,
    )

    repo, rev = c["checkpoints"][name]
    opts = dict(revision=rev, local_files_only=not c["download"])
    cls = dict(
        albert=AlbertTokenizer,
        distilbert=DistilBertTokenizer,
        bertweet=BertweetTokenizer,
    )[name]
    tok = cls.from_pretrained(
        repo, **opts, **({"normalization": False} if name == "bertweet" else {})
    )
    enc = AutoModel.from_pretrained(repo, **opts)
    return tok, Binary(enc)


def optimizer(model, c):
    """R7, coupled decay."""
    return torch.optim.Adam(model.parameters(), lr=c["lr"], weight_decay=c["decay"])
