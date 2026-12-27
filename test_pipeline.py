import numpy as np
import pandas as pd
import pytest
import torch
from transformers import (
    AlbertModel,
    AlbertConfig,
    DistilBertModel,
    DistilBertConfig,
    RobertaModel,
    RobertaConfig,
    DistilBertTokenizer,
)
from src.dataset import config, generate, validate, clean, views, tokenize
from src.model import CLASSIC, Binary, optimizer, pretrained, classical
from src.evaluate import metrics, ensemble, differences, summaries
from src.train import seed, neural

torch.set_num_threads(1)
c = config()


def test_manifest():
    d = generate(c)
    assert (
        d.country.nunique() == 46 and d.country.isin(c["countries"][:4]).sum() == 19418
    )
    assert len(d[d.fold != 0]) == 14400
    assert all((d.fold == k).sum() == 1600 for k in range(10))
    assert d[d.split == "train"].year.value_counts().max() == 924
    d.loc[d.split == "test", "family_id"] = 0
    with pytest.raises(ValueError):
        validate(d)


def test_clean():
    assert clean("RT @somebody: report") is None
    t = clean("<b>I</b> do not have Lyme #Lyme @person https://x.invalid &amp; more")
    assert t == "I do not have Lyme & more" and views(t) == (t, t)
    a, b = views("one 😢😢 two")
    assert a == "one two" and b.count("crying face") == 2
    assert views("👩‍⚕️")[0] == "[empty]"


@pytest.fixture(scope="module")
def small():
    return generate(c, True)


@pytest.mark.parametrize("name", CLASSIC)
def test_classic(name, small):
    train = small[small.fold != 0]
    val = small[small.fold == 0]
    model = classical(name, c, 42, len(train)).fit(train.plain, train.label)
    assert len(model.predict(val.plain + " heldoutonly")) == 16
    assert "heldoutonly" not in model[0].vocabulary_


def tiny(name):
    opts = dict(
        vocab_size=64,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
    )
    if name == "albert":
        return AlbertModel(AlbertConfig(**opts, embedding_size=8))
    if name == "bertweet":
        return RobertaModel(RobertaConfig(**opts))
    return DistilBertModel(
        DistilBertConfig(vocab_size=64, dim=16, n_layers=1, n_heads=2, hidden_dim=32)
    )


@pytest.mark.parametrize("name", c["checkpoints"])
def test_tiny(name, tmp_path):
    seed(42)
    model = Binary(tiny(name))
    opt = optimizer(model, c)
    x = torch.randint(4, 64, (2, 128))
    batch = dict(input_ids=x, attention_mask=torch.ones_like(x))
    z = model(**batch)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        z, torch.tensor([1.0, 0.0])
    )
    assert torch.isfinite(loss) and z.shape == (2,)
    loss.backward()
    assert any(p.grad is not None for p in model.encoder.parameters())
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )
    before = model.head.weight.detach().clone()
    opt.step()
    assert not torch.equal(before, model.head.weight)
    model.eval()
    out = model(**batch)
    assert ((out.sigmoid() >= 0) & (out.sigmoid() <= 1)).all()
    torch.save(model.state_dict(), tmp_path / "test.pt")
    other = Binary(tiny(name)).eval()
    other.load_state_dict(torch.load(tmp_path / "test.pt", weights_only=True))
    assert torch.equal(out, other(**batch))


@pytest.mark.parametrize("width", [768, 4096])
@pytest.mark.parametrize("n", [1, 64])
def test_head(width, n):
    class Stub(torch.nn.Module):
        config = type("Config", (), dict(hidden_size=width))

        def forward(self, x):
            return type("Result", (), dict(last_hidden_state=x))

    z = Binary(Stub())(x=torch.randn(n, 1, width))
    assert z.shape == (n,) and torch.isfinite(z).all()


def test_metrics(tmp_path):
    m = metrics([0, 0, 0, 1, 1, 1, 1], [0, 0, 1, 0, 1, 1, 1])
    assert [m[k] for k in ("tn", "fp", "fn", "tp")] == [2, 1, 1, 3]
    assert m["f1_positive"] == 0.75 and m["accuracy"] == 5 / 7
    with pytest.warns(UserWarning):
        assert metrics([0], [0])["precision"] == 0
    assert differences(0.8, 0.85) == pytest.approx(5)
    assert ensemble(np.array([[1], [-2]]), True)[0] == 0
    assert ensemble(np.array([[0.4], [0.6]]))[0] == 1
    d = pd.DataFrame(
        dict(
            synthetic_id=["a", "b"],
            plain=["headache headaches joint pain", "headache"],
            country=["US", "CA"],
        )
    )
    summaries(d, [1, 0], tmp_path)
    t = pd.read_csv(tmp_path / "symptoms.csv").set_index("term")
    assert t.loc["headache"].tolist() == [2, 1] and t.loc["joint aches"].tolist() == [
        1,
        1,
    ]


def test_resume(tmp_path, small):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nlyme\nmy\ni\n")
    tok = DistilBertTokenizer(vocab_file=str(vocab))
    assert tokenize(tok, ["lyme " * 180], 128)[1] == 1

    def run(path, epochs, resume):
        path.mkdir(exist_ok=True)
        seed(42)
        return neural(
            Binary(tiny("distilbert")),
            tok,
            small.iloc[:12],
            "plain",
            np.arange(8),
            np.arange(8, 10),
            np.arange(10, 12),
            dict(c, epochs=epochs),
            path,
            "cpu",
            resume,
        )

    run(tmp_path / "a", 1, False)
    assert np.array_equal(run(tmp_path / "a", 2, True), run(tmp_path / "b", 2, False))


@pytest.mark.parametrize("name", c["checkpoints"])
def test_real(name):
    try:
        tok, model = pretrained(name, c)
    except OSError as e:
        pytest.skip(f"{name} unavailable: {e}")
    batch, _ = tokenize(tok, ["I suspect Lyme after a hike"], 128)
    with torch.no_grad():
        assert torch.isfinite(model.eval()(**batch)).all()
