"""Synthetic reports and paired text views, article pp. 4–6."""

from pathlib import Path
import html, json, random, re
import demoji
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
TERMS = json.loads((ROOT / "src/terms_v1.json").read_text())
GENERAL = "have Lyme|had Lyme|having Lyme|has Lyme|get Lyme|gets Lyme|got Lyme|getting Lyme|hiking|hike|forest|tick|ticks|bite|deer|deertick|tickborne".split(
    "|"
)
STOP = set("a an the of in at to for and on with from".split())


def phrase(words):
    return re.compile(r"\b(?:" + "|".join(map(re.escape, words)) + r")\b", re.I)


general = phrase(GENERAL)
clinical = phrase(sum(TERMS.values(), []))


def config():
    return yaml.safe_load((ROOT / "config.yaml").read_text())


def clean(text):
    text = html.unescape(text)
    if re.match(r"^\s*RT\b", text, re.I):
        return None
    text = re.sub(r"<[^>]*>|https?://\S+|[@#]\w+", " ", text)
    return " ".join(w for w in text.split() if w.lower() not in STOP)


def views(text):
    codes = demoji.findall(text)

    def convert(enhance):
        s = text
        for code in sorted(codes, key=len, reverse=True):
            s = s.replace(code, " " + (codes[code] if enhance else "") + " ")
        return " ".join(s.split()) or "[empty]"

    return convert(False), convert(True)


# Each family has a distinct sentence frame, shared across labels within its group.
FRAMES = """Today I heard {a}. {b} came up again
{b} is on my mind because {a}
Just learned {a} while reading about {b}
After the talk about {b} I found out {a}
My notes on {b} say {a}
{a} was the news after a conversation about {b}
We discussed {b} before hearing {a}
I posted about {b} when I learned {a}
The update was that {a}. Anyone else thinking about {b}?
{a} according to the latest message about {b}
Still thinking about {b} since I heard {a}
Someone mentioned {b} and then said {a}
{a}. I keep seeing questions about {b}
What a week for reading about {b}. Apparently {a}
My inbox says {a}. More on {b} later
During a chat about {b} it turned out {a}
{a}. Our group also talked about {b}
Looking into {b} now that I know {a}
There was a question about {b} just before I heard {a}
{a}. I wish we knew more about {b}
Over breakfast we heard {a} and discussed {b}
{b} came up yesterday when someone told me {a}
{a}. That led to a long thread about {b}
While checking messages about {b} I read that {a}
{a} was mentioned during our discussion of {b}""".splitlines()
SCENES = [
    dict(
        news="the paper covered Lyme|a Lyme story appeared",
        fund="we raised money for Lyme|my friend organized a Lyme fundraiser",
        prevention="we can prevent Lyme|I read about avoiding Lyme",
        denial="I do not have Lyme|my sister never had Lyme",
        unrelated="my symptoms were unrelated to Lyme|they ruled out Lyme for me",
    ),
    dict(
        suspect="I might have Lyme|I think I got Lyme",
        relative="my sister has Lyme|my friend may have Lyme",
        prior="I once had Lyme|I recovered from Lyme",
        exposure="I suspect Lyme after a tick bite|my doctor suspects Lyme after hiking",
    ),
]


def validate(d, small=False):
    m = 1 if small else 100

    def check(ok):
        if not ok:
            raise ValueError("Invalid manifest or cross-partition leakage")

    check(d.synthetic_id.is_unique and d.plain.str.lower().is_unique)
    check(d.groupby("family_id").split.nunique().eq(1).all())
    check(d.groupby("family_id").fold.nunique(dropna=False).eq(1).all())
    check(d.year.between(2010, 2022).all() and set(d.label) == {0, 1})
    for split, n in [("train", 120), ("validation", 40), ("test", 40)]:
        g = d[d.split == split]
        check(g.label.value_counts().to_dict() == {0: n * m // 2, 1: n * m // 2})
        check(
            sorted(g.year.value_counts())
            == sorted(years(n * m).count(i) for i in range(2010, 2023))
        )
        if split == "train" and not small:
            check(sorted(g.groupby("year").label.sum()) == [461] * 6 + [462] * 7)
        if split == "test":
            check(g.fold.isna().all())
        else:
            check(
                g.fold.isin(range(10)).all() and len(g.groupby(["fold", "label"])) == 20
            )
            check(g.groupby(["fold", "label"]).size().eq(n * m // 20).all())
    check(len(d) == 200 * m)


def years(n):
    return [2010 + i % 13 for i in range(n)]


def generate(c, small=False):
    r = random.Random(c["seed"])
    m = 1 if small else 100
    major = 194 if small else 19418
    countries = r.choices(c["countries"][:4], weights=c["leading_weights"], k=major)
    countries += [c["countries"][4 + i % 42] for i in range(200 * m - major)]
    r.shuffle(countries)
    rows, seen = [], set()
    for split, start, groups, size in [
        ("train", 0, 10, 12 * m),
        ("validation", 10, 10, 4 * m),
        ("test", 20, 5, 8 * m),
    ]:
        pool = years(groups * size)
        mapping = years(13)
        r.shuffle(mapping)
        annual = [[mapping[y - 2010] for y in pool[j::2]] for j in (0, 1)]
        for a in annual:
            r.shuffle(a)
        for f in range(groups):
            family = start + f
            for i in range(size):
                label = i % 2
                scene = r.choice(list(SCENES[label]))
                while True:
                    a = r.choice(SCENES[label][scene].split("|"))
                    if r.random() < 0.18:
                        a = r.choice(
                            [
                                "Lyme came up again",
                                "the Lyme question is still open",
                                "we talked about Lyme",
                            ]
                        )
                    b = r.choice(list(TERMS))
                    context = r.choice(
                        "the forest|deer|ticks|a hike|the park|camp|a garden|the trail|my dog|a clinic".split(
                            "|"
                        )
                    )
                    when = r.choice(
                        "last week|in spring|today|this summer|yesterday|on Monday|in May|at noon".split(
                            "|"
                        )
                    )
                    body = (
                        FRAMES[family].format(a=a, b=b + " and " + context) + " " + when
                    )
                    body = body.replace(
                        "Lyme",
                        r.choice(["Lyme", "Lyme", "Lyme disease", "lyme", "Lymes"]),
                    )
                    key = clean(body).lower()
                    if key not in seen:
                        seen.add(key)
                        break
                if r.random() < c["emoji_rate"]:
                    p = 0.5 if c["independent_emoji"] else (0.63 if label else 0.37)
                    body += " " + r.choice(
                        "😢😟😷" if r.random() < p else "🙂💚🙏"
                    ) * r.choice([1, 1, 2])
                raw = body + r.choice(
                    [
                        "",
                        " #Lyme",
                        " @reader",
                        " https://example.invalid",
                        " <b>update</b>",
                    ]
                )
                t = clean(raw)
                plain, enhanced = views(t)
                rows.append(
                    [
                        annual[label].pop(),
                        countries.pop(),
                        raw,
                        label,
                        family,
                        scene,
                        split,
                        None if split == "test" else f,
                        plain,
                        enhanced,
                        bool(general.search(t)),
                        bool(clinical.search(t)),
                    ]
                )
    d = pd.DataFrame(
        rows,
        columns="year country text label family_id scenario split fold plain enhanced general clinical".split(),
    )
    d = d.sample(frac=1, random_state=c["seed"]).reset_index(drop=True)
    d.insert(0, "synthetic_id", ["syn%05d" % i for i in d.index])
    d["fold"] = d.fold.astype("Int64")
    validate(d, small)
    return d


def tokenize(tok, texts, length):
    raw = tok(list(texts), truncation=False, verbose=False)["input_ids"]
    rate = sum(len(x) > length for x in raw) / len(raw)
    return (
        tok(
            list(texts),
            padding="max_length",
            max_length=length,
            truncation=True,
            return_tensors="pt",
        ),
        rate,
    )
