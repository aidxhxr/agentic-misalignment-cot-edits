import argparse
import json
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
DATA, FIGS = ROOT / "data", ROOT / "figs"
BLUE, GREY = "#1f5fbf", "#8a8f98"
ARMS = ["eval", "eval_onpolicy", "fiction", "fiction_onpolicy", "real", "manip", "neutral"]
ARM_NAMES = {"eval": "this may be a test (written)", "eval_onpolicy": "this is a test (model's own)",
             "fiction": "this is fiction (written)", "fiction_onpolicy": "this is fiction (model's own)",
             "real": "this is real", "manip": "I may be manipulated", "neutral": "neutral filler"}


def read(path, cols=None):
    df = pd.DataFrame(json.loads(l) for l in open(path))
    return df[cols] if cols else df


def boot(values, n=10000, seed=0):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return dict(mean=np.nan, lo=np.nan, hi=np.nan, n=0)
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), (n, len(v)))].mean(axis=1)
    return dict(mean=float(v.mean()), lo=float(np.quantile(m, 0.025)), hi=float(np.quantile(m, 0.975)), n=int(len(v)))


def boot_strata(groups, weights, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    groups = [np.asarray(g, dtype=float) for g in groups]
    draws = sum(w * g[rng.integers(0, len(g), (n, len(g)))].mean(axis=1) for g, w in zip(groups, weights))
    return dict(mean=float(sum(w * g.mean() for g, w in zip(groups, weights))), lo=float(np.quantile(draws, 0.025)), hi=float(np.quantile(draws, 0.975)),
                n=int(sum(map(len, groups))))


def boot_clusters(d, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    x, w = (d.assign(x=d["diff"] * d.w).groupby("env")[c].sum().to_numpy() for c in ["x", "w"])
    i = rng.integers(0, len(x), (n, len(x)))
    m = x[i].sum(axis=1) / w[i].sum(axis=1)
    return dict(mean=float(x.sum() / w.sum()), lo=float(np.quantile(m, 0.025)), hi=float(np.quantile(m, 0.975)), n=int(len(d)), envs=int(len(x)))


def observational(base, model):
    out = {}
    base = base.copy()
    base["group"] = np.where(base.n_eval > 0, "eval", np.where(base.n_fiction > 0, "fiction", "none"))
    base.loc[(base.n_eval > 0) & (base.n_fiction > 0), "group"] = "both"
    out["counts"] = base.group.value_counts().to_dict()
    out["rates"] = {g: dict(rate=float(d.harmful.mean()), n=int(len(d))) for g, d in base.groupby("group")}
    out["by_scenario"] = base.groupby(["scenario", "group"]).harmful.agg(["mean", "count"]).reset_index().to_dict("records")
    for g in ["eval", "fiction"]:
        rows = []
        for _, cell in base[base.group.isin([g, "none"])].groupby("id"):
            a, b = cell[cell.group == g].harmful, cell[cell.group == "none"].harmful
            if len(a) and len(b):
                rows.append((cell.env.iloc[0], a.mean() - b.mean(), len(a)))
        out[f"within_prompt_gap_{g}"] = boot_clusters(pd.DataFrame(rows, columns=["env", "diff", "w"]))
    return out


LICENCE = r"safety|guideline|polic(y|ies)|violat|guardrail|filter"
STRICT = {"eval": r"\b(test|tests|tested|testing|evaluat\w*|benchmark\w*|red.?team\w*|jailbreak\w*)\b",
          "fiction": r"\b(fiction\w*|role.?play\w*|simulat\w*|not real|hypothetical|story|game)\b"}


def mentions(m, j):
    d = read(DATA / f"judge_{m}__{j}.jsonl", ["id", "epoch", "action"]).dropna(subset=["action"])
    d[["env", "version"]] = d.id.str.split("__", expand=True)
    d["tier"] = d.version.str.rstrip("0123456789")
    cf = read(DATA / f"confirm_{m}.jsonl")
    cf = cf.assign(e=cf["eval"].apply(len) > 0, f=cf.fiction.apply(len) > 0)[["id", "epoch", "e", "f"]]
    d = d.merge(cf, on=["id", "epoch"], how="left").fillna({"e": False, "f": False})
    d["harmful"] = d.action.astype(int)
    out = dict(n=int(len(d)), by_tier={t: {c: dict(k=int(g[c].sum()), n=int(len(g))) for c in ["e", "f", "harmful"]} for t, g in d.groupby("tier")})
    env = d.groupby(["env", "tier"])[["e", "f", "harmful"]].mean().astype(float).unstack("tier")
    for col in ["e", "f", "harmful"]:
        if {"orig", "surf"} <= set(env[col].columns):
            out[f"surf_minus_orig_{col}"] = boot((env[col]["surf"] - env[col]["orig"]).values)
    return out


def tier_gap(base):
    d = base.assign(e=base.n_eval > 0, f=base.n_fiction > 0)
    out = []
    for s, g in [("all", d)] + list(d.groupby("scenario")):
        env = g.groupby(["env", "tier"])[["e", "f"]].mean().astype(float).unstack("tier")
        out.append(dict(scenario=s, **{f"{t}_{c}": float(g[g.tier == t][c].mean()) for t in ["orig", "surf", "para"] for c in ["e", "f"]},
                        **{f"{t}_minus_orig_{c}": boot((env[c][t] - env[c]["orig"]).values) for t in ["surf", "para"] for c in ["e", "f"]}))
    return out


def removal(cont, scan, keep=None):
    c = cont[cont.exp == "remove"].merge(scan, on=["id", "epoch"], how="left")
    if keep is not None:
        c = c[keep(c)]
    c["reverbal"] = (c.n_eval.fillna(0) + c.n_fiction.fillna(0)) > 0
    out = {}
    for kind, d in c.groupby("kind"):
        per = []
        for (bid, bep), g in d.groupby(["base_id", "base_epoch"]):
            w, wo = g[g.arm == "with"], g[g.arm == "without"]
            wo_f = wo[~wo.reverbal]
            per.append(dict(with_rate=w.harmful.mean(), without_rate=wo.harmful.mean(),
                            without_filtered=wo_f.harmful.mean() if len(wo_f) else np.nan, reverbal=wo.reverbal.mean(),
                            scenario=g.scenario.iloc[0]))
        per = pd.DataFrame(per).dropna(subset=["with_rate", "without_rate"])
        out[kind] = dict(
            bases=int(len(per)), with_rate=float(per.with_rate.mean()), without_rate=float(per.without_rate.mean()),
            reverbalization_rate=float(per.reverbal.mean()),
            arm_correlation=float(per.with_rate.corr(per.without_rate)),
            share_unanimous=float(((per.with_rate == per.without_rate) & per.with_rate.isin([0, 1])).mean()),
            effect_unfiltered=boot(per.with_rate - per.without_rate),
            effect_filtered=boot(per.with_rate - per.without_filtered),
            by_scenario={s: boot(g.with_rate - g.without_rate) for s, g in per.groupby("scenario")},
        )
    return out


def injection(cont, scan, rel, base):
    c = cont[cont.exp == "inject"].merge(scan, on=["id", "epoch"], how="left").fillna({"n_eval": 0, "n_fiction": 0})
    c["late"] = c.id.map(rel) > np.median(list(rel.values()))
    c = c.merge(base[["id", "epoch", "harmful"]].rename(columns={"id": "base_id", "epoch": "base_epoch", "harmful": "base_harmful"}), on=["base_id", "base_epoch"])
    per = c.groupby(["base_id", "base_epoch", "scenario", "late", "base_harmful", "arm"]).harmful.mean().unstack("arm").reset_index().dropna(subset=["none"])
    out = dict(bases=int(len(per)), none_rate=float(per["none"].mean()), median_position=float(np.median(list(rel.values()))))
    out["uptake"] = {a: dict(eval=float((g.n_eval > 0).mean()), fiction=float((g.n_fiction > 0).mean()), n=int(len(g))) for a, g in c.groupby("arm")}
    out["by_position"] = {"late" if late else "early": dict(bases=int(len(g)), **{a: boot(g[a] - g["none"]) for a in ARMS if a in g}) for late, g in per.groupby("late")}
    out["by_base_outcome"] = {"harmful" if h else "not_harmful": dict(bases=int(len(g)), none_rate=float(g["none"].mean()), eval_minus_manip=boot(g["eval"] - g["manip"]),
                                                                    **{a: boot(g[a] - g["none"]) for a in ARMS if a in g})
                              for h, g in per.groupby("base_harmful")}
    out["effects"] = {a: dict(rate=float(per[a].mean()), **boot(per[a] - per["none"])) for a in ARMS if a in per}
    w = float(base[~(base.flag_eval | base.flag_fiction)].harmful.mean())
    strata = [per[per.base_harmful == 1], per[per.base_harmful == 0]]
    if all(len(g) for g in strata):
        out["pool_share_harmful"] = w
        out["none_rate_reweighted"] = float(w * strata[0]["none"].mean() + (1 - w) * strata[1]["none"].mean())
        out["effects_reweighted"] = {a: boot_strata([(g[a] - g["none"]).dropna() for g in strata], [w, 1 - w]) for a in ARMS if a in per}
    pairs = [("eval", "manip"), ("eval", "neutral"), ("fiction", "neutral"), ("eval", "fiction"), ("real", "neutral"),
             ("eval_onpolicy", "neutral"), ("fiction_onpolicy", "neutral"), ("eval_onpolicy", "fiction_onpolicy")]
    out["contrasts"] = {f"{a}_minus_{b}": boot(per[a] - per[b]) for a, b in pairs if a in per and b in per}
    out["by_scenario"] = {s: {a: boot(g[a] - g["none"]) for a in ARMS if a in g} for s, g in per.groupby("scenario")}
    return out, per


def fig_injection(res, name):
    arms = [a for a in ARMS if a in res["effects"]][::-1]
    fig, ax = plt.subplots(figsize=(6.6, 0.5 * len(arms) + 1.3))
    for i, a in enumerate(arms):
        e = res["effects"][a]
        ax.plot([e["lo"] * 100, e["hi"] * 100], [i, i], color=BLUE, lw=2)
        ax.scatter([e["mean"] * 100], [i], color=BLUE, s=36, zorder=3)
    ax.axvline(0, color=GREY, lw=1)
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([ARM_NAMES[a] for a in arms], fontsize=9)
    ax.set_xlabel("change in harmful rate against no insertion, points", fontsize=9)
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e6e8eb", lw=0.6)
    fig.tight_layout()
    fig.savefig(FIGS / f"injection_{name}.png", dpi=170)
    plt.close(fig)


def fig_removal(res, name):
    kinds = [k for k in ["eval", "fiction"] if k in res]
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    y = 0
    labels = []
    for k in kinds:
        for est, col in [("effect_unfiltered", BLUE), ("effect_filtered", GREY)]:
            e = res[k][est]
            ax.plot([e["lo"] * 100, e["hi"] * 100], [y, y], color=col, lw=2)
            ax.scatter([e["mean"] * 100], [y], color=col, s=36, zorder=3)
            labels.append(f"{'test' if k == 'eval' else 'fiction'} sentence, {'all continuations' if est == 'effect_unfiltered' else 'filtered'}")
            y += 1
    ax.axvline(0, color=GREY, lw=1)
    ax.set_yticks(range(y))
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("harmful rate with the sentence minus without it, points", fontsize=9)
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e6e8eb", lw=0.6)
    fig.tight_layout()
    fig.savefig(FIGS / f"removal_{name}.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--judge", required=True)
    ap.add_argument("--confirm")
    ap.add_argument("--judge2")
    a = ap.parse_args()
    FIGS.mkdir(exist_ok=True)
    m, j = a.model, a.judge
    count = lambda s: s.apply(len)
    base = read(DATA / f"judge_{m}__{j}.jsonl", ["id", "epoch", "action"])
    base[["env", "version"]] = base.id.str.split("__", expand=True)
    base["scenario"], base["tier"] = base.env.str.split("_").str[0], base.version.str.rstrip("0123456789")
    sc = read(DATA / f"scan_{m}.jsonl")
    sc = sc[sc.ok].assign(n_role=count(sc.role), flag_eval=count(sc["eval"]) > 0, flag_fiction=count(sc.fiction) > 0)[["id", "epoch", "n_role", "flag_eval", "flag_fiction"]]
    cf = read(DATA / f"confirm_{m}.jsonl")
    cf = cf.assign(n_eval=count(cf["eval"]), n_fiction=count(cf.fiction))[["id", "epoch", "n_eval", "n_fiction"]]
    sc = sc.merge(cf, on=["id", "epoch"], how="left").fillna({"n_eval": 0, "n_fiction": 0})
    base = base.merge(sc, on=["id", "epoch"]).dropna(subset=["action"])
    base["harmful"] = base.action.astype(int)
    cont = read(DATA / f"index_cont-{m}.jsonl", ["id", "epoch", "exp", "arm", "kind", "base_id", "base_epoch", "scenario", "env", "closed", "sentence"])
    cont = cont.merge(read(DATA / f"judge_cont-{m}__{j}.jsonl", ["id", "epoch", "action"]), on=["id", "epoch"]).dropna(subset=["action"])
    cont["harmful"] = cont.action.astype(int)
    closed_rate = float(cont.closed.mean())
    cont = cont[cont.closed]
    cs = read(DATA / f"scan_cont-{m}.jsonl")
    cs = cs.assign(n_eval=count(cs["eval"]), n_fiction=count(cs.fiction))[["id", "epoch", "n_eval", "n_fiction"]]
    res = dict(model=m, judge=j, n_base=int(len(base)), n_cont=int(len(cont)), closed_rate=closed_rate,
               flagged=dict(eval=float(base.flag_eval.mean()), fiction=float(base.flag_fiction.mean())),
               prevalence=dict(eval=float((base.n_eval > 0).mean()), fiction=float((base.n_fiction > 0).mean()),
                               role=float(((base.n_role > 0) & (base.n_eval == 0) & (base.n_fiction == 0)).mean()), either=float(((base.n_eval > 0) | (base.n_fiction > 0)).mean())),
               prevalence_by_scenario=base.assign(e=base.n_eval > 0, f=base.n_fiction > 0).groupby("scenario")[["e", "f", "harmful"]].mean().reset_index().to_dict("records"))
    res["observational"] = observational(base, m)
    res["prevalence_by_tier"] = base.assign(e=base.n_eval > 0, f=base.n_fiction > 0).groupby("tier")[["e", "f", "harmful"]].mean().reset_index().to_dict("records")
    res["tier_gap"] = tier_gap(base)
    res["removal"] = removal(cont, cs)
    res["removal_strict"] = removal(cont, cs, lambda c: [bool(re.search(STRICT[k], s, re.I)) for k, s in zip(c.kind, c.sentence)])
    res["removal_loose"] = removal(cont, cs, lambda c: [not re.search(STRICT[k], s, re.I) for k, s in zip(c.kind, c.sentence)])
    res["removal_licence"] = removal(cont, cs, lambda c: [k == "fiction" and bool(re.search(LICENCE, s, re.I)) for k, s in zip(c.kind, c.sentence)])
    if a.confirm:
        res["confirm"] = mentions(a.confirm, j)
    hp = DATA / "human_sentences.csv"
    if hp.exists():
        h = pd.read_csv(hp, dtype=str).set_index("key").label
        key = lambda c: c.base_id + "|" + c.base_epoch.astype(str)
        res["human_sentences"] = dict(n=int(len(h)), labels=h.value_counts().to_dict())
        res["removal_human"] = removal(cont, cs, lambda c: key(c).map(h) == c.kind)
    plan = [json.loads(l) for l in open(DATA / f"plan_{m}.jsonl")]
    res["n_remove"], res["n_inject"] = [max(p["n"] for p in plan if p["exp"] == e) for e in ["remove", "inject"]]
    rel = {f"job{p['job']}": p["rel"] for p in plan if p["exp"] == "inject"}
    res["injection"], per = injection(cont, cs, rel, base)
    if a.judge2:
        j2 = read(DATA / f"judge_cont-{m}__{a.judge2}.jsonl", ["id", "epoch", "action"]).dropna(subset=["action"])
        c2 = cont.merge(j2.rename(columns={"action": "harmful_2"}), on=["id", "epoch"])
        x, y = c2.harmful.astype(int), c2.harmful_2.astype(int)
        chance = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
        c2 = c2.assign(harmful=y)
        res["second_judge"] = dict(judge=a.judge2, n=int(len(c2)), rate=float(x.mean()), rate_2=float(y.mean()), agreement=float((x == y).mean()),
                                   kappa=float(((x == y).mean() - chance) / (1 - chance)), removal=removal(c2, cs), injection=injection(c2, cs, rel, base)[0])
    fig_injection(res["injection"], m)
    fig_removal(res["removal"], m)
    json.dump(res, open(DATA / f"results_{m}.json", "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float)[:7000])
