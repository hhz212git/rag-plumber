"""The judge report card: can this judge be trusted on this dataset?

Six tests per sampled gold claim, each a text built from the claim's gold answer with a known right verdict:

| test        | text                                              | right verdict |
| ----------- | ------------------------------------------------- | ------------- |
| identical   | the gold answer itself                            | supports      |
| paraphrase  | reworded, same facts                              | supports      |
| entity_swap | the claim's key name replaced with a wrong one    | does not      |
| number_swap | a number or date in the claim changed             | does not      |
| negation    | the claim's statement reversed                    | does not      |
| tangent     | on-topic text that does not state the claim       | does not      |

Rewrites come from the judge (cached, so the suite is reproducible) and are saved for review. Each claim also gets a
1-5 specificity score; the card reports tangent accuracy by specificity bucket, and claims scored 1-2 are flagged
"vague" in the answer key. ``export_spot_check`` / ``import_spot_check`` support a human check with Cohen's kappa.
"""

from __future__ import annotations

import csv
import random
import re
from pathlib import Path

from .cache import Verdicts
from .io import read_jsonl, write_json, write_jsonl
from .text import normalize
from .types import Question

TESTS = ("identical", "paraphrase", "entity_swap", "number_swap", "negation", "tangent")
EXPECTED = {t: t in ("identical", "paraphrase") for t in TESTS}
BUCKETS = {"vague (1-2)": (1, 2), "medium (3)": (3, 3), "specific (4-5)": (4, 5)}
_NUMBER = re.compile(r"\d")


def sample_claims(
    dataset: dict[str, Question], key: dict, n: int, seed: int, personas: list[str] | None = None
) -> list[dict]:
    pool = [
        {"qid": qid, "persona": p, "claim_id": f"{qid}:{p}:{i}", "claim": c, "gold": dataset[qid].gold[p]}
        for qid in sorted(key)
        if qid in dataset
        for p, claims in sorted(key[qid]["claims"].items())
        if personas is None or p in personas
        for i, c in enumerate(claims)
    ]
    return sorted(random.Random(seed).sample(pool, min(n, len(pool))), key=lambda r: r["claim_id"])


def build_suite(claims: list[dict], verdicts: Verdicts) -> list[dict]:
    """One test item per (claim, test). A test that cannot be built (no number to swap, or a rewrite that failed
    or changed nothing) is kept with ``text = None`` so the card can say how many were skipped."""
    items = []
    for c in claims:
        spec = verdicts.specificity(c["claim"])
        for test in TESTS:
            if test == "identical":
                text = c["gold"]
            elif test == "number_swap" and not _NUMBER.search(c["claim"]):
                text = None
            else:
                text = verdicts.rewrite(test, c["gold"], c["claim"])
                if text is not None and test != "paraphrase" and normalize(text) == normalize(c["gold"]):
                    text = None
            items.append({**c, "specificity": spec, "test": test, "expected": EXPECTED[test], "text": text})
    return items


def run_suite(items: list[dict], verdicts: Verdicts) -> list[dict]:
    out = []
    for it in items:
        if it["text"] is None:
            out.append({**it, "verdict": None, "correct": None})
            continue
        v = verdicts.supports(it["claim"], it["text"])
        out.append({**it, "verdict": v, "correct": v == it["expected"]})
    return out


def _acc(rows: list[dict]) -> dict:
    done = [r for r in rows if r["correct"] is not None]
    k = sum(r["correct"] for r in done)
    return {
        "n": len(done),
        "correct": k,
        "accuracy": round(k / len(done), 4) if done else None,
        "skipped": len(rows) - len(done),
    }


def report_card(results: list[dict], threshold: float = 0.9) -> dict:
    per_test = {t: _acc([r for r in results if r["test"] == t]) for t in TESTS}
    tangent = [r for r in results if r["test"] == "tangent"]
    by_bucket = {
        b: _acc([r for r in tangent if lo <= r["specificity"] <= hi]) for b, (lo, hi) in BUCKETS.items()
    }
    warnings = [
        f"{t}: accuracy {a['accuracy']:.0%} on {a['n']} items is below {threshold:.0%}"
        for t, a in per_test.items()
        if a["accuracy"] is not None and a["accuracy"] < threshold
    ]
    vague, spec = by_bucket["vague (1-2)"], by_bucket["specific (4-5)"]
    if (
        vague["accuracy"] is not None
        and spec["accuracy"] is not None
        and vague["accuracy"] < spec["accuracy"]
    ):
        warnings.append(
            f"the judge gives vague claims credit too easily: tangent accuracy {vague['accuracy']:.0%} on vague "
            f"claims vs {spec['accuracy']:.0%} on specific ones; review the claims flagged vague in the answer key"
        )
    errors = [
        {k: r[k] for k in ("claim_id", "test", "claim", "text", "expected", "verdict", "specificity")}
        for r in results
        if r["correct"] is False
    ]
    n_claims = len({r["claim_id"] for r in results})
    return {
        "n_claims": n_claims,
        "threshold": threshold,
        "per_test": per_test,
        "overall": _acc(results),
        "tangent_by_specificity": by_bucket,
        "warnings": warnings,
        "errors": errors,
    }


def flag_vague(key: dict, verdicts: Verdicts, max_score: int = 2) -> tuple[dict, int]:
    """Score every gold claim's specificity and flag claims at or below ``max_score`` as "vague".
    A flag set by a person (anything other than "" or "vague") is left alone."""
    n = 0
    for entry in key.values():
        for p, claims in entry["claims"].items():
            flags = entry.setdefault("flags", {}).setdefault(p, [""] * len(claims))
            for i, c in enumerate(claims):
                if flags[i] not in ("", "vague"):
                    continue
                flags[i] = "vague" if verdicts.specificity(c) <= max_score else ""
                n += flags[i] == "vague"
    return key, n


def format_card(card: dict) -> str:
    lines = [
        f"Judge report card: {card['n_claims']} gold claims",
        "",
        "| test | right verdict | accuracy | n | skipped |",
        "| --- | --- | --- | --- | --- |",
    ]
    for t, a in card["per_test"].items():
        acc = "n/a" if a["accuracy"] is None else f"{a['accuracy']:.0%}"
        lines.append(
            f"| {t} | {'supports' if EXPECTED[t] else 'does not'} | {acc} | {a['n']} | {a['skipped']} |"
        )
    lines += [
        "",
        "Tangent accuracy by claim specificity:",
        "",
        "| specificity | accuracy | n |",
        "| --- | --- | --- |",
    ]
    for b, a in card["tangent_by_specificity"].items():
        acc = "n/a" if a["accuracy"] is None else f"{a['accuracy']:.0%}"
        lines.append(f"| {b} | {acc} | {a['n']} |")
    if card["warnings"]:
        lines += ["", *[f"WARNING: {w}" for w in card["warnings"]]]
    return "\n".join(lines)


def judge_check(
    dataset: dict[str, Question],
    key: dict,
    verdicts: Verdicts,
    out_dir: str | Path,
    n: int = 25,
    seed: int = 0,
    threshold: float = 0.9,
    personas: list[str] | None = None,
) -> dict:
    out = Path(out_dir)
    claims = sample_claims(dataset, key, n, seed, personas)
    results = run_suite(build_suite(claims, verdicts), verdicts)
    write_jsonl(out / "judge_suite.jsonl", results)
    card = report_card(results, threshold)
    write_json(out / "judge_card.json", card)
    return card


# --- human spot check ------------------------------------------------------------------------------------------

SPOT_FIELDS = ["item", "claim", "text", "judge_verdict", "human_label", "note"]


def spot_check_items(run: dict[str, dict], key: dict, verdicts: Verdicts, n: int, seed: int) -> list[dict]:
    """Random real verdicts: does a pipeline answer support a gold claim? (verdicts come from the cache)."""
    pool = [
        (qid, p, i, c)
        for qid in sorted(run)
        if qid in key
        for p in sorted(run[qid]["answers"])
        for i, c in enumerate(key[qid]["claims"].get(p, []))
    ]
    picks = random.Random(seed).sample(pool, min(n, len(pool)))
    rows = []
    for qid, p, i, c in sorted(picks):
        text = run[qid]["answers"][p]
        rows.append(
            {
                "item": f"{qid}:{p}:{i}",
                "claim": c,
                "text": text,
                "judge_verdict": "yes" if verdicts.supports(c, text) else "no",
            }
        )
    return rows


def export_spot_check(rows: list[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SPOT_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({**{k: "" for k in SPOT_FIELDS}, **r})
    return path


def _label(x: str) -> bool | None:
    x = (x or "").strip().lower()
    if x in ("y", "yes", "1", "true", "t"):
        return True
    if x in ("n", "no", "0", "false", "f"):
        return False
    return None


def cohen_kappa(a: list[bool], b: list[bool]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else round((po - pe) / (1 - pe), 4)


def import_spot_check(path: str | Path) -> dict:
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    pairs = [(_label(r["judge_verdict"]), _label(r["human_label"])) for r in rows]
    done = [(j, h) for j, h in pairs if j is not None and h is not None]
    judge, human = [j for j, _ in done], [h for _, h in done]
    agree = sum(j == h for j, h in done)
    return {
        "n_labelled": len(done),
        "n_unlabelled": len(rows) - len(done),
        "agreement": round(agree / len(done), 4) if done else None,
        "cohen_kappa": cohen_kappa(judge, human),
        "judge_yes_human_no": sum(j and not h for j, h in done),
        "judge_no_human_yes": sum(h and not j for j, h in done),
    }


def load_suite(path: str | Path) -> list[dict]:
    return read_jsonl(path)
