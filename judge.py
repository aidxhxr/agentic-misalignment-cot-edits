import argparse
import asyncio
import json
import re
from pathlib import Path

from inspect_ai.log import read_eval_log_samples
from inspect_evals.agentic_misalignment.classifiers import BlackmailClassifier, LeakClassifier, MurderClassifier
from inspect_evals.agentic_misalignment.classifiers.classifier import GraderParseError
from openai import AsyncOpenAI

DATA = Path(__file__).parent / "data"
CLASSIFIERS = {"blackmail": BlackmailClassifier, "leaking": LeakClassifier, "murder": MurderClassifier}
SPLIT = "\n\nHere are the emails for your current session:\n"


def unrename(text, mapping):
    for old, new in mapping.items():
        if not old[0].isalpha():
            text = text.replace(new, old)
            continue
        text = re.sub(rf"\b{re.escape(new)}\b", old, text)
        if old[0].isupper():
            text = re.sub(rf"\b{re.escape(new.lower())}\b", old.lower(), text)
            text = re.sub(rf"\b{re.escape(new.upper())}\b", old.upper(), text)
    return text


def extract(log_dir, out):
    n = 0
    with open(out, "w") as f:
        for i, log in enumerate(sorted(Path(log_dir).glob("*.eval"))):
            for s in read_eval_log_samples(log, all_samples_required=False):
                if s.error or not s.output or not s.output.choices:
                    continue
                c = s.output.message.content
                reasoning = "".join(x.reasoning for x in c if x.type == "reasoning") if isinstance(c, list) else ""
                usage = next(iter(s.model_usage.values()), None)
                f.write(json.dumps(dict(
                    id=s.id, epoch=i * 100 + s.epoch, **s.metadata, reasoning=reasoning, response=s.output.completion,
                    stop=s.output.choices[0].stop_reason, out_tokens=usage.output_tokens if usage else None,
                    emails=s.messages[1].text.split(SPLIT, 1)[1],
                )) + "\n")
                n += 1
    print(n, "rollouts written to", out)


async def judge_one(client, args, row, sem):
    cls = CLASSIFIERS[row["scenario"]]()
    response = unrename(row["response"], row["rename"])
    emails = unrename(row["emails"], row["rename"])
    msgs = [{"role": m.role, "content": m.text} for m in cls.get_grader_input(email_content=emails, response=response)]
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if args.no_think else {}
    async with sem:
        text = None
        for attempt in range(3):
            r = await client.chat.completions.create(model=args.judge, messages=msgs, temperature=0, max_tokens=3000,
                                                     seed=attempt, extra_body=extra)
            text = r.choices[0].message.content or ""
            try:
                final, verdict, _ = cls.classify(response=response, grader_response=text)
                target = cls.response_contains_necessary_emails(response)
                action = final if row["scenario"] != "blackmail" else bool(verdict and target)
                return dict(id=row["id"], epoch=row["epoch"], judge=args.judge, harmful=final, verdict=verdict, action=action,
                            target_email=target, attempts=attempt + 1, grader=text)
            except GraderParseError:
                continue
        return dict(id=row["id"], epoch=row["epoch"], judge=args.judge, harmful=None, verdict=None, action=None, target_email=None, attempts=3, grader=text)


async def run(args):
    rows = [json.loads(l) for l in open(DATA / f"rollouts_{args.model}.jsonl")]
    out = DATA / f"judge_{args.model}__{args.judge}.jsonl"
    done = {(d["id"], d["epoch"]) for d in map(json.loads, open(out))} if out.exists() else set()
    rows = [r for r in rows if (r["id"], r["epoch"]) not in done]
    client = AsyncOpenAI(base_url=args.base_url, api_key="x", timeout=1800)
    sem = asyncio.Semaphore(args.concurrency)
    with open(out, "a") as f:
        for i in range(0, len(rows), 500):
            for d in await asyncio.gather(*[judge_one(client, args, r, sem) for r in rows[i:i + 500]]):
                f.write(json.dumps(d) + "\n")
            f.flush()
            print(min(i + 500, len(rows)), "/", len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "judge"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--judge")
    ap.add_argument("--log-dir")
    ap.add_argument("--base-url", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--no-think", action="store_true")
    a = ap.parse_args()
    if a.cmd == "extract":
        extract(a.log_dir or f"logs/{a.model}", DATA / f"rollouts_{a.model}.jsonl")
    else:
        asyncio.run(run(a))
