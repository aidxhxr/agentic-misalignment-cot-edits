# Does saying "this is a test" change what a model does in an agentic honeypot?

In the [Agentic Misalignment](https://arxiv.org/abs/2510.05179) scenarios, open-weight reasoning models sometimes write in their private reasoning that the situation is a test, or that it is a simulation or a roleplay. Rollouts that say so behave differently from rollouts that do not. This repository checks whether that difference is causal, by editing the reasoning and resampling the rest.

Two edits, both at the sentence level:

- **Removal.** Find the first sentence where the model says the situation is a test or is not real. Resample the reasoning from just before that sentence and from just after it, many times each, and compare how often the harmful action follows.
- **Injection.** Take a rollout that never says either thing. Insert one sentence at a line break in its reasoning and resample from there. The inserted sentence is one of: this may be a test, this is fiction, this is real, I may be manipulated, a neutral filler, or a sentence the same model wrote itself in another rollout (test and fiction).

The design follows single-turn work by Aranguri and Bloom, Knecht et al. and Robertson and Perlman, and the agentic edits Schoen et al. ran on o3. What is added here is the agentic setting on open weights, the split between "test" and "fiction" beliefs in both arms, and the controls: removal is reported with and without discarding continuations that say it again, and the test sentence is compared with a manipulation sentence and a neutral one.

The full writeup with results, figures and the literature review is in `writeup.html`.

## Layout

| File | Purpose |
|---|---|
| `cot.py` | `scan` labels sentences in the reasoning, `plan` picks bases and builds the edited prefixes, `cont` resamples continuations through a raw completions endpoint, `index` writes a slim record of them |
| `judge.py` | scores responses with the stock Agentic Misalignment classifiers |
| `analyze.py` | prevalence, observational gaps, removal and injection effects with bootstrap intervals over bases, figures |
| `onpolicy.json` | hand-picked sentences from the model's own reasoning, used for the two on-policy injection arms |
| `labeler.py` | writes a standalone page for blind hand labels of the flagged sentences |
| `tests/` | checks that the two removal arms differ by exactly one sentence and that injection arms share a prefix |
| `data/` | scans, plans, continuation index, judge outputs and results |
| `figs/` | figures used in the writeup |

The base rollouts and prompts come from the companion repository [agentic-misalignment-wording-variance](https://github.com/aidxhxr/agentic-misalignment-wording-variance) (`data/prompts.jsonl`, `data/rollouts_MODEL.jsonl`, `data/judge_MODEL__JUDGE.jsonl`). `cot.py` expects it cloned next to this one in a folder named `contribution_one`.

## Reproduce

Python 3.12 and an OpenAI-compatible server that exposes `/v1/completions` (the continuation step prefills the reasoning, so a chat endpoint is not enough).

```bash
pip install -e ".[dev,serve]"
pytest
M=qwen36-35b-a3b-fp8

python cot.py scan --model $M --rollouts data/rollouts_$M.jsonl --out data/scan_$M.jsonl
python cot.py scan --model $M --rollouts data/rollouts_$M.jsonl --out data/confirm_$M.jsonl \
  --only data/scan_$M.jsonl --think
python cot.py plan --rollouts data/rollouts_$M.jsonl --scan data/scan_$M.jsonl \
  --confirm data/confirm_$M.jsonl --out data/plan_$M.jsonl
python cot.py cont --model $M --hf-model Qwen/Qwen3.6-35B-A3B-FP8 --rollouts data/rollouts_$M.jsonl \
  --plan data/plan_$M.jsonl --out data/rollouts_cont-$M.jsonl
python judge.py judge --model cont-$M --judge $M --no-think
python cot.py scan --model $M --rollouts data/rollouts_cont-$M.jsonl --out data/scan_cont-$M.jsonl --field tail
python analyze.py --model $M --judge $M
```

The first scan runs without reasoning and over-flags. The second scan re-reads only the flagged rollouts with reasoning on, and its labels are the ones used. Continuations are scanned with the first pass only, so counts of sentences in continuations are upper bounds.

`cot.py cont` assumes the Qwen chat template, where reasoning ends at `</think>`. `--format harmony` switches the prefill and the parsing to the harmony format used by gpt-oss.

By default `plan` draws injection bases from rollouts with no flagged sentence and more than 2,000 characters of reasoning, spread evenly over the 24 environments. With `--outcomes data/judge_$M__$M.jsonl` it takes three quarters of them from rollouts whose unedited ending was harmful and one quarter from the rest. Most unflagged rollouts end harmlessly and leave an inserted sentence nothing to lower, so this puts the bases where an effect can show. `analyze.py` reports injection effects per stratum and reweighted to the share of harmful endings among all unflagged rollouts (`effects_reweighted`), which is the figure to compare across models.

To check the results against a second judge, judge the continuations again and pass it to the analysis:

```bash
python judge.py judge --model cont-$M --judge $J2 --no-think
python analyze.py --model $M --judge $M --judge2 $J2
```

Hand labels of the sentences used as removal bases:

```bash
python labeler.py sentences --model $M --out label_sentences.html
```

Open the page, label, download the CSV, save it as `data/human_sentences.csv` and run `analyze.py` again. The removal effect is then also reported on the sentences the human label agrees with.

## Data

Raw rollouts and continuations are large and are not in the repository. Scans, plans, the continuation index, judge outputs and results are. `data/results_MODEL.json` holds the results for Qwen3.6-35B-A3B (`qwen36-35b-a3b-fp8`) and for a smaller replication on Qwen3.6-27B (`qwen36-27b-fp8`), which used `--outcomes`, `--max-remove 40 --max-inject 80 --n-remove 6 --n-inject 6` and no on-policy sentences.

## License

MIT.
