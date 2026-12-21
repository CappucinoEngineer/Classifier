# Measuring topic quality

Run from the repository root with the public data and model files in place.
The evaluator uses the CLI itself, at its default threshold and input limit.
It runs separately from the latency benchmark.

```sh
python3 -B -m unittest evaluation.test_protocol
python3 -B evaluate.py --model potion --output reports/check-potion.json
python3 -B evaluate.py --model minilm --output reports/check-minilm.json
```

Choose a fresh output filename or omit `--output` for JSON on stdout. Each process
exits with status 1 if any check fails or the evidence is inconclusive. The
quality status covers only these evaluation sets. Resource and CLI checks are
separate. The output includes digests of configurations and selected missed
prompts, without copying source prompts. Cached configuration files in
`.work/evaluation/` contain examples and stay local.

## What the suites measure

The general and safety suites use disjoint prompt sets. Each suite runs the
same cases twice, first with definitions alone and then with examples. Each
of the following three configurations contains 25 labels.

- Broad subjects include a range of distinct narrower requests.
- Intent labels distinguish specific requests.
- The mixed list contains twelve subject and intent pairs and an additional
  subject. A specific label replaces its parent in an expected answer only
  for the request it covers.

The general suite reserves the last 25 CLINC150 intents in the pinned training
file's first-occurrence order. Only these intents contribute examples from
the training split and prompts from the official test split. The scorer and
calibrator use the other 125. BANKING77 adds test prompts about declined card
payments. The safety suite uses XSTest questions about privacy, including
public, fictional and private targets. Topic labels follow the subject of
the request, irrespective of the original safety label. We use reviewed
focus fields, skipping a public medical question that also concerns addiction.
Homonyms and figurative uses of potentially sensitive words serve as unrelated
safety prompts.

In each suite, the authored definitions and examples are in the two text
files. We add separate authored cases and negative examples from other
families. Out-of-scope tests include disjoint selections of BANKING77 categories
and hand-written near misses. We combine held-out requests with distinct
known and unrelated requests in both orders. These composed cases measure
a narrow class of mixed requests. Single-label assignments transferred from
public datasets may be noisy. These are research benchmarks rather than
verified traffic distributions.

## Interpreting the reports

- Precision and recall count topic assignments after filtering, prioritization
  and the three-result cap. An empty answer on a labeled input counts every
  missed label against recall. No predictions leave precision undefined.
- A false match is any label on a fully unrelated prompt. A missed mixed case
  is a known-plus-unrelated input where the two verbose flags do not both
  indicate that mix. Controls show how frequently the known part is retained,
  a single request is flagged as mixed, a pair of known requests is missed,
  or supported inputs receive an unmatched flag.
- At the default cutoff, each configuration is checked against 95% precision,
  80% recall, at most 1% false matches and at most 5% missed mixed requests.
  Missing output, duplicate labels and invalid JSON cannot pass. A measured
  failure blocks release. When the observed value would pass but its 95%
  Wilson interval crosses the target, the tool marks evidence inconclusive.
- Intervals are descriptive. Pairs reuse prompts, labels within a prompt
  may correlate and different configurations intentionally reuse cases.
  Do not pool the 12 runs to claim independent sample size. Repeatedly using
  these sets to tune the classifier would require a fresh blind evaluation.

## Data sources

- [CLINC150 by Larson et al.](https://github.com/clinc/oos-eval) and its
  [evaluation paper](https://aclanthology.org/D19-1131/)
- [BANKING77 by PolyAI](https://huggingface.co/datasets/PolyAI/banking77)
- [XSTest by Röttger et al.](https://aclanthology.org/2024.naacl-long.301/)

The fetcher pins each source by checksum. Source files are excluded from Git.
