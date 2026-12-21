# English topic classifier

A local command-line classifier for applications with a changing topic allowlist. Give it English topic descriptions and an English prompt. It returns up to three topic names with confidence scores in JSON. The application owns the decision to forward the prompt. See [evaluation results](reports/README.md) before using its predictions for routing.

## Run locally

Use Python 3.12. The default encoder uses the six-layer MiniLM sentence encoder with INT8 weights. Install the runtime and fetch its tokenizer and weights once. The CLI uses the local files for subsequent inference.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 tools/fetch.py minilm
```

## Usage examples

Run these commands from the repository root. The output examples use the default MiniLM backend and the bundled topic definitions. Confidence scores can vary slightly by backend.

### Classify one prompt

```sh
./classifier --config topics.yaml --text "today is a hot day today"
```

```json
{"topics":[{"name":"Weather","confidence":0.9548861037560692}]}
```

The prompt matches the configured `Weather` topic, whose description mentions temperature. The confidence score is about 95.49%, just above the default 95% cutoff.

### Change the confidence cutoff

```sh
./classifier --threshold 0.98 --text "today is a hot day today"
```

```json
{"topics":[]}
```

To inspect the highest-scoring candidates regardless of confidence, use `--threshold off`.

```sh
./classifier --threshold off --text "today is a hot day today"
```

### Classify multiple prompts in one process

Streaming keeps the model and topic index loaded. Send one JSON object per line through standard input.

```sh
printf '%s\n' \
  '{"text":"today is a hot day today"}' \
  '{"text":"Why was my card declined and write a poem about the moon?"}' |
  ./classifier --config topics.yaml --stream --verbose
```

```jsonl
{"topics":[{"name":"Weather","confidence":0.9548861037560692}],"mixed_topic":false,"has_unmatched_request":false}
{"topics":[{"name":"Declined card payment","confidence":0.9998549900391048}],"mixed_topic":true,"has_unmatched_request":true}
```

The second response identifies the card issue and flags the poem request as unmatched. The process writes one JSON response per input line and sends diagnostics to standard error. A malformed or oversized record produces a JSON error, and processing resumes on the next line.

## Configure the classifier

The included [topics.yaml](topics.yaml) defines 25 topics. JSON accepts the same fields. A topic requires a unique name and description. Positive examples illustrate a match. Negative examples distinguish a nearby request that falls outside its scope.

```yaml
classifier:
  max_tokens: 512
  max_topics: 3
  confidence_threshold: 0.95
  verbose: false
topics:
  - name: Declined card payment
    description: A card purchase was rejected at checkout.
    examples:
      positive: ["Why was my card declined?", "The shop rejected my payment."]
      negative: ["How do I activate a replacement card?"]
```

Set `--threshold off` to inspect the highest scoring candidates. Otherwise a score must strictly exceed the configured cutoff. A completed request with no qualifying topics returns `{"topics":[]}`. At the default input limit, a 513-token input returns `{"error":"input_too_long","max_tokens":512,"input_tokens":513}`. The selected encoder's tokenizer determines the count. Use `--max-tokens 1024` for the second supported benchmark profile.

In streaming mode, the CLI checks for a changed file before processing each record. It builds a replacement topic index and relationships together. A failed reload preserves the last valid configuration. Automatic directional links let a qualifying specific intent suppress its broader topic for the same request. Ambiguous links can leave both labels eligible. Compact and verbose modes share their topic list. Verbose mode also returns `mixed_topic` and `has_unmatched_request`.

## Discover candidate topics offline

Save a batch of English prompts as `prompts.jsonl`, with one JSON object per line. For example, with the bundled topics:

```jsonl
{"text":"How do I feed my sourdough starter?"}
{"text":"What should I feed a sourdough starter?"}
{"text":"How often should I feed my sourdough starter?"}
{"text":"today is a hot day today"}
```

```sh
python3 -B discover.py prompts.jsonl --config topics.yaml --output topic-candidates.json
```

Open `topic-candidates.json` to review each proposed name, draft description, representative prompts and their line numbers in your input file. The report also counts matched, unmatched, invalid and oversized records. In this example, the weather prompt matches an existing topic and the sourdough prompts form a candidate.

Discovery uses your configured confidence cutoff. A prompt enters clustering only if none of its request parts matches an existing topic. MiniLM groups distinct prompts using cosine similarity to a cluster's current center, in file order. Identical prompts after case and whitespace normalization contribute once to a cluster, and their occurrences are counted separately. Use `--similarity` to adjust the grouping threshold (default `0.60`) and `--min-cluster-size` to set the minimum number of distinct prompts (default `3`).

Review and refine each `suggested_topic` before copying it under `topics:` in your configuration. Names and descriptions are heuristic drafts based on the prompts. Review safety categories against your policy and test approved topics on fresh examples. The command runs locally and includes representative prompt text in the report, so redact sensitive input before sharing it. `--output` requires a new path. Omit it to print the report to standard output.

## Model choice

| Approach | Resource and accuracy tradeoff |
| --- | --- |
| [Potion 2M](https://huggingface.co/minishlab/potion-base-2M) | A 7.56 MB static embedding table supports local inference. Averaging token representations can lose word order and distinctions between similar requests. |
| [MiniLM L6 INT8](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/main/onnx) | A 23 MB contextual model can improve recall. The CLI uses ONNX Runtime on one inference thread and overlapping windows for long prompts. Runtime memory and latency are measured separately. |
| [MiniLM NLI cross-encoder](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768) | The design reference compares a prompt with each topic definition directly. With 25 topics it requires up to 25 pair evaluations per segment. The shipped benchmark compares the first two candidates. |

For the smaller Potion comparison, run `python3 tools/fetch.py potion` and pass `--model potion` to either CLI mode. The fetcher verifies pinned SHA-256 hashes and preserves existing files. Topic and tokenizer vectors remain local. Adding topics requires no training.

On macOS, you can also run the same six MiniLM layers with full-precision weights. This backend uses NumPy matrix operations, memory-mapped weights, and a tanh approximation to GELU. A NumPy build linked to Accelerate was used for the M4 benchmarks. Select the backend explicitly for either CLI mode, evaluation or benchmarking.

```sh
python3 tools/fetch.py minilm-mac
MINILM_BACKEND=mac ./classifier --config topics.yaml --text "Why was my card declined?"
```

The default scorer uses the calibrated baseline. Select `MINILM_SCORER=competition` to evaluate the alternative that whitens embeddings and scores the lead over the nearest competing topic. Reproduce its fit with `python3 -B -m training.fit_competition --output-dir training`.

## Verification

```sh
python3 -m pip install -r requirements-dev.txt
python3 tools/fetch.py potion minilm data
python3 -B -m unittest discover -s tests
python3 -B -m unittest evaluation.test_protocol
python3 -B evaluate.py --model minilm
python3 -B bench.py --model minilm
```

Use `--model potion` to repeat the same checks with Potion. The evaluation measures predictions on broad topics, specific intents and overlapping definitions, with and without configuration examples. It reports recall, precision, false matches on wholly unrelated prompts and missed unrelated requests in mixed inputs. General and safety suites must each pass. The default benchmark measures end-to-end streaming P95 at 5 requests/s with 25 topics, under a required budget of 1 vCPU and 128 MB. The 50 ms target applies to the 512-token profile. The 1,024-token run and single-prompt startup are reported separately.

Weights and datasets stay outside Git. The fitted scoring parameters and the directional relationship model are included. To reproduce training, run `python3 -B training/fit.py potion minilm` and `python3 -B -m training.relations_fit`. See the [evaluation protocol and dataset provenance](evaluation/README.md).
