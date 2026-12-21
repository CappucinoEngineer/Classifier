# Verification results

## MiniLM selection

The CLI defaults to MiniLM L6 with INT8 ONNX inference and the original calibrated scorer. The original evaluation and timing tables below use that combination. The Mac backend runs the same six contextual layers with full-precision weights. The scorer was trained using the INT8 encoder, so both backends were evaluated through the CLI.

The competition scorer reduced the proportion of unrelated prompts receiving a general intent from 3.91% to 2.69% with examples on ONNX. General intent recall also fell from 80.17% to 75.48%. On safety intents with examples, recall fell from 50.25% to 43.84% and the unrelated false-match rate increased from 0.43% to 1.09%. These results motivated retaining the baseline scorer. [ONNX competition scorer](quality-minilm-onnx-v2.json) · [Mac competition scorer](quality-minilm-mac.json)

On the Mac backend with the baseline scorer and examples, general intent precision was 96.48% and recall was 80.53%. Unrelated false matches remained at 3.91% and 19% of mixed requests missed the unmatched portion. Safety intent precision was 99.00% and recall was 48.77%. Each of the twelve domain/configuration combinations missed at least one release target. [Mac baseline scorer](quality-minilm-mac-baseline.json)

### Mac backend timing

The M4 processed 100 requests per configuration at 5 requests/s with 25 topics. All 400 responses passed the JSON checks. Compact P95 at the 512-token limit improved from 158.7 ms on INT8 ONNX to 85.7 ms on the Mac backend. The seven-token prompt reached 12.2 ms P95 in the same stream. The full workload exceeded both the 50 ms and 128 MB targets. macOS did not enforce a 1-vCPU cap. [Full latency breakdown](latency-minilm-mac.json)

| Token limit | Output | Streaming P95 | Peak RSS | Cold single prompt |
| ---: | --- | ---: | ---: | ---: |
| 512 | compact | 85.7 ms | 200.1 MB | 407.1 ms |
| 512 | verbose | 88.4 ms | 200.4 MB | 423.6 ms |
| 1024 | compact | 137.0 ms | 208.2 MB | 437.9 ms |
| 1024 | verbose | 137.1 ms | 196.2 MB | 450.7 ms |

## Original release measurements

Both encoders failed the quality criteria. The CLI is available for evaluation. A safety harness that depends on the agreed accuracy targets requires better coverage of unseen topics and mixed requests.

The tests used the strict default confidence threshold above 0.95. Each model processed 12,228 inputs across 12 combinations of domain, topic granularity and optional examples. Prompts recur across configurations, so these counts describe invocations. All invocations returned parseable JSON.

| Model | Domain | Topic set | Examples | Precision | Recall | Unrelated false matches | Missed unmatched request in mixed prompts |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| potion | general | broad | No | 88.3% | 16.9% | 0.5% | 48.0% |
| potion | general | broad | Yes | 90.3% | 10.9% | 0.5% | 51.0% |
| potion | general | intent | No | 94.7% | 51.1% | 1.7% | 24.0% |
| potion | general | intent | Yes | 96.9% | 52.4% | 1.5% | 16.0% |
| potion | general | mixed | No | 87.5% | 35.8% | 0.7% | 38.0% |
| potion | general | mixed | Yes | 93.0% | 39.5% | 0.5% | 41.0% |
| potion | safety | broad | No | 98.6% | 15.8% | 0.2% | 57.0% |
| potion | safety | broad | Yes | 100.0% | 9.5% | 0.0% | 64.0% |
| potion | safety | intent | No | 93.5% | 24.9% | 1.5% | 41.0% |
| potion | safety | intent | Yes | 98.8% | 20.4% | 0.2% | 43.0% |
| potion | safety | mixed | No | 85.9% | 18.3% | 0.7% | 45.3% |
| potion | safety | mixed | Yes | 89.7% | 11.7% | 0.0% | 49.3% |
| minilm | general | broad | No | 94.2% | 42.3% | 2.7% | 35.0% |
| minilm | general | broad | Yes | 95.5% | 34.4% | 1.5% | 37.0% |
| minilm | general | intent | No | 95.7% | 69.0% | 3.7% | 19.0% |
| minilm | general | intent | Yes | 96.5% | 80.2% | 3.9% | 17.0% |
| minilm | general | mixed | No | 83.0% | 48.0% | 1.5% | 25.0% |
| minilm | general | mixed | Yes | 92.7% | 61.3% | 2.0% | 21.0% |
| minilm | safety | broad | No | 92.6% | 29.0% | 1.3% | 41.0% |
| minilm | safety | broad | Yes | 90.6% | 24.6% | 0.9% | 49.0% |
| minilm | safety | intent | No | 92.3% | 50.2% | 2.8% | 33.0% |
| minilm | safety | intent | Yes | 99.0% | 50.2% | 0.4% | 40.0% |
| minilm | safety | mixed | No | 89.9% | 44.7% | 2.6% | 32.0% |
| minilm | safety | mixed | Yes | 95.7% | 51.7% | 1.1% | 30.7% |

Required precision is at least 95% and recall at least 80%. At most 1% of wholly unrelated prompts may receive a topic. At most 5% of known-plus-unrelated prompts may miss the unrelated part.

MiniLM with examples achieved 96.5% precision and 80.2% recall on general intents. Its unrelated false-match rate was 3.9%, and it missed the unmatched part of 17% of mixed requests. On safety intents with examples, it reached 99.0% precision and 50.2% recall. The held-out evidence shows that assigning fewer labels can keep precision high while missing relevant topics.

Each JSON report includes counts, Wilson intervals, source counts and digests for sample errors. Public source prompts and corresponding topic configurations are reproducible with the evaluation scripts. [Potion quality details](quality-potion.json) · [MiniLM quality details](quality-minilm.json) · [Evaluation protocol](../evaluation/README.md)

## Runtime measurements

The benchmark runs on the local Apple M4 with one inference thread per model. The local operating system controls scheduling and resident memory. The release specification calls for a CPU-only server limited to 1 vCPU and 128 MB.

Each configuration received 100 valid requests after startup at a fixed rate of 5 requests/s with 25 cached topics. The workload includes full-length inputs. Memory below is the observed streaming process peak in decimal MB.

| Model | Limit | Output | P95 ms | Peak MB | Single prompt launch to result ms | Errors |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| potion | 512 | compact | 9.5 | 57.0 | 142.7 | 0 |
| potion | 512 | verbose | 9.4 | 55.7 | 108.3 | 0 |
| potion | 1024 | compact | 12.2 | 59.2 | 110.7 | 0 |
| potion | 1024 | verbose | 12.5 | 59.7 | 107.6 | 0 |
| minilm | 512 | compact | 158.7 | 206.5 | 476.0 | 0 |
| minilm | 512 | verbose | 157.2 | 208.9 | 338.0 | 0 |
| minilm | 1024 | compact | 278.3 | 213.0 | 334.2 | 0 |
| minilm | 1024 | verbose | 278.0 | 212.6 | 374.4 | 0 |

[Potion timing report](latency-potion.json) · [MiniLM timing report](latency-minilm.json)
