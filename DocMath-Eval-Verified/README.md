# DocMath-Eval-Verified

DocMath-Eval-Verified is the verified version of [DocMath-Eval](https://github.com/yale-nlp/DocMath-Eval), a benchmark for numerical reasoning over financial documents. We recommend it for all new evaluations. It has 3,620 questions and its own scorer.

| Subset | Testmini | Test | Total |
|---|---:|---:|---:|
| simpshort | 195 | 787 | 982 |
| simplong | 72 | 305 | 377 |
| compshort | 199 | 792 | 991 |
| complong | 266 | 1,004 | 1,270 |
| Total | 732 | 2,888 | 3,620 |

Question IDs, documents and splits follow DocMath-Eval. The questions, answers, programs and evidence have been checked against the source documents. The simplong subset follows [MultiHiertt-Verified](https://github.com/psunlpgroup/MultiHiertt/tree/main/MultiHiertt-Verified). Annotation errors are corrected, unclear wording is clarified, and questions without a reliable answer are left out. [changes.csv](changes.csv) lists every difference from the original release, where P0 is the first paragraph of the document. Scores on the two versions are not comparable, so please state which version you use.

## Data

The questions with their documents are on Hugging Face as the `verified` configuration of [DocMath-Eval](https://huggingface.co/datasets/yale-nlp/DocMath-Eval). Log in and accept the access conditions there first.

```python
from datasets import load_dataset

dataset = load_dataset("yale-nlp/DocMath-Eval", "verified")
print(dataset["complong_testmini"][0]["question"])
```

The eight files in [gold/](gold/) hold the same records without `paragraphs`, for scoring.

Keep answers, programs, evidence and scoring metadata out of prompts. `question_revised` marks wording changes. Evidence lists use zero-based paragraph indices.

## Evaluate predictions

Use Python 3.9 or later. The scorer needs only the standard library.

```bash
python evaluate_verified.py --prediction_file predictions.json --ground_truth_file gold/simpshort_testmini.json
```

Supply one JSON array with one final answer per question, in any order. An example entry is `{"question_id": "example-id", "output": "-12.5%"}`. Missing, extra or duplicate IDs stop evaluation. Unreadable answers score zero. The scorer reports accuracy as a percentage. Add `--details scores.json` for individual results.

- **Signs and precision.** Counts, years and zero must match exactly. Other numbers allow up to 0.15% relative error. For −100, −99.9 passes and 100 fails.
- **Percentages.** For a percent answer of 12.5, both `12.5` and `12.5%` pass. A bare `0.125` also passes if the question leaves percent unstated. For an ordinary number, `12.5%` means 0.125.
- **Percentage points.** For a fall from 10% to 9.4%, the scorer accepts `-0.6`, `-0.6%`, `-0.6 percent`, `-0.6 pp`, `-0.6 p.p.`, `-0.6 percentage point` and `-0.6 percentage points`. A bare fraction such as `-0.006` fails.
- **Scale.** For 9.7 billion, `9.7`, `9.7 billion` and `9,700 million` pass. A bare `9700000000` also passes for a numeric amount if the question leaves the scale unstated. The scorer converts explicit scales and performs no currency exchange.

Please cite the [DocMath-Eval paper](https://arxiv.org/abs/2311.09805) and report the verified split and scorer version.
