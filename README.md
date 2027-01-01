## DocMath-Eval
[**🌐 Homepage**](https://docmath-eval.github.io/) | [**🤗 Dataset**](https://huggingface.co/datasets/yale-nlp/DocMath-Eval) | [**📖 arXiv**](https://arxiv.org/abs/2311.09805) | [**GitHub**](https://github.com/yale-nlp/DocMath-Eval)

The data and code for the paper [DocMath-Eval: Evaluating Math Reasoning Capabilities of LLMs in Understanding Long and Specialized Documents](https://arxiv.org/abs/2311.09805). 
**DocMath-Eval** is a comprehensive benchmark focused on numerical reasoning within specialized domains. It requires the model to comprehend long and specialized documents and perform numerical reasoning to answer the given question. 

<p align="center">
<img src="figures/overview.png" width="100%">
</p>

## News
- **[2026-12-31] DocMath-Eval-Verified is released and recommended for evaluation.** [DocMath-Eval-Verified](DocMath-Eval-Verified) is the verified version of all four subsets, with 3,620 questions and a new scorer. We recommend it for all new evaluations.
  - **Data:** the questions, answers, programs and evidence have been checked against the source documents.
  - **Scorer:** it checks the sign and scale of every answer.

    ```
    python DocMath-Eval-Verified/evaluate_verified.py --prediction_file test_predictions.json --ground_truth_file DocMath-Eval-Verified/gold/complong_test.json
    ```

  See the [DocMath-Eval-Verified README](DocMath-Eval-Verified/README.md) for the data, prediction format and scoring rules. Scores on the original and verified versions are not comparable, so please state which version you use.

  The original data and scorers remain available unchanged, so that earlier results can be reproduced. The rest of this README describes the original release. Thanks to [Tuna Şahin](https://github.com/tunassahin) for the feedback in [#7](https://github.com/yale-nlp/DocMath-Eval/issues/7).

## DocMath-Eval Dataset
All the data examples were divided into four subsets:

- **simpshort**, which is reannotated from [TAT-QA](https://aclanthology.org/2021.acl-long.254/) and [FinQA](https://aclanthology.org/2021.emnlp-main.300/), necessitates simple numerical reasoning over short document with one table
- **simplong**, which is reannotated from [MultiHiertt](https://aclanthology.org/2022.acl-long.454/), necessitates simple numerical reasoning over long document with multiple tables;
- **compshort**, which is reannotated from [TAT-HQA](https://aclanthology.org/2022.acl-long.5/), necessitates complex numerical reasoning over short document with one table;
- **complong**, which is annotated from scratch by our team, necessitates complex numerical reasoning over long document with multiple tables.

For each subset, we provide the *testmini* and *test* splits. **Update (July 2026):** the `python_solution` and `ground_truth` annotations for the *test* splits are now publicly released as well, so both splits can be evaluated locally.

You can download this dataset by the following command:

```python
from datasets import load_dataset

dataset = load_dataset("yale-nlp/DocMath-Eval")

# print the first example on the complong testmini set
print(dataset["complong_testmini"][0])
```

For DocMath-Eval-Verified, use `load_dataset("yale-nlp/DocMath-Eval", "verified")`.

The dataset is provided in json format and contains the following attributes:

```
{
    "question_id": [string] The question id
    "source": [string] The original source of the example (for simpshort, simplong, and compshort sets)
    "original_question_id": [string] The original question id (for simpshort, simplong, and compshort sets)
    "question": [string] The question text
    "paragraphs": [list] List of paragraphs and tables within the document
    "table_evidence": [list] List of indices in 'paragraphs' that are used as table evidence for the question
    "paragraph_evidence": [list] List of indices in 'paragraphs' that are used as text evidence for the question
    "python_solution": [string] Python-format and executable solution
    "ground_truth": [float] Executed result of 'python_solution'
}
```

## Experiments
### Environment Setup
The code is tested on the following environment:
- python 3.11.5
- CUDA 12.1, PyTorch 2.1.1
- run `pip install -r requirements.txt` to install all the required packages

### LLM Inference on DocMath-Eval
We provide inference scripts for running various LLMs on DocMath-Eval:
- `scripts/inference/run_retriever.sh` for running the retriever models on the complong subset to retrieve the top-n question-relevant evidence
- `scripts/inference/run_api*.sh` for running proprietary LLMs. Note that we developed a centralized API proxy to manage API calls from different organizations and unify them to be compatible with the OpenAI API. If you use the official API platform, you will need to make some modifications.
- `scripts/inference/run_vllm*.sh` for running all other open-sourced LLMs (e.g., Llama-3, Qwen, Gemma) that are reported in the paper and supported by the [vLLM](https://github.com/vllm-project/vllm) framework
- `scripts/inference/run_rag_analysis.sh` for running the ablation study of RAG setting on the complong subset

### Automated Evaluation
We develop a heuristic-based method to automatically evaluate the accuracy of CoT and PoT outputs:
- `scripts/evaluation/evaluate_all.sh` for evaluating PoT and CoT outputs on the testmini and test sets
- `scripts/evaluation/evaluate_retriever_recall.sh` for evaluating the retriever recall on the complong subset
- `scripts/evaluation/evaluate_rag_analysis.sh` for evaluating the ablation study of RAG setting on the complong subset

### Model Output
We provide all the model outputs reported in the paper at [Google Drive](https://drive.google.com/drive/folders/1b7m2oxgtzYispbzZylrXVWkLyeIoKxIt?usp=sharing), specifically:
- `llm_outputs`: The CoT and PoT output from all the evaluated LLMs on both the testmini and test sets
- `retrieved_output`: The top-n retrieved evidence from the retriever models on the complong subset
- `rag_outputs`: The RAG outputs from the ablation study on the complong subset


### Test Set Evaluation
This section covers the original data. To evaluate on DocMath-Eval-Verified, use [its own scorer](DocMath-Eval-Verified/README.md#evaluate-predictions).

**Update (Dec 2026):** Since CodaLab has shut down, the CodaLab leaderboard is no longer available, and we no longer maintain a leaderboard. As the ground truth of the *test* splits has been publicly released, the test sets can be evaluated locally in the same way as the testmini sets. Please do not use the test annotations for training or model selection.

- **Raw CoT/PoT outputs:** use `evaluation.py` (see `scripts/evaluation/evaluate_all.sh`). By default, it loads the ground truth of the corresponding split from [HuggingFace](https://huggingface.co/datasets/yale-nlp/DocMath-Eval) based on the prediction path (e.g., `outputs/llm_outputs/complong_test/raw_cot_outputs/*.json`); a local file can also be specified via `--ground_truth_file`. Note that the final answers of CoT outputs are extracted with an LLM, so an OpenAI-compatible API (`--api_base`, `--api_key`) is needed.
- **Extracted final answers:** use `evaluate_test.py`, which applies the same scoring logic as the former CodaLab leaderboard and needs no API:

```
python evaluate_test.py --prediction_file test_predictions.json --split complong_test
```

The prediction file should contain one entry for every example of the split, in the following format:

```
[
    {
        "question_id": [string] The question id
        "output": [string or float] The extracted final answer
    }
]
```

## Contact
For any issues or questions, kindly email us at: Yilun Zhao (yilun.zhao@yale.edu).

## Citation

If you use the **DocMath-Eval** benchmark in your work, please kindly cite the paper:

```
@misc{zhao2024docmatheval,
      title={DocMath-Eval: Evaluating Math Reasoning Capabilities of LLMs in Understanding Long and Specialized Documents}, 
      author={Yilun Zhao and Yitao Long and Hongjun Liu and Ryo Kamoi and Linyong Nan and Lyuhao Chen and Yixin Liu and Xiangru Tang and Rui Zhang and Arman Cohan},
      year={2024},
      eprint={2311.09805},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2311.09805}, 
}
```
