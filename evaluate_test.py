"""
Official DocMath-Eval test-set scorer for extracted final answers.

This is the scoring program that was used by the DocMath-Eval CodaLab leaderboard
(https://codalab.lisn.upsaclay.fr/competitions/21146). The scoring functions below
are copied verbatim from it; only the file I/O was changed so it can run locally
now that CodaLab is shut down and the test ground truth is public. No API is needed.

The prediction file is a list of {"question_id": ..., "output": <extracted final answer>}
that covers every example of the split. To evaluate raw CoT/PoT outputs instead, use
evaluation.py.

Usage:
    python evaluate_test.py --prediction_file test_predictions.json --split complong_test
    python evaluate_test.py --prediction_file test_predictions.json --ground_truth_file complong_test.json
"""
import argparse
import json
import math
import re

import numpy as np
from sympy import Rational


def round_up_to_decimal(number, decimals):
    factor = 10 ** decimals
    return math.ceil(number * factor) / factor


def within_eps(pred: float, gt: float):
    eps = abs(gt) * 0.0015
    if pred >= gt - eps and pred <= gt + eps:
        return True
    else:
        return False


def compare_two_numbers(p, gt):
    if isinstance(p, int) or isinstance(p, float):
        pass
    elif isinstance(p, list) or isinstance(p, bool) or isinstance(p, str):
        return False
    elif isinstance(p, tuple) or isinstance(p, complex) or isinstance(p, dict):
        return False
    else:
        raise ValueError(p)

    v1, v2 = max(abs(gt), abs(p)), min(abs(gt), abs(p))
    if (v1 !=0 and v2 != 0) and int(math.log10(v1 / v2)) == math.log10(v1 / v2):
        return True

    if v2 <= v1 / 50 and within_eps(pred=v2*100, gt=v1):
        return True
    elif v2 <= v1 / 500 and within_eps(pred=v2*1000, gt=v1):
        return True
    elif v2 <= v1 / 50000 and within_eps(pred=v2*100000, gt=v1):
        return True

    if round_up_to_decimal(v1, 3) == round_up_to_decimal(v2, 3):
        return True

    return within_eps(pred=p, gt=gt)

def is_number(string):
    pattern = r'^[-+]?(\d{1,3}(,\d{3})*|(\d+))(\.\d+)?$'
    match = re.match(pattern, string)
    return bool(match)

def is_scientific_number(string):
    pattern = r'^[-+]?\d+(\.\d+)?e[-]?\d+$'
    match = re.match(pattern, string)
    return bool(match)

def contain_num_and_str(string):
    pattern_str = r'[a-zA-Z]'
    pattern_num = r'[0-9]'
    return bool(re.search(pattern_str, string) and re.search(pattern_num, string))

def normalize(prediction: str):
    # Preprocessing the string [Stage 1]
    prediction = prediction.strip()
    prediction = prediction.rstrip('.')
    if not isinstance(prediction, str):
        prediction = str(prediction) if prediction is not None else '0'

    for money in ["£", "€", "¥", "million", "billion", "thousand", "US", "USD", "RMB"]:
        prediction = prediction.replace(money, '')
        
    # Replace special tokens
    if '=' in prediction:
        prediction = prediction.split('=')[-1].strip()
    if '≈' in prediction:
        prediction = prediction.split('≈')[-1].strip()
    if '`' in prediction:
        prediction = prediction.replace('`', '')
    if '%' in prediction:
        prediction = prediction.replace('%', '')
    if '$' in prediction:
        prediction = prediction.replace('$', '')
    if '°' in prediction:
        prediction = prediction.replace('°', '')

    # Detect the boolean keyword in the generation
    if prediction in ['true', 'yes', 'false', 'no']:
        if prediction == 'true' or prediction == 'yes':
            prediction = 'True'
        else:
            prediction = 'False'
    if 'True' in prediction or 'False' in prediction:
        prediction = 'True' if 'True' in prediction else 'False'

    # Detect the approximation keyword
    if 'approximately' in prediction:
        prediction = prediction.replace('approximately', '').strip()
    if ' or ' in prediction:
        prediction = prediction.split(' or ')[0]

    # Drop the units before and after the number
    if re.match(r'[-+]?(?:[\d,]*\.*\d+) [^0-9 ]+$', prediction):
        prediction = re.search(r'([-+]?(?:[\d,]*\.*\d+)) [^0-9 ]+$', prediction).group(1)
    if re.match(r'[^0-9 ]+ [-+]?(?:[\d,]*\.*\d+)$', prediction):
        prediction = re.search(r'[^0-9 ]+ ([-+]?(?:[\d,]*\.*\d+))$', prediction).group(1)
    if re.match(r'[-+]?(?:[\d,]*\.*\d+)[^\d]{1,2}$', prediction):
        prediction = re.search(r'([-+]?(?:[\d,]*\.*\d+))[^\d]{1,2}$', prediction).group(1)
    if re.match(r'[^-+\d]{1,2}(?:[\d,]*\.*\d+)$', prediction):
        prediction = re.search(r'[^-+\d]{1,2}((?:[\d,]*\.*\d+))$', prediction).group(1)

    # Preprocessing the number [Stage 1]
    if '10^' in prediction:
        prediction = re.sub(r'10\^(-?\d+)', r'math.pow(10, \1)', prediction)
    if ' x ' in prediction:
        prediction = prediction.replace(' x ', '*')
    if ' × ' in prediction:
        prediction = prediction.replace(' × ', '*')
    if is_number(prediction):
        prediction = prediction.replace(',', '')

    # Preprocessing the option [Stage 3]
    if '(a)' in prediction or '(b)' in prediction or '(c)' in prediction or '(d)' in prediction:
        prediction = '"' + re.search(r'\([a-d]\)', prediction).group(0) + '"'

    # If the prediction is empty, use dummy '0'
    if not prediction:
        prediction = '0'

    # Converting the string answer to a number/list/bool/option
    try:
        prediction = eval(prediction)
    except Exception:
        # TO CHECK
        prediction = 0 

    # Performing common type conversion
    if isinstance(prediction, (set, tuple)):
        prediction = list(prediction)
        if isinstance(prediction[0], complex):
            prediction = [tmp.real for tmp in prediction]
        elif isinstance(prediction[0], Rational):
            prediction = [float(tmp) for tmp in prediction]
    elif isinstance(prediction, np.ndarray):
        prediction = prediction.tolist()
    else:
        if isinstance(prediction, complex):
            prediction = prediction.real
        elif isinstance(prediction, Rational):
            prediction = float(prediction)

    return prediction

def get_acc(prediction, gt, cot=True):
    try:
        if cot:
            prediction = normalize(prediction)
        else:
            prediction = float(prediction)
        
        answer_type = type(gt).__name__
        assert answer_type in ["int", "float", "float64", "bool"], answer_type
        if isinstance(prediction, (str, int, float, bool)) or isinstance(prediction, list):
            # Comparing prediction against the reference
            if answer_type in ['bool']:
                acc = int(prediction == gt)
            elif answer_type == 'int':
                acc = int(compare_two_numbers(prediction, gt))
            elif answer_type == 'float' or answer_type == 'float64':
                acc = int(compare_two_numbers(prediction, gt))
            else:
                acc = 0
        else:
            acc = 0
            print("Error: ", prediction, type(prediction))
        return acc
    except Exception as e:
        return 0

def get_result(processed_data):
    execution_rates = []
    accs = []
    for example in processed_data:
        execution_rates.append(example["result"]["execution_rate"])
        accs.append(example["result"]["acc"])

    avg_acc = round(sum(accs) / len(accs) * 100, 2)
    avg_execution_rate = round(sum(execution_rates) / len(execution_rates) * 100, 2)
    return avg_acc, avg_execution_rate

def evaluate_pred_file(prediction_data, ground_truth_data):
    output_data = []
    for example in prediction_data:
        pred = example["output"]
        qid = example["question_id"]
        gt = float(ground_truth_data[qid]["ground_truth"])

        pred = str(pred)
        if "none" in pred.lower() in pred.lower():
            result = {
                "execution_rate": 0,
                "acc": 0
            }
            example["result"] = result
        else:
            result = {
                "execution_rate": 1,
                "acc": get_acc(pred, gt),
            }
            example["result"] = result
        output_data.append(example)
    
    avg_acc, _ = get_result(output_data)
    return avg_acc


def main():
    parser = argparse.ArgumentParser(description="Score extracted final answers on a DocMath-Eval split (accuracy).")
    parser.add_argument("--prediction_file", required=True, help='a list of {"question_id": ..., "output": <extracted final answer>}')
    parser.add_argument("--split", default="", help="e.g. simpshort_test, simplong_test, compshort_test, complong_test (loaded from HuggingFace)")
    parser.add_argument("--ground_truth_file", default="", help="a local ground-truth json file, used instead of --split")
    args = parser.parse_args()

    if args.ground_truth_file:
        ground_truth_raw_data = json.load(open(args.ground_truth_file, "r"))
    elif args.split:
        from datasets import load_dataset
        ground_truth_raw_data = list(load_dataset("yale-nlp/DocMath-Eval", split=args.split))
    else:
        parser.error("please specify --split or --ground_truth_file")
    ground_truth_data = {}
    for example in ground_truth_raw_data:
        ground_truth_data[example["question_id"]] = example

    prediction_data = json.load(open(args.prediction_file, "r"))
    pred_ids = [example["question_id"] for example in prediction_data]
    missing = set(ground_truth_data) - set(pred_ids)
    unknown = set(pred_ids) - set(ground_truth_data)
    if missing or unknown or len(pred_ids) != len(set(pred_ids)):
        raise SystemExit(f"The prediction file must contain exactly one prediction for each of the {len(ground_truth_data)} examples: "
                         f"{len(missing)} missing, {len(unknown)} unknown question_id(s), {len(pred_ids) - len(set(pred_ids))} duplicate(s).")

    accuracy = evaluate_pred_file(prediction_data, ground_truth_data)
    print(f"Accuracy: {accuracy:.2f}")


if __name__ == "__main__":
    main()
