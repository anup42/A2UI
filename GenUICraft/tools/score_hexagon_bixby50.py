"""Score a complete GenUICraft HexagonGgufBixby50Test results.jsonl with the training v5.4 metric."""
import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "training/src"), str(ROOT / "dataset/src")]
from ir_training.data.bixby50 import validate_source_only_rows
from ir_training.eval.generate import build_prediction_record
from ir_training.eval.metrics import score_prediction


def read_jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def score_run(result_file, output):
    corpus_dir = ROOT / "training/data/eval/bixby50_v1"
    sources = read_jsonl(corpus_dir / "bixby50.jsonl")
    validate_source_only_rows(sources, json.loads((corpus_dir / "benchmark_manifest.json").read_bytes()))
    refs = ROOT / "android/app/src/androidTest/assets/gemma270m_step6400_bixby50_prompt_ids.tsv"
    with refs.open(encoding="utf-8", newline="") as stream:
        bindings = {r["id"]: r for r in csv.DictReader(stream, delimiter="\t")}
    results = read_jsonl(result_file)
    ids = [r["id"] for r in sources]
    if len(results) != 50 or [r["id"] for r in results] != ids or set(ids) != set(bindings):
        raise ValueError("Require all 50 frozen cases in order with unique results")
    thermal_fields = ("thermal_before_cooldown", "thermal_before", "thermal_after", "cooldown_ms")
    thermal_logged = any(field in row for row in results for field in thermal_fields)
    cases = []
    for source, result in zip(sources, results, strict=True):
        key = source["id"]
        digest = hashlib.sha256(source["response_text"].encode()).hexdigest()
        if not (result["model_sha256"] == "ddd679f11c798e10d394e04c83ec761c74d7edd8b15ca25e8792529ebe35b6bf"
                and digest == result["source_sha256"] == bindings[key]["source_sha256"]
                and result["prompt_token_ids_sha256"] == bindings[key]["prompt_token_ids_sha256"]
                and result["offloaded_layers"] == 19 and result["first_request"] == (key == ids[0])):
            raise ValueError(f"{key}: checkpoint, source, prompt, backend or warmup mismatch")
        count = result["output_tokens"]
        seconds = result["native_decode_ms"] / 1000
        timed = round(seconds * result["native_decode_tok_s"])
        if not (0 < count <= 4000 and (result["eos_id"] in (1, 106) or count == 4000)
                and seconds > 0 and timed in (count, count - 1)
                and math.isclose(seconds * result["native_decode_tok_s"], timed, abs_tol=0.02)):
            raise ValueError(f"{key}: incomplete generation or inconsistent decode timings")
        prediction = build_prediction_record(source, result["raw"])
        case = {name: result[name] for name in ("id", "input_tokens", "output_tokens", "native_request_ms",
                                                "native_decode_ms", "native_decode_tok_s", "conversion_ms",
                                                "published_repair_kind", "app_error")}
        case["timed_decode_tokens"] = timed
        if thermal_logged:
            if not all(type(result.get(k)) is int for k in thermal_fields):
                raise ValueError(f"{key}: incomplete thermal record")
            if not (0 <= result["thermal_before"] <= 2 and 0 <= result["thermal_after"] <= 6
                    and 0 <= result["thermal_before_cooldown"] <= 6 and result["cooldown_ms"] >= 0
                    and (result["thermal_before_cooldown"] >= 3) == (result["cooldown_ms"] > 0)):
                raise ValueError(f"{key}: inconsistent thermal cooldown")
            case.update({k: result[k] for k in thermal_fields})
        for field in ("raw", "generated_only_repaired", "published_express"):
            metrics = score_prediction(
                prediction["response_text"], None, result[field], metric_version="v5_4",
                intent=prediction["intent_bucket"] or prediction["intent"], assets=prediction["assets"],
                expected_ui_contract=prediction["expected_ui_contract_v5_4"] or prediction["expected_ui_contract"],
                expected_ui_contract_source=prediction["expected_ui_contract_v5_4_source"] or
                                            prediction["expected_ui_contract_source"],
            )
            case[field + "_strict"] = bool(metrics["schema_valid_strict"])
            case[field + "_v5_4"] = metrics["generation_reward_v5_4"]
        cases.append(case)
    latency = [row["conversion_ms"] / 1000 for row in cases]
    summary = {
        "count": len(cases),
        "model_sha256": results[0]["model_sha256"],
        "input_file_sha256": hashlib.sha256(result_file.read_bytes()).hexdigest(),
        "app_conversion_mean_s": statistics.mean(latency),
        "app_conversion_median_s": statistics.median(latency),
        "app_conversion_p90_s": statistics.quantiles(latency, n=10, method="inclusive")[8],
        "first_app_conversion_s": latency[0], "warm_app_conversion_mean_s": statistics.mean(latency[1:]),
        "mean_native_request_s": statistics.mean(r["native_request_ms"] for r in cases) / 1000,
        "decode_tokens_per_second": sum(r["timed_decode_tokens"] for r in cases)
                                    / (sum(r["native_decode_ms"] for r in cases) / 1000),
        "app_documents": sum(bool(r["published_express"]) for r in results),
        "app_failures": [r["id"] for r in results if r["app_error"]],
    }
    for field in ("raw", "generated_only_repaired", "published_express"):
        summary[field] = {"v5_4": statistics.mean(row[field + "_v5_4"] for row in cases),
                          "strict_valid": sum(row[field + "_strict"] for row in cases)}
    if thermal_logged:
        summary["thermal"] = {
            "cooldown_cases": sum(row["cooldown_ms"] > 0 for row in cases),
            "total_cooldown_s": sum(row["cooldown_ms"] for row in cases) / 1000,
            "max_status_before_cooldown": max(row["thermal_before_cooldown"] for row in cases),
            "max_status_before_conversion": max(row["thermal_before"] for row in cases),
            "max_status_after_conversion": max(row["thermal_after"] for row in cases),
        }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "cases.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cases[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(cases)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_jsonl", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(score_run(args.results_jsonl, args.output_dir), indent=2))
