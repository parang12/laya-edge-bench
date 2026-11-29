"""Replay the fixed AI4I test set or its sensor observations via MQTT."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
from threading import Event
from time import perf_counter

from ai4i_evaluation import INVALID, LABELS, score
from mqtt_bench import _run, latency_summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_json", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("port", type=int)
    parser.add_argument("model_sha")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")

    dataset_path = args.test_json.resolve()
    dataset_bytes = dataset_path.read_bytes()
    data = json.loads(dataset_bytes)
    cases = data["cases"]
    source = data.get("source", {})
    stress = source.get("kind") == "ai4i_test80_sensor_perturbation"
    expected_count = 1040 if stress else 80
    if len(cases) != expected_count or len({case["udi"] for case in cases}) != expected_count:
        raise ValueError(f"The test data must contain exactly {expected_count} distinct IDs")
    if {case["expected"] for case in cases} != set(LABELS):
        raise ValueError("The test data must contain the five expected labels")
    if not all(isinstance(case.get("sensors"), dict) for case in cases):
        raise ValueError("Each test case must contain sensor values")
    if stress:
        if source.get("original_case_count") != 80:
            raise ValueError("Stress data must declare 80 original cases")
        expected_variants = {("clean", "clean", 0)} | {
            (level, profile, direction)
            for level in ("moderate", "stress")
            for profile in ("thermal_gap", "power", "wear_load")
            for direction in (-1, 1)
        }
        variants = defaultdict(list)
        for case in cases:
            base_id = case.get("base_udi")
            if base_id is None:
                raise ValueError("Each stress case needs a base_udi")
            variants[base_id].append(case)
        if len(variants) != 80:
            raise ValueError("Stress data must have 80 distinct original IDs")
        for base_id, group in variants.items():
            keys = {(c.get("noise_level"), c.get("noise_profile"), c.get("direction")) for c in group}
            if len(group) != 13 or keys != expected_variants:
                raise ValueError(f"Incomplete or duplicate perturbations for base {base_id}")
            if len({c["expected"] for c in group}) != 1:
                raise ValueError(f"Inconsistent original labels for base {base_id}")

    cases_by_id = {case["udi"]: case for case in cases}
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    gateway = {}
    stop = Event()
    consecutive_timeouts = 0
    start_at = datetime.now().astimezone().isoformat(timespec="seconds")
    start = perf_counter()
    failure = None

    with (output_dir / "requests.jsonl").open("x", encoding="utf-8", buffering=1) as log:
        def record(row):
            nonlocal consecutive_timeouts
            row = dict(row)
            case = cases_by_id[row["udi"]]
            row["sensors"] = case["sensors"]
            if stress:
                row.update({key: case[key] for key in ("base_udi", "noise_level", "noise_profile", "direction")})
            rows.append(row)
            log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            consecutive_timeouts = consecutive_timeouts + 1 if row["status"] == "timeout" else 0
            if len(rows) % (50 if stress else 10) == 0 or len(rows) == len(cases):
                print(f"{len(rows)}/{len(cases)}", flush=True)
            if consecutive_timeouts >= 5:
                stop.set()

        try:
            schedule = ((case, False) for case in cases)
            asyncio.run(_run(schedule, None, record, stop, 10.0, ("127.0.0.1", args.port), gateway.update))
        except KeyboardInterrupt:
            failure = "KeyboardInterrupt"
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"

    elapsed = round(perf_counter() - start, 3)
    statuses = Counter(row["status"] for row in rows)
    scored_rows = [
        {**row, "prediction": row["prediction"] if row["status"] == "ok" and row["prediction"] in LABELS else INVALID}
        for row in rows
    ]
    metrics = score(scored_rows) if scored_rows else None
    false_normal_by_class = Counter(
        row["expected"] for row in scored_rows
        if row["expected"] != "정상" and row["prediction"] == "정상"
    )
    completed = len(rows) == len(cases) and failure is None and not stop.is_set()
    report = {
        "dataset": str(dataset_path),
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "dataset_source": data.get("source", {}),
        "start_time": start_at,
        "elapsed_seconds": elapsed,
        "planned": len(cases),
        "attempted": len(rows),
        "distinct_ids": len({row["udi"] for row in rows}),
        "completed": completed,
        "status": {key: statuses[key] for key in ("ok", "timeout", "error")},
        "failure": failure,
        "stopped_after_five_timeouts": stop.is_set(),
        "gateway": gateway,
        "model_sha256": args.model_sha,
        "sampling": f"{expected_count} distinct test inputs once, in dataset order, MQTT QoS 1, sequential, timeout 10 seconds",
        "scoring_note": ("Metrics compare outputs to unchanged original labels; perturbed cases are sensitivity checks, not confirmed ground truth. " if stress else "") + "Metrics cover attempted cases only. Errors, timeouts and out-of-choice outputs count as invalid and incorrect.",
        "metrics": metrics,
        "false_normal_by_class": {label: false_normal_by_class[label] for label in LABELS if label != "정상"},
        "false_normal_total": sum(false_normal_by_class.values()),
        "probability_records": sum(isinstance(row.get("probabilities"), (dict, list)) for row in rows),
        "inference_ms": dict(zip(("median", "p95"), latency_summary(rows, "inference_ms"))),
        "mqtt_round_trip_ms": dict(zip(("median", "p95"), latency_summary(rows, "total_ms"))),
    }
    if stress:
        clean_rows = {r["base_udi"]: r for r in scored_rows if r["noise_level"] == "clean"}
        by_level = {}
        for level in ("clean", "moderate", "stress"):
            subset = [r for r in scored_rows if r["noise_level"] == level]
            by_level[level] = {"attempted": len(subset), "metrics": score(subset) if subset else None}
        agreement = {}
        for level in ("moderate", "stress"):
            subset = [r for r in scored_rows if r["noise_level"] == level]
            eligible = [(clean_rows.get(r["base_udi"]), r) for r in subset]
            eligible = [(clean, row) for clean, row in eligible if clean is not None
                        and clean["status"] == "ok" and row["status"] == "ok"
                        and clean["prediction"] != INVALID and row["prediction"] != INVALID]
            matches = sum(clean["prediction"] == row["prediction"] for clean, row in eligible)
            clean_correct = [(clean, row) for clean, row in eligible if clean["prediction"] == clean["expected"]]
            regressed = sum(row["prediction"] != row["expected"] for _, row in clean_correct)
            agreement[level] = {
                "usable_pairs": len(eligible), "matches": matches,
                "rate": matches / len(eligible) if eligible else None,
                "clean_correct_pairs": len(clean_correct),
                "clean_correct_became_incorrect": regressed,
                "clean_correct_regression_rate": regressed / len(clean_correct) if clean_correct else None,
            }
        clean_labels = Counter(case["expected"] for case in cases if case["noise_level"] == "clean")
        by_profile = {}
        for level in ("moderate", "stress"):
            for profile in ("thermal_gap", "power", "wear_load"):
                subset = [r for r in scored_rows if r["noise_level"] == level and r["noise_profile"] == profile]
                by_profile[f"{level}/{profile}"] = {"attempted": len(subset),
                                                       "metrics": score(subset) if subset else None}
        report["sensitivity"] = {
            "original_cases": 80,
            "original_twf_cases": clean_labels["공구 마모 고장"],
            "note": ("The 80 original labels are preserved under the sensor-observation error assumption. "
                     "Variants from the same original are correlated, and altered readings can cross rule thresholds."),
            "by_level": by_level,
            "by_level_and_profile": by_profile,
            "prediction_agreement_vs_own_clean": agreement,
        }
    with (output_dir / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    fields = ["seq", "udi", "expected", "prediction", "status", "inference_ms", "total_ms",
              "probabilities", "model_input_at", "model_output_at", "error", "sensors"]
    if stress:
        fields[2:2] = ["base_udi", "noise_level", "noise_profile", "direction"]
    with (output_dir / "requests.csv").open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "probabilities": json.dumps(row.get("probabilities"), ensure_ascii=False),
                             "sensors": json.dumps(row["sensors"], ensure_ascii=False)})
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0 if completed and statuses["ok"] == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
