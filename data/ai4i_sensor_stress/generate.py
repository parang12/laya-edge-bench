"""Reproduce bounded sensor-observation perturbations of the fixed AI4I test set."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import random


ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = ROOT.parents[1] / "model_bench" / "ai4i_test_cases.json"
SOURCE_SHA = "832afbf0bb4b028592bd9e18a77f0c34f3b5f1076df71d85beb9ef0cfbbfbf30"
SEED = 20261125
TEMPERATURE = "process_temperature_K"
AIR = "air_temperature_K"
RPM = "rotational_speed_rpm"
TORQUE = "torque_Nm"
WEAR = "tool_wear_min"
FIELDS = (AIR, TEMPERATURE, RPM, TORQUE, WEAR)
SCALES = (10, 10, 1, 10, 1)
LIMITS = {"L": 11000, "M": 12000, "H": 13000}
# Offsets in tenths of K, tenths of N·m, and integer rpm/min according to FIELDS.
PROFILES = {
    "thermal_gap": {"moderate": (-1, 1, 0, 0, 0), "stress": (-4, 4, 0, 0, 0)},
    "power": {"moderate": (0, 0, 10, 3, 0), "stress": (0, 0, 40, 12, 0)},
    "wear_load": {"moderate": (0, 0, 0, 3, 3), "stress": (0, 0, 0, 12, 12)},
}


def observe(original, offsets, direction):
    observed = original.copy()
    applied = {}
    clipped = []
    for name, scale, offset in zip(FIELDS, SCALES, offsets):
        if not offset:
            continue
        raw = round(original[name] * scale)
        requested = raw + direction * offset
        value = max(0, requested) if name == WEAR else requested
        if value != requested:
            clipped.append(name)
        observed[name] = value if scale == 1 else value / scale
        if value != raw:
            applied[name] = (value - raw) if scale == 1 else (value - raw) / scale
    return observed, applied, clipped


def signals(s):
    gap_tenths = round(s[TEMPERATURE] * 10) - round(s[AIR] * 10)
    power = 2 * math.pi / 60 * s[RPM] * s[TORQUE]
    load_tenths = s[WEAR] * round(s[TORQUE] * 10)
    return {
        "heat_dissipation": gap_tenths < 86 and s[RPM] < 1380,
        "power": power < 3500 or power > 9000,
        "overstrain": load_tenths > 10 * LIMITS[s["product_type"]],
        "wear_at_least_200_min": s[WEAR] >= 200,
    }


def build_cases(originals):
    entries = []
    for base in originals:
        source_sensors = base["sensors"]
        before = signals(source_sensors)
        specifications = [("clean", "clean", 0, (0,) * len(FIELDS))]
        specifications += [(profile, level, sign, offsets)
                           for profile, levels in PROFILES.items()
                           for level, offsets in levels.items()
                           for sign in (-1, 1)]
        for profile, level, sign, offsets in specifications:
            observed, applied, clipped = observe(source_sensors, offsets, sign)
            if (level != "clean") != bool(applied):
                raise ValueError("Only the clean observation may have all original sensor values")
            after = signals(observed)
            entries.append({"udi": 3_000_001 + len(entries), "base_udi": base["udi"],
                            "expected": base["expected"], "sensors": observed,
                            "noise_level": level, "noise_profile": profile, "direction": sign,
                            "applied_sensor_delta": applied, "clipped_sensors": clipped,
                            "changed_rule_signals": [key for key in before if before[key] != after[key]]})
    random.Random(SEED).shuffle(entries)
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()
    if checksum != SOURCE_SHA:
        raise ValueError("The source does not match the fixed AI4I test set")
    original = json.loads(raw)["cases"]
    cases = build_cases(original)
    counts = Counter(row["noise_level"] for row in cases)
    if len({row["udi"] for row in cases}) != 1040 or counts != {"clean": 80, "moderate": 480, "stress": 480}:
        raise ValueError("Unexpected experiment size or duplicate request IDs")
    source = {
        "kind": "ai4i_test80_sensor_perturbation", "original_case_count": len(original),
        "original_test_sha256": checksum, "shuffle_seed": SEED, "level_counts": dict(counts),
        "expected_policy": "Keep the originating AI4I test label. Only the observed sensor values are perturbed.",
        "offset_field_order": FIELDS, "fixed_point_scales": SCALES, "offsets": PROFILES,
        "wear_floor_note": "Clip negative observed wear to zero and record each clip.",
    }
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "ai4i_sensor_stress_1040.json"
    csv_path = out / "ai4i_sensor_stress_1040.csv"
    if json_path.exists() or csv_path.exists():
        raise FileExistsError("A stress dataset already exists at the output path")
    body = (json.dumps({"source": source, "cases": cases}, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    json_path.write_bytes(body)
    csv_fields = ["udi", "base_udi", "expected", "noise_level", "noise_profile", "direction",
                  "product_type", *FIELDS, *(f"delta_{name}" for name in FIELDS),
                  "clipped_sensors", "changed_rule_signals"]
    with csv_path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        for row in cases:
            writer.writerow({**row, **row["sensors"],
                             **{f"delta_{name}": row["applied_sensor_delta"].get(name, 0) for name in FIELDS},
                             "clipped_sensors": " | ".join(row["clipped_sensors"]),
                             "changed_rule_signals": " | ".join(row["changed_rule_signals"])})
    print(json.dumps({"cases": len(cases), "by_level": dict(counts),
                      "sha256": hashlib.sha256(body).hexdigest(), "output": str(out)}))


if __name__ == "__main__":
    main()
