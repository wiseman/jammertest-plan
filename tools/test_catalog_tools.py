#!/usr/bin/env python3
"""Tools for categorizing and summarizing jammertest catalog data."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple

CATALOG_DEFAULT = Path("testcatalog.json")

KNOWN_BANDS = (
    "L1",
    "L2",
    "L5",
    "E1",
    "E5a",
    "E5b",
    "E6",
    "B1I",
    "B1C",
    "B2I",
    "B2a",
    "B2b",
    "B3I",
    "G1",
    "G2",
    "G3",
)

METRIC_KEYWORDS = {
    "position accuracy": ["position", "accuracy", "error", "hae", "height"],
    "signal quality": ["c/n0", "snr", "signal quality", "cn0"],
    "tracking": ["tracking", "lock", "phase", "carrier"],
    "availability": ["availability", "outage", "loss", "reacquire"],
    "timing": ["time", "latency", "delay", "ttff"],
    "integrity": ["integrity", "alert", "misleading"],
    "navigation": ["pvt", "navigation", "solution"],
}

METHOD_KEYWORDS = {
    "static": ["static", "stationary", "fixed"],
    "dynamic": ["drive", "driving", "moving", "dynamic", "walk"],
    "sweep": ["sweep"],
    "step": ["step", "increment"],
    "spoofing": ["spoof", "spoofed"],
    "jamming": ["jamming", "jammer"],
    "simulation": ["simulated", "simulation", "replay"],
    "multi-constellation": ["galileo", "gps", "glonass", "beidou"],
    "field": ["field", "outdoor", "outdoors"],
    "lab": ["lab", "laboratory", "indoors"],
}

POWER_BINS: Tuple[Tuple[str, float], ...] = (
    ("no power", 0.0),
    ("<=0.1 W", 0.1),
    ("<=1 W", 1.0),
    ("<=10 W", 10.0),
    ("<=50 W", 50.0),
    (">50 W", float("inf")),
)


@dataclass(frozen=True)
class TestEntry:
    test_id: int
    name: str
    description: str
    constellation_bands: Sequence[str]
    equipment: Sequence[str]
    min_power_w: float
    max_power_w: float
    group_name: str
    test_type: str


@dataclass
class Summary:
    total_tests: int
    bands: Dict[str, int]
    equipment: Dict[str, int]
    power_bins: Dict[str, int]
    metrics: Dict[str, int]
    methods: Dict[str, int]


@dataclass
class Suggestions:
    band_suggestions: List[str]
    metric_suggestions: List[str]
    method_suggestions: List[str]
    power_suggestions: List[str]


def load_catalog(path: Path) -> List[TestEntry]:
    with path.open() as handle:
        payload = json.load(handle)

    tests: List[TestEntry] = []
    for test_type in payload.get("test_types", []):
        type_name = test_type.get("name", "Unknown")
        for group in test_type.get("test_groups", []):
            group_name = group.get("group_name", "Unknown")
            for test in group.get("tests", []):
                tests.append(
                    TestEntry(
                        test_id=test.get("test_id"),
                        name=test.get("name", ""),
                        description=test.get("description", ""),
                        constellation_bands=test.get("constellation_bands", []),
                        equipment=test.get("equipment", []),
                        min_power_w=test.get("min_power_w", 0.0),
                        max_power_w=test.get("max_power_w", 0.0),
                        group_name=group_name,
                        test_type=type_name,
                    )
                )
    return tests


def normalize_band(band: str) -> List[str]:
    if not band:
        return []
    cleaned = band.replace(";", ",").replace("/", ",")
    parts = [part.strip() for part in cleaned.split(",")]
    normalized: List[str] = []
    for part in parts:
        if not part:
            continue
        token = part.replace("JAM", "").replace("jam", "").strip()
        token = token.replace("  ", " ")
        if not token:
            continue
        normalized.append(token)
    return normalized


def flatten_bands(bands: Iterable[str]) -> List[str]:
    flattened: List[str] = []
    for band in bands:
        flattened.extend(normalize_band(band))
    return flattened


def classify_keywords(text: str, keyword_map: Dict[str, Sequence[str]]) -> Set[str]:
    lowered = text.lower()
    matches: Set[str] = set()
    for category, keywords in keyword_map.items():
        if any(keyword in lowered for keyword in keywords):
            matches.add(category)
    return matches


def power_bin(max_power_w: float) -> str:
    for label, threshold in POWER_BINS:
        if max_power_w <= threshold:
            return label
    return POWER_BINS[-1][0]


def summarize(tests: Sequence[TestEntry]) -> Summary:
    band_counts: Counter[str] = Counter()
    equipment_counts: Counter[str] = Counter()
    power_counts: Counter[str] = Counter()
    metric_counts: Counter[str] = Counter({key: 0 for key in METRIC_KEYWORDS})
    method_counts: Counter[str] = Counter({key: 0 for key in METHOD_KEYWORDS})

    for test in tests:
        bands = flatten_bands(test.constellation_bands)
        if not bands:
            bands = ["N/A"]
        for band in bands:
            band_counts[band] += 1
        for item in test.equipment or ["N/A"]:
            equipment_counts[item] += 1
        power_counts[power_bin(test.max_power_w)] += 1

        text = f"{test.name} {test.description}"
        for metric in classify_keywords(text, METRIC_KEYWORDS):
            metric_counts[metric] += 1
        for method in classify_keywords(text, METHOD_KEYWORDS):
            method_counts[method] += 1

    return Summary(
        total_tests=len(tests),
        bands=dict(sorted(band_counts.items(), key=lambda item: (-item[1], item[0]))),
        equipment=dict(
            sorted(equipment_counts.items(), key=lambda item: (-item[1], item[0]))
        ),
        power_bins=dict(sorted(power_counts.items(), key=lambda item: (-item[1], item[0]))),
        metrics=dict(sorted(metric_counts.items(), key=lambda item: (-item[1], item[0]))),
        methods=dict(sorted(method_counts.items(), key=lambda item: (-item[1], item[0]))),
    )


def suggest_underrepresented(
    counts: Dict[str, int],
    total: int,
    label: str,
    min_fraction: float = 0.05,
    min_count: int = 3,
    ignore: Iterable[str] | None = None,
) -> List[str]:
    ignore_set = set(ignore or [])
    threshold = max(min_count, int(total * min_fraction))
    suggestions: List[str] = []
    for name, count in sorted(counts.items(), key=lambda item: (item[1], item[0])):
        if name in ignore_set:
            continue
        if count < threshold:
            suggestions.append(
                f"Only {count} tests reference {label} '{name}'. Consider expanding coverage."
            )
    return suggestions


def suggest(summary: Summary) -> Suggestions:
    band_counts = {band: summary.bands.get(band, 0) for band in KNOWN_BANDS}
    missing_bands = {band: count for band, count in band_counts.items() if count == 0}

    band_suggestions = suggest_underrepresented(
        band_counts,
        summary.total_tests,
        "band",
        min_fraction=0.04,
        min_count=2,
    )
    if missing_bands:
        band_suggestions.insert(
            0,
            "No tests reference the following bands: "
            + ", ".join(sorted(missing_bands)),
        )

    metric_suggestions = suggest_underrepresented(
        summary.metrics,
        summary.total_tests,
        "metric",
        min_fraction=0.06,
        min_count=4,
    )

    method_suggestions = suggest_underrepresented(
        summary.methods,
        summary.total_tests,
        "method",
        min_fraction=0.06,
        min_count=4,
    )

    power_suggestions = suggest_underrepresented(
        summary.power_bins,
        summary.total_tests,
        "power range",
        min_fraction=0.06,
        min_count=4,
    )

    return Suggestions(
        band_suggestions=band_suggestions,
        metric_suggestions=metric_suggestions,
        method_suggestions=method_suggestions,
        power_suggestions=power_suggestions,
    )


def format_markdown(summary: Summary, suggestions: Suggestions) -> str:
    lines = [
        "# Test Catalog Categorization Summary",
        "",
        f"Total tests: **{summary.total_tests}**",
        "",
        "## Parameters",
        "",
        "### Constellation bands",
        *format_table(summary.bands, "Band"),
        "",
        "### Equipment",
        *format_table(summary.equipment, "Equipment"),
        "",
        "### Power ranges",
        *format_table(summary.power_bins, "Range"),
        "",
        "## Metrics (keyword-derived)",
        *format_table(summary.metrics, "Metric"),
        "",
        "## Methods (keyword-derived)",
        *format_table(summary.methods, "Method"),
        "",
        "## Suggested areas to develop further",
        *format_suggestions(suggestions),
    ]
    return "\n".join(lines)


def format_table(data: Dict[str, int], label: str) -> List[str]:
    lines = [f"| {label} | Count |", "| --- | ---: |"]
    for name, count in data.items():
        lines.append(f"| {name} | {count} |")
    return lines


def format_suggestions(suggestions: Suggestions) -> List[str]:
    lines: List[str] = []
    sections = (
        ("Bands", suggestions.band_suggestions),
        ("Metrics", suggestions.metric_suggestions),
        ("Methods", suggestions.method_suggestions),
        ("Power ranges", suggestions.power_suggestions),
    )
    for title, items in sections:
        lines.append(f"### {title}")
        if items:
            lines.extend([f"- {item}" for item in items])
        else:
            lines.append("- Coverage looks balanced; no gaps detected with current thresholds.")
        lines.append("")
    return lines


def format_json(summary: Summary, suggestions: Suggestions) -> str:
    payload = {
        "summary": {
            "total_tests": summary.total_tests,
            "bands": summary.bands,
            "equipment": summary.equipment,
            "power_bins": summary.power_bins,
            "metrics": summary.metrics,
            "methods": summary.methods,
        },
        "suggestions": {
            "bands": suggestions.band_suggestions,
            "metrics": suggestions.metric_suggestions,
            "methods": suggestions.method_suggestions,
            "power_ranges": suggestions.power_suggestions,
        },
    }
    return json.dumps(payload, indent=2, sort_keys=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Categorize test parameters, metrics, and methods in the test catalog, "
            "summarize them, and suggest areas for further development."
        )
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=CATALOG_DEFAULT,
        help="Path to testcatalog.json (default: testcatalog.json)",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format for the summary report.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional output file. If omitted, prints to stdout.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tests = load_catalog(args.catalog)
    summary = summarize(tests)
    suggestions = suggest(summary)

    if args.format == "json":
        content = format_json(summary, suggestions)
    else:
        content = format_markdown(summary, suggestions)

    if args.output:
        args.output.write_text(content)
    else:
        print(content)


if __name__ == "__main__":
    main()
