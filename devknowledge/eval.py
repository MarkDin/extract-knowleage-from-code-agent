"""Minimal prompt evaluation — Precision/Recall/F1 on 10-case dataset.

Phase 1 built-in: 10 annotated cases + dk eval run.
Dataset at ~/.dk/eval/dataset.yaml.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import yaml

from .config import EVAL_DIR
from .extractor import Extractor
from .parser import claude_code as cc_parser

logger = logging.getLogger(__name__)

VALID_TYPES = {"problem", "solution", "decision", "command", "learning"}


def run_eval(
    extractor: Extractor,
    dataset_path: str | None = None,
) -> dict:
    """Run prompt evaluation against labeled dataset.

    Returns dict with metrics: precision, recall, f1, type_accuracy, noise_rate.
    """
    ds_path = Path(dataset_path) if dataset_path else EVAL_DIR / "dataset.yaml"
    if not ds_path.exists():
        print(f"No eval dataset found at {ds_path}")
        print("Create one with: ~/.dk/eval/dataset.yaml")
        return {}

    with open(ds_path) as f:
        dataset = yaml.safe_load(f)

    cases = dataset.get("cases", [])
    if not cases:
        print("Empty eval dataset.")
        return {}

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_type_correct = 0
    total_extracted = 0
    noise_cases = 0
    noise_false_positives = 0

    for case in cases:
        case_id = case.get("id", "unknown")
        conv_file = case.get("conversation_file")
        expected = case.get("expected_items", [])
        should_not = case.get("should_not_extract", [])

        if conv_file:
            conv_path = Path(conv_file).expanduser()
            if not conv_path.exists():
                logger.warning("Case %s: file not found %s", case_id, conv_path)
                continue
            conversation = cc_parser.parse(str(conv_path))
            if conversation is None:
                logger.warning("Case %s: parse returned None", case_id)
                continue
            text = cc_parser.format_for_extraction(conversation)
        else:
            # Inline conversation text
            text = case.get("conversation_text", "")
            if not text:
                logger.warning("Case %s: no conversation content", case_id)
                continue

        # Extract
        try:
            extracted = extractor.extract_knowledge(text)
        except Exception as e:
            logger.error("Case %s: extraction failed: %s", case_id, e)
            continue

        # Match against expected
        matched_expected = set()
        type_correct = 0

        for item in extracted:
            is_match = False
            for i, exp in enumerate(expected):
                if i in matched_expected:
                    continue
                content_match = exp.get("content_contains", "").lower()
                if content_match and content_match in item.content.lower():
                    is_match = True
                    matched_expected.add(i)
                    type_correct += 1 if item.type == exp.get("type") else 0
                    break

            if is_match:
                total_tp += 1
            else:
                total_fp += 1
                if not expected:
                    noise_false_positives += 1

        total_fn += len(expected) - len(matched_expected)
        total_extracted += len(extracted)

        if not expected:
            noise_cases += 1

    # Calculate metrics
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    type_accuracy = type_correct / total_extracted if total_extracted > 0 else 0
    noise_rate = noise_false_positives / noise_cases if noise_cases > 0 else 0

    metrics = {
        "cases": len(cases),
        "precision": round(precision, 2),
        "recall": round(recall, 2),
        "f1": round(f1, 2),
        "type_accuracy": round(type_accuracy, 2),
        "noise_rate": round(noise_rate, 2),
    }

    # Print report
    print(f"\nPrompt Eval — current")
    print("─" * 30)
    print(f"Cases:     {metrics['cases']}")
    print(f"Precision: {metrics['precision']}")
    print(f"Recall:    {metrics['recall']}")
    print(f"F1:        {metrics['f1']}")
    print(f"Type Acc:  {metrics['type_accuracy']}")
    print(f"Noise:     {noise_false_positives}/{noise_cases} noise cases triggered extraction")

    return metrics
