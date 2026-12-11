"""Export the completed November 24 benchmark without private request material."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean
from tempfile import TemporaryDirectory

from qwen_bench.host import verified_restoration
from qwen_bench.judge import MODEL as JUDGE_MODEL
from qwen_bench.judge import RUBRIC, SCHEMA, prepare_item
from qwen_bench.mtp_validation import mtp_log_evidence
from qwen_bench.report import load_trials
from qwen_bench.workloads import digest, objective_score

RUNS = {"main": "20261124-final-main", "warm": "20261124-final-warm"}
SCHEMES = {"main": "post-template-two-word-v1", "warm": "native-warm-chat"}
DIAGNOSTIC = "20261124-omlx-mtp-norm-diagnostic"
CONFIGURATIONS = ("omlx-ar-native", "omlx-mtp-native", "mtplx-ar", "mtplx-mtp", "ollama-ar")
PROFILES = ("plain", "hermes", "openclaw")
PAIRS = (("plain", "plain"), ("hermes", "hermes"), ("openclaw", "openclaw"), ("hermes", "openclaw"))
PERFORMANCE = tuple(f"perf-{i:02d}" for i in range(16))
QUALITY = tuple(f"{kind}-{i}" for kind in ("math", "json", "judge") for i in range(8))
QUALITY_C4 = ("math-0", "json-0", "judge-2", "judge-6")
FINISH = ("stop", "length", "tool_calls")
TRIAL_METRICS = (
    "concurrency", "requested_requests", "successful_requests", "makespan_s", "content_makespan_s",
    "successful_requests_per_min", "successful_generations_per_min", "completed_answers",
    "completed_answers_per_min", "output_tokens", "aggregate_tok_s", "aggregate_content_tok_s",
    "pairwise_generated_window_overlap_s",
)
REQUEST_METRICS = (
    "success", "client_queue_s", "ttft_generated_s", "ttft_visible_s", "ready_to_first_visible_s",
    "content_latency_s", "ready_to_last_content_s", "terminal_latency_s", "ready_to_terminal_s",
    "decode_tok_s", "server_generation_tok_s", "output_tokens", "input_tokens", "generated_chunks",
    "max_chunk_gap_s",
)
SOURCE_NAMES = tuple(
    f"qwen_bench/{name}.py" for name in (
        "client", "metrics", "workloads", "experiment", "host", "launch", "mtp_validation", "mtp_norm_overlay",
    )
)
MODEL_FILES = ("config.json", "tokenizer_config.json", "model.safetensors.index.json")
KERNELS = ("attention", "lowbit", "oqh", "quant_matmul", "sparse_index")
NORM_KEYS = ("mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight")
OVERLAY_HASHES = ("patched_source_sha256", "source_config_sha256", "config_sha256", "mtp_header_sha256")
PROOF_HASHES = ("summary_sha256", "approval_sha256", "restoration_sha256")
CHECKPOINT = "Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed"


def read_json(path):
    return json.loads(path.read_text())


def public_numbers(raw, keys):
    """Copy only named finite numbers, booleans and nulls."""
    fields = {}
    for key in keys:
        value = raw.get(key)
        if value is not None and type(value) not in (bool, int, float):
            raise ValueError(f"Invalid numeric field: {key}")
        if type(value) is float and not math.isfinite(value):
            raise ValueError(f"Non-finite numeric field: {key}")
        fields[key] = value
    return fields


def sha(value, size=64):
    return isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{size}}}", value) is not None


def allowed_hashes(raw, keys, size=64):
    return {key: raw[key] for key in keys if sha(raw.get(key), size)}


def count(value):
    return type(value) is int and value >= 0


def expected_conditions(stage):
    backlog = tuple(
        (f"{PROFILES[1+i%2]}-{task}", PROFILES[1+i%2], task) for i, task in enumerate(PERFORMANCE)
    )
    for label in CONFIGURATIONS:
        if stage == "warm":
            for c in (1, 2, 4):
                yield f"warm-throughput-{label}-c{c}", label, c, "warm_backlog", backlog
            continue
        for repeat in range(3):
            for c in (1, 2, 4):
                yield f"throughput-r{repeat}-{label}-c{c}", label, c, "cold_backlog", backlog
            for index in range(1 if repeat == 2 else 2):
                for profile in PROFILES:
                    yield (f"single-{profile}-r{repeat}-{index}-{label}", label, 1, "singleton",
                           ((profile, profile, PERFORMANCE[0]),))
                for left, right in PAIRS:
                    yield (f"pair-{left}-{right}-r{repeat}-{index}-{label}", label, 2, "pair",
                           ((left + "-0", left, PERFORMANCE[0]), (right + "-1", right, PERFORMANCE[0])))
        for c, tasks in ((1, QUALITY), (4, QUALITY_C4)):
            yield f"quality-{label}-c{c}", label, c, "quality", tuple(
                (f"{profile}-{task}", profile, task) for task in tasks for profile in PROFILES[1:]
            )


def validate_completed_stage(root, stage):
    if root.name != RUNS[stage]:
        raise ValueError(f"Unexpected {stage} run identifier")
    events = [json.loads(line) for line in (root / "progress.jsonl").read_text().splitlines() if line.strip()]
    starts = [i for i, event in enumerate(events) if event.get("event") == "experiment_start"]
    if not starts:
        raise ValueError(f"No {stage} experiment start")
    latest = starts[-1]
    start = events[latest]
    if start.get("stage") != stage or set(start.get("engines", ())) != set(CONFIGURATIONS):
        raise ValueError(f"Unexpected {stage} engine coverage")
    terminal = [e["event"] for e in events[latest+1:] if e["event"] in ("timing_complete", "services_restored")]
    if terminal != ["timing_complete", "services_restored"]:
        raise ValueError(f"Missing timing/restoration completion for latest {stage} attempt")

    # Receipts record the absolute path on the measuring host. The run can be copied elsewhere.
    receipt_name = Path(start["receipt"]).name
    receipts = {p.name: read_json(p) for p in root.glob("restore-*.json")}
    if receipt_name not in receipts or any(not verified_restoration(v) for v in receipts.values()):
        raise ValueError(f"Unverified {stage} restoration receipts")

    frozen = read_json(root / "frozen-inputs.json")
    if (frozen.get("stage") != stage or frozen.get("isolation_scheme") != SCHEMES[stage]
            or tuple(frozen.get("engines", ())) != tuple(start["engines"])):
        raise ValueError(f"Stale {stage} frozen protocol metadata")
    return frozen


def cache_measurements(trial, stage, requests, label):
    evidence = trial["cache_evidence"]
    state, counts = evidence.get("observed"), evidence.get("counts")
    if not isinstance(counts, list) or len(counts) != len(requests):
        raise ValueError("Invalid cache counter coverage")
    if all(count(n) for n in counts):
        peak = max(counts)
        derived = "cold" if peak == 0 else "header_only" if peak <= 4 else "reused"
    elif all(n is None or count(n) for n in counts):
        derived = "unverified"
    else:
        raise ValueError("Invalid cache counters")
    if stage == "main":
        if state != derived or (state != "cold" and not (label == "ollama-ar" and state == "header_only")):
            raise ValueError("Invalid or unverified cold cache evidence")
        audit = trial["prompt_token_audit"]
        if len(audit) != len(requests) or any(
            item["request_id"] != row["id"] or not count(item.get("expected"))
            or item["expected"] != item.get("reported") or item["expected"] != row["metrics"].get("input_tokens")
            or not sha(item.get("prompt_sha256"))
            for item, row in zip(audit, requests)
        ):
            raise ValueError("Cold prompt token audit failed")
        if trial.get("valid_for_cold_comparison") is not (state == "cold"):
            raise ValueError("Inconsistent cold cache evidence")
    elif state != derived:
        raise ValueError("Inconsistent warm replay cache evidence")
    return state, counts


def memory_summary(path):
    if not path.is_file():
        raise ValueError(f"Missing host telemetry: {path.parent.name}")
    try:
        data = read_json(path)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid host telemetry JSON: {path.parent.name}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("samples"), list):
        raise ValueError(f"Invalid host telemetry samples: {path.parent.name}")
    samples = [data.get("before"), *data["samples"], data.get("after")]
    if any(not isinstance(sample, dict) for sample in samples):
        raise ValueError(f"Invalid host telemetry sample: {path.parent.name}")
    swap, compressor, wired, swap_in, swap_out = [], [], [], [], []
    for sample in samples:
        swap_usage = sample.get("swap")
        match = re.search(r"\bused\s*=\s*(\d+(?:\.\d+)?)([KMGTP])\b", swap_usage) if isinstance(swap_usage, str) else None
        swap.append(round(float(match[1]) * 1024 ** ("KMGTP".index(match[2]) + 1)) if match else None)
        vm = sample.get("vm_stat")
        if not isinstance(vm, str):
            vm = ""
        page_size = re.search(r"\bpage size of (\d+) bytes\b", vm)
        for line, values in (("Swapins", swap_in), ("Swapouts", swap_out)):
            pages = re.search(rf"^{line}:\s*(\d+)\.?\s*$", vm, re.M)
            values.append(int(pages[1]) if pages else None)
        for line, values in (("Pages occupied by compressor", compressor), ("Pages wired down", wired)):
            pages = re.search(rf"^{line}:\s*(\d+)\.?\s*$", vm, re.M)
            values.append(int(pages[1]) * int(page_size[1]) if pages and page_size else None)

    def peak(values):
        return max((v for v in values if v is not None), default=None)

    def delta(values):
        return values[-1]-values[0] if values[-1] is not None and values[0] is not None and values[-1]>=values[0] else None

    return {
        "samples": len(samples), "sampled_swap_used_peak_bytes": peak(swap),
        "swap_used_delta_bytes": swap[-1] - swap[0] if swap[-1] is not None and swap[0] is not None else None,
        "swap_in_pages_delta": delta(swap_in), "swap_out_pages_delta": delta(swap_out),
        "sampled_compressor_peak_bytes": peak(compressor), "sampled_wired_peak_bytes": peak(wired),
    }


MTPLX_CORE_COUNTERS = ("drafted_tokens", "accepted_drafts", "rejected_drafts", "verify_calls", "mtp_depth")
MTPLX_CONTEXT_COPY_COUNTERS = (
    "context_copy_probes", "context_copy_rounds", "context_copy_drafted_tokens", "context_copy_accepted_blocks",
    "context_copy_accepted_tokens", "context_copy_suspensions", "context_copy_capacity_growths",
)


def mtplx_speculation(path, label):
    status, latest = "metrics_file_missing", {}
    if path.is_file():
        try:
            data = read_json(path)
        except json.JSONDecodeError:
            status = "invalid_metrics_json"
        else:
            raw_latest = data.get("latest") if isinstance(data, dict) else None
            status = "latest_counters_incomplete" if isinstance(raw_latest, dict) else "latest_metrics_missing"
            latest = raw_latest if isinstance(raw_latest, dict) else {}
    counters = {key: latest[key] if count(latest.get(key)) else None
                for key in (*MTPLX_CORE_COUNTERS, *MTPLX_CONTEXT_COPY_COUNTERS)}
    depth_counts = {}
    for key in ("accepted_by_depth", "drafted_by_depth"):
        values = latest.get(key)
        depth_counts[key] = values if isinstance(values, list) and all(count(n) for n in values) else None
    mode, context_copy_active = latest.get("generation_mode"), latest.get("context_copy_active")
    available = all(counters[key] is not None for key in MTPLX_CORE_COUNTERS)
    return {
        "source": "mtplx_metrics_latest", "scope": "last_request_at_trial_end",
        "requested_decoder": "mtp" if label == "mtplx-mtp" else "ar",
        "available": available, "status": "observed" if available else status,
        "generation_mode": mode if mode in ("ar", "mtp") else None,
        "context_copy_active": context_copy_active if type(context_copy_active) is bool else None,
        **counters, **depth_counts,
    }


def omlx_speculation(text, requested):
    evidence = mtp_log_evidence(text or "")
    segments = evidence["segments"]
    lines = (text or "").splitlines()
    segment_lines = [lines[segment["line"] - 1] for segment in segments]
    emits = [int(m[1]) for line in segment_lines
             if (m := re.search(r"\bemits\[init=\d+,draft=(\d+),bonus=\d+,verify=\d+\]", line))]
    copy = [tuple(map(int, m.groups())) for line in segment_lines
            if (m := re.search(r"\bcopy=(\d+)/(\d+)\b", line))]
    trace = [cycle for cycle in evidence["multirow_verify_observations"] if cycle["rows"] > 1]
    activations = len(evidence["multirow_activations"])
    parks = len(evidence["parked_at_lines"])
    available = bool(segments or trace or activations or parks)
    return {
        "source": "omlx_info_log_excerpt", "scope": "observed_segments_in_trial_log_excerpt",
        "requested_decoder": "mtp" if requested else "ar", "mtp_requested": requested,
        "available": available, "status": log_status(text, available),
        "observed_segments": len(segments) if text is not None else None,
        "observed_request_uids": len({s["uid"] for s in segments}) if text is not None else None,
        "head_accepted": sum(s["accepted"] for s in segments) if segments else None,
        "head_examined_positions": sum(s["examined_draft_positions"] for s in segments) if segments else None,
        "draft_emits": sum(emits) if emits else None, "draft_emit_segments": len(emits) if text is not None else None,
        "context_copy_accepted": sum(a for a, _ in copy) if copy else None,
        "context_copy_drafted": sum(d for _, d in copy) if copy else None,
        "context_copy_segments": len(copy) if text is not None else None,
        "batch_activation_messages": activations if text is not None else None,
        "batch_parking_messages": parks if text is not None else None,
        "observed_multirow_verify_cycles": len(trace) if text is not None else None,
        "multirow_verify_trace_observed": bool(trace) if text is not None else None,
        "multirow_head_acceptance_observed": evidence["multirow_acceptance_observed"] if text is not None else None,
    }


def log_status(text, available):
    if text is None:
        return "log_excerpt_missing"
    return "observed" if available else "no_matching_log_entries"


def ollama_speculation(text):
    stats = re.findall(r"\bspeculative decode stats\b[^\n]*?\bdrafted=(\d+)\s+accepted=(\d+)", text or "")
    return {
        "source": "ollama_info_log_excerpt", "scope": "observed_request_summaries_in_trial_log_excerpt",
        "requested_decoder": "default_speculation",
        "available": bool(stats), "status": log_status(text, bool(stats)),
        "observed_request_summaries": len(stats) if text is not None else None,
        "drafted_tokens": sum(int(d) for d, _ in stats) if stats else None,
        "accepted_tokens": sum(int(a) for _, a in stats) if stats else None,
    }


def speculation_summary(directory, endpoint):
    label = endpoint["label"]
    if label.startswith("mtplx"):
        return mtplx_speculation(directory / "metrics.json", label)
    excerpt = directory / "server-log-excerpt.txt"
    text = excerpt.read_text(errors="replace") if excerpt.is_file() else None
    if label == "ollama-ar":
        return ollama_speculation(text)
    requested = endpoint.get("mtp_requested")
    if requested is not (label == "omlx-mtp-native"):
        raise ValueError(f"oMLX MTP setting does not match the verified trial endpoint: {directory.name}")
    return omlx_speculation(text, requested)


def measurements(root, stage):
    expected = {row[0]: row[1:] for row in expected_conditions(stage)}
    # Archived retry directories and warmup/priming checkpoints are kept outside the measured matrix.
    measured_prefixes = ("throughput-", "warm-throughput-", "single-", "pair-", "quality-")
    trials = {t["condition"]: t for t in load_trials(root) if t["condition"].startswith(measured_prefixes)}
    if trials.keys() != expected.keys():
        raise ValueError(f"Incomplete or unexpected {stage} condition coverage")
    output, quality = [], {}
    payloads = defaultdict(set)
    for condition, (label, c, workload, schedule) in expected.items():
        trial = trials[condition]
        if trial.get("validated") is not True:
            raise ValueError(f"Invalid trial checkpoint: {condition}")
        endpoint = trial["endpoint"]
        requests = trial["requests"]
        n = len(schedule)
        if (endpoint.get("label") != label or trial["concurrency"] != c
                or endpoint.get("cache_condition") != ("cold-prefix" if stage == "main" else "warm-prefix")
                or trial["requested_requests"] != n or trial["successful_requests"] != n
                or len(requests) != n):
            raise ValueError(f"Invalid measured request success or trial identity: {condition}")
        cache, cached_tokens = cache_measurements(trial, stage, requests, label)
        if stage == "main":
            payload = trial.get("input_payload_sha256")
            if not sha(payload):
                raise ValueError("Missing cold same-payload verification")
            group = condition.removesuffix("-" + label) if workload in ("singleton", "pair") else condition.replace(label, "")
            payloads[group].add(payload)
        public_requests = []
        for row, (identifier, profile, task) in zip(requests, schedule):
            if (row["id"], row["profile"], row["task_id"]) != (identifier, profile, task):
                raise ValueError(f"Unexpected request coverage: {condition}")
            finish = row.get("finish_reason")
            if (finish not in FINISH or row.get("error") is not None
                    or row.get("transport_complete") is not True or row.get("generation_success") is not True
                    or row["metrics"].get("success") is not True):
                raise ValueError(f"Unverified request success: {condition}")
            if type(row.get("answer_complete")) is not bool or row.get("truncated") is not (finish == "length"):
                raise ValueError(f"Inconsistent request completion: {condition}")
            public_requests.append({
                "id": identifier, "profile": profile, "task_id": task, "finish_reason": finish,
                **public_numbers(row, ("transport_complete", "truncated", "generation_success", "answer_complete")),
                "metrics": public_numbers(row["metrics"], REQUEST_METRICS),
            })
            if workload == "quality":
                quality[(condition, identifier)] = (label, c, profile, task, row)
        output.append({
            **public_numbers(trial, TRIAL_METRICS), "run_id": RUNS[stage], "condition": condition,
            "configuration": label, "workload": workload, "cache_state": cache, "cached_tokens": cached_tokens,
            "cache_requested": endpoint["cache_condition"],
            "primary_same_payload": stage == "main" and label != "ollama-ar" and cache == "cold",
            "truncated_requests": sum(r["truncated"] for r in public_requests), "requests": public_requests,
            "telemetry": memory_summary(root / condition / "host-telemetry.json"),
            "speculation": speculation_summary(root / condition, endpoint),
        })
    if any(len(values) != 1 for values in payloads.values()):
        raise ValueError("Cold same-payload audit differs across configurations")
    return output, quality


def evaluation(root, quality, frozen):
    tasks = read_json(root / "tasks.json")
    if digest(tasks) != frozen["tasks"]:
        raise ValueError("Quality tasks differ from the frozen workload")
    tasks = {task["id"]: task for task in tasks["quality"]}
    if set(tasks) != set(QUALITY):
        raise ValueError("Unexpected quality task coverage")

    scores, agreement, details = [], [], []
    coverage = defaultdict(list)
    answers = {}
    candidates = set()
    for key, (label, c, profile, task_id, row) in quality.items():
        task = tasks[task_id]
        score = objective_score(task, row["text"])
        detail = {
            "condition": key[0], "id": key[1], "configuration": label, "concurrency": c, "profile": profile,
            "task_id": task_id, "objective_applicable": score["applicable"], "objective_passed": score["passed"],
            "judge_eligible": task["kind"] == "judge", "judge_quarantined": False,
            "correctness": None, "instruction_following": None,
        }
        if detail["judge_eligible"]:
            candidates.add(key)
        scores.append(detail)
        details.append((key, detail))
        coverage[(label, c, profile)].append(detail)
        answers[(label, c, key[1])] = row["text"]

    path = root / "claude-grades"
    mapping = {}
    for item in read_json(path / "mapping.json"):
        key = (item["condition"], item["request_id"])
        if key not in candidates or key in mapping or not sha(item.get("grade_id")):
            raise ValueError("Invalid judge coverage mapping")
        label, c, profile, task, row = quality[key]
        if (label, c, profile, task, row["truncated"]) != (
            item["engine"], item["concurrency"], item["profile"], item["task_id"], item["truncated"],
        ):
            raise ValueError("Judge mapping disagrees with the submitted quality trial")
        identifier = digest({
            "item": prepare_item(tasks[task], row), "rubric": RUBRIC, "model": JUDGE_MODEL, "schema": SCHEMA,
        })
        if item["grade_id"] != identifier:
            raise ValueError("Judge grade identity differs from the screened quality submission")
        mapping[key] = identifier
    quarantines = read_json(path / "quarantined.json")
    withheld = {(entry["condition"], entry["request_id"]) for entry in quarantines}
    if (withheld & mapping.keys() or (withheld | mapping.keys()) != candidates
            or len(withheld) != len(quarantines)):
        raise ValueError("Incomplete or duplicate judge coverage")

    unique = set(mapping.values())
    raw_summary = read_json(path / "summary.json")
    overview = public_numbers(raw_summary, (
        "unique_answers", "complete", "quarantined_answers", "actual_cost_usd", "reserved_ceiling_usd", "errors",
    ))
    if (raw_summary.get("model") != JUDGE_MODEL or not unique
            or overview["unique_answers"] != len(unique) or overview["complete"] != len(unique)
            or overview["quarantined_answers"] != len(withheld) or overview["errors"] != 0):
        raise ValueError("Incomplete judge coverage summary")
    grades = {}
    cost, reserved = [], []
    for identifier in sorted(unique):
        record = read_json(path / f"grade-{identifier}.json")
        grade = record.get("grade", {})
        if (record.get("status") != "complete" or record.get("id") != identifier
                or any(not count(grade.get(k)) or grade[k] > 4 for k in ("correctness", "instruction_following"))):
            raise ValueError("Missing completed numeric judge result")
        grades[identifier] = public_numbers(grade, ("correctness", "instruction_following"))
        cost.append(record["actual_usd"])
        reserved.append(max(record["actual_usd"], record["reserved_usd"]))
    if (not math.isclose(sum(cost), overview["actual_cost_usd"], abs_tol=1e-10)
            or not math.isclose(sum(reserved), overview["reserved_ceiling_usd"], abs_tol=1e-10)):
        raise ValueError("Judge cost does not reconcile with completed grade receipts")
    for key, row in details:
        row["judge_quarantined"] = key in withheld
        if key in mapping:
            row.update(grades[mapping[key]])

    summaries = []
    for (configuration, c, profile), rows in sorted(coverage.items()):
        judged = [row for row in rows if row["correctness"] is not None]
        summaries.append({
            "configuration": configuration, "concurrency": c, "profile": profile, "quality_requests": len(rows),
            "objective_applicable": sum(r["objective_applicable"] for r in rows),
            "objective_passed": sum(r["objective_passed"] is True for r in rows),
            "judge_eligible": sum(r["judge_eligible"] for r in rows), "judge_scored": len(judged),
            "judge_quarantined": sum(r["judge_quarantined"] for r in rows),
            "mean_correctness": mean(r["correctness"] for r in judged) if judged else None,
            "mean_instruction_following": mean(r["instruction_following"] for r in judged) if judged else None,
        })
    comparisons = [(a, b, c, c) for a, b in (
        ("omlx-ar-native", "omlx-mtp-native"), ("mtplx-ar", "mtplx-mtp"),
    ) for c in (1, 4)]
    comparisons += [(label, label, 1, 4) for label in CONFIGURATIONS]
    for left, right, c1, c2 in comparisons:
        pairs = [
            (text, answers[(right, c2, identifier)])
            for (label, c, identifier), text in answers.items()
            if label == left and c == c1 and (right, c2, identifier) in answers
        ]
        agreement.append({
            "left_configuration": left, "right_configuration": right, "left_concurrency": c1,
            "right_concurrency": c2, "matching": sum(a == b for a, b in pairs), "total": len(pairs),
        })

    overview.update(model=JUDGE_MODEL, candidate_answers=len(candidates), scored_answers=len(mapping))
    return {"schema_version": 1, "coverage": summaries, "scores": scores, "agreement": agreement}, overview


def provenance(root, frozen):
    raw = read_json(root / "manifest.json")
    checkpoint = raw["checkpoint"]
    if checkpoint.get("repo") != CHECKPOINT:
        raise ValueError("Unexpected comparison checkpoint")
    engines, status = {}, {}
    for label in ("omlx", "omlx-native", "mtplx", "ollama"):
        engine = raw["engines"][label]
        version_keys = ("mlx", "mlx-lm", "omlx", "mtplx")
        engine_versions = {}
        for key in version_keys:
            value = engine.get(key)
            if isinstance(value, str) and re.fullmatch(r"\d+\.\d+\.\d+(?:\.dev\d+\+g[0-9a-f]+)?", value):
                engine_versions[key] = value
        if label == "ollama":
            engine_versions["version"] = [v for v in engine["version"] if re.fullmatch(r"\d+\.\d+\.\d+", v)]
        engines[label] = engine_versions
        if label.startswith("omlx"):
            kernels = engine.get("native_kernels", {}).get("status", {})
            status[label] = {name: kernels[name].get("available") is True for name in KERNELS if name in kernels}

    native = raw["native_controls"]
    overlay = native.get("mtp_norm_overlay") or raw.get("mtp_norm_overlay", {})
    overlay_hashes = allowed_hashes(overlay, OVERLAY_HASHES)
    norm_hashes = allowed_hashes(overlay.get("norm_vectors_sha256", {}), NORM_KEYS)
    if (len(overlay_hashes) != len(OVERLAY_HASHES) or len(norm_hashes) != len(NORM_KEYS)
            or native.get("model_config_sha256") != overlay_hashes["config_sha256"] or native.get("log_level") != "info"):
        raise ValueError("Invalid native overlay provenance")

    binary_hashes = raw["engines"]["omlx-native"]["native_kernels"]["binary_sha256"]
    allowed_binaries = {
        name for name in binary_hashes if re.fullmatch(
            r"(attention|lowbit|oqh|quant_matmul|sparse_index)/"
            r"(_ext\.cpython-\d+-darwin\.so|omlx_(attention|lowbit|oqh|quant_matmul|sparse_index)_kernels(_nax)?\.metallib)",
            name,
        )
    }
    proof = read_json(root / "mtp-acceptance-proof.json")
    proof_hashes = allowed_hashes(proof, PROOF_HASHES)
    if proof.get("run_id") != DIAGNOSTIC or len(proof_hashes) != len(PROOF_HASHES):
        raise ValueError("Missing pinned native MTP acceptance proof")

    hardware = {}
    for key, pattern in (
        ("chip", r"^\s*Chip:\s*(Apple M\d+(?: Max| Ultra| Pro)?)\s*$"),
        ("cpu_cores", r"^\s*Total Number of Cores:\s*(\d+)"),
        ("unified_memory_gib", r"^\s*Memory:\s*(\d+) GB\s*$"),
    ):
        value = re.search(pattern, raw["hardware"], re.M)
        if value:
            hardware[key] = value[1] if key == "chip" else int(value[1])
    os_version = re.search(r"^ProductVersion:\s*(\d+\.\d+(?:\.\d+)?)\s*$", raw["os"], re.M)
    if os_version:
        hardware["os"] = "macOS " + os_version[1]

    ollama = raw["engines"]["ollama"]
    config_digest = ollama.get("config_digest", "")
    ollama_package = allowed_hashes(ollama, ("model_manifest_sha256",))
    if config_digest.startswith("sha256:") and sha(config_digest.removeprefix("sha256:")):
        ollama_package["config_digest"] = config_digest
    if count(ollama.get("layers")):
        ollama_package["layers"] = ollama["layers"]
    python = re.match(r"\d+\.\d+\.\d+\b", raw.get("python", ""))
    return {
        "run_ids": list(RUNS.values()), "date": "2026-11-24", "configuration_scope": list(CONFIGURATIONS),
        "protocols": SCHEMES, "hardware": hardware, "harness_python": python[0] if python else None,
        "installed_engines": engines, "native_kernel_availability": status,
        "native_binary_sha256": allowed_hashes(binary_hashes, sorted(allowed_binaries)),
        "checkpoint": {"repo": CHECKPOINT, **allowed_hashes(checkpoint, ("revision", "omlx_source_commit"), size=40)},
        "model_metadata_sha256": {label: allowed_hashes(raw[label], MODEL_FILES) for label in ("original", "omlx_compat")},
        "ollama_model_package": ollama_package,
        "native_model_config_sha256": native["model_config_sha256"],
        "mtp_norm_overlay": {**overlay_hashes, "norm_vectors_sha256": norm_hashes},
        "mtp_acceptance_proof": {"run_id": DIAGNOSTIC, **proof_hashes},
        "frozen_harness_source_sha256": allowed_hashes(frozen["source"], SOURCE_NAMES),
        "timing_and_restoration_verified": True,
    }


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def diagnostic_summary(root, pinned):
    summary_path = root / "summary.json"
    raw = read_json(summary_path)
    receipt_name = Path(raw["restoration_receipt"]).name
    if root.name != DIAGNOSTIC or not re.fullmatch(r"restore-\d+\.json", receipt_name):
        raise ValueError("Unexpected norm diagnostic identifiers")
    receipt = root / receipt_name
    if (raw.get("restoration_verified") is not True or not verified_restoration(read_json(receipt))
            or raw.get("require_positive_acceptance") is not True
            or pinned["summary_sha256"] != file_sha(summary_path)
            or pinned["approval_sha256"] != file_sha(root / "overlay-approval.json")
            or pinned["restoration_sha256"] != file_sha(receipt)):
        raise ValueError("Norm diagnostic differs from the verified native acceptance proof")
    trials = {t["condition"]: t for t in load_trials(root)}
    conditions = []
    for row in raw["conditions"]:
        mode, c = row["mode"], row["concurrency"]
        if mode not in ("ar", "mtp") or c not in (1, 2, 4):
            raise ValueError("Unexpected norm diagnostic conditions")
        trial = trials.get(f"{mode}-c{c}", {})
        if (trial.get("validated") is not True or trial.get("successful_requests") != row["successful"]
                or row["successful"] != row["requested"]):
            raise ValueError("Invalid norm diagnostic checkpoint")
        evidence = row["segment_evidence"]
        conditions.append({
            "mode": mode,
            **public_numbers(row, ("concurrency", "requested", "successful", "objective_total", "objective_passed",
                                   "drafted", "accepted", "draft_emits", "makespan_s", "aggregate_tok_s")),
            "multirow_acceptance_observed": evidence.get("multirow_acceptance_observed") is True,
            "multirow_verification_cycles": len(evidence.get("multirow_verify_observations", [])),
        })
    if len(conditions) != 6 or {(r["mode"], r["concurrency"]) for r in conditions} != {
        (mode, c) for mode in ("ar", "mtp") for c in (1, 2, 4)
    }:
        raise ValueError("Incomplete norm diagnostic coverage")
    return {
        "schema_version": 1, "run_id": DIAGNOSTIC, "restoration_verified": True, "conditions": conditions,
        "exact_agreement": {c: public_numbers(raw["exact_agreement"][c], ("matching", "total")) for c in ("1", "2", "4")},
    }


def integration_summary(path):
    """Offline copies require the completed pipeline status and private receipts under project/runs."""
    from scripts.check_agent_integration import verify_saved_integration

    path = Path(path).absolute()
    raw = verify_saved_integration(path.parent.parent.parent, path)
    status = raw["status"]
    hashes_unchanged = raw["configuration_hashes_unchanged"]
    clients = [
        {"profile": client["profile"], **public_numbers(client, (
            "success", "returncode", "exact_final_value", "end_to_end_s", "llm_requests", "tool_result_requests",
            "tool_result_contains_fixture", "first_request_contained_fixture", "timed_out", "rejected_toolsets",
        ))}
        for client in raw["clients"]
    ]
    return {
        "schema_version": 1, "status": status, "target_configuration": "production-mtplx-restored",
        "concurrent_clients": 2, "restricted_to_file_read": True, "timing_comparison_eligible": False,
        "configuration_hashes_unchanged": hashes_unchanged, "clients": clients,
        **public_numbers(raw, ("first_dispatch_gap_s",)),
    }


def export_results(main, warm, output, diagnostic=None, integration=None):
    main, warm, output = map(Path, (main, warm, output))
    if output.exists() or output.is_symlink():
        raise FileExistsError("Export destination already exists")
    main_frozen = validate_completed_stage(main, "main")
    warm_frozen = validate_completed_stage(warm, "warm")
    if any(main_frozen[key] != warm_frozen[key] for key in ("source", "tasks", "prompts")):
        raise ValueError("Main and warm frozen inputs disagree")
    main_provenance, warm_provenance = provenance(main, main_frozen), provenance(warm, warm_frozen)
    if main_provenance != warm_provenance:
        raise ValueError("Main and warm runtime provenance differs")
    cold, quality = measurements(main, "main")
    warmed, _ = measurements(warm, "warm")
    quality_results, judge = evaluation(main, quality, main_frozen)
    files = {
        "measurements.json": {
            "schema_version": 1, "scope": "November 24 final comparison using post-template cold isolation and separate warm chat replay",
            "trials": cold + warmed,
        },
        "provenance.json": main_provenance, "quality.json": quality_results, "judge-summary.json": judge,
    }
    if diagnostic is not None:
        files["norm-diagnostic.json"] = diagnostic_summary(Path(diagnostic), main_provenance["mtp_acceptance_proof"])
    if integration is not None:
        files["actual-agent-integration.json"] = integration_summary(Path(integration))

    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name("." + output.name + ".export-lock")
    lock.mkdir()
    try:
        if output.exists() or output.is_symlink():
            raise FileExistsError("Export destination already exists")
        with TemporaryDirectory(prefix=".followup-export-", dir=output.parent) as temporary:
            stage = Path(temporary) / "snapshot"
            stage.mkdir()
            for name, value in files.items():
                (stage / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
            stage.rename(output)
    finally:
        lock.rmdir()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("main", "warm", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path)
    parser.add_argument("--integration-summary", type=Path)
    args = parser.parse_args()
    try:
        export_results(args.main, args.warm, args.output, args.diagnostic, args.integration_summary)
    except (FileNotFoundError, KeyError, TypeError, json.JSONDecodeError):
        parser.exit(1, "Export refused: required local inputs are missing or malformed.\n")
    except (FileExistsError, ValueError) as exc:
        parser.exit(1, f"Export refused: {exc}\n")


if __name__ == "__main__":
    main()
