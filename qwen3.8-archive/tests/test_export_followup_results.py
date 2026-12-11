import json
from pathlib import Path
import tempfile
import unittest
from scripts.export_followup_results import memory_summary

from qwen_bench.judge import MODEL, RUBRIC, SCHEMA, prepare_item
from qwen_bench.workloads import digest, performance_tasks, quality_tasks


LABELS = ("omlx-ar-native", "omlx-mtp-native", "mtplx-ar", "mtplx-mtp", "ollama-ar")
PROFILES = ("plain", "hermes", "openclaw")
QUALITY_TASKS = quality_tasks()
TASKS = {"performance": performance_tasks(), "quality": QUALITY_TASKS}
SECRET = "/private/HOSTNAME/SERIAL/prompt-tool-secret-sk-123"
RECEIPT = {"restored": True, "restore_errors": [], "config_hashes_changed": []}
HEX = "a" * 64


class MemoryActivityTest(unittest.TestCase):
    def test_swap_movement_is_retained_even_when_allocation_is_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'telemetry.json'
            before={'swap':'vm.swapusage: used = 5.00M','vm_stat':'Mach Virtual Memory Statistics: (page size of 16384 bytes)\nSwapins: 10.\nSwapouts: 20.\n'}
            after={**before,'vm_stat':'Mach Virtual Memory Statistics: (page size of 16384 bytes)\nSwapins: 13.\nSwapouts: 27.\n'}
            put(path,{'before':before,'samples':[],'after':after})
            value=memory_summary(path)
            self.assertEqual(value['swap_used_delta_bytes'],0)
            self.assertEqual(value['swap_in_pages_delta'],3)
            self.assertEqual(value['swap_out_pages_delta'],7)


def put(path, value):
    path.write_text(json.dumps(value))
    return value


def read(path):
    return json.loads(path.read_text())


def trial_checkpoint(directory, trial):
    directory.mkdir(exist_ok=True)
    put(directory / "trial.json", trial)
    put(directory / "complete.json", {"input_sha256": HEX, "trial_sha256": digest(trial)})


def make_trial(root, condition, configuration, concurrency, schedule, stage):
    requests = []
    counts = [1 if stage == "main" and configuration == "ollama-ar" else 0] * len(schedule)
    if stage == "warm" and configuration.startswith("omlx"):
        counts[0] = 2030
    cache = "reused" if counts[0] > 4 else "header_only" if counts[0] else "cold"
    for i, (identifier, profile, task) in enumerate(schedule):
        answer = task.get("reference", "answer") if task.get("kind") in ("exact", "json") else SECRET
        if configuration == "omlx-mtp-native" and concurrency == 4 and task.get("kind") == "exact":
            answer = "0"
        requests.append({
            "id": identifier, "profile": profile, "task_id": task["id"], "text": answer,
            "reasoning": SECRET, "events": [{"contents": SECRET}], "tool_parts": [SECRET],
            "error": None, "truncated": True, "transport_complete": True,
            "generation_success": True, "answer_complete": False, "finish_reason": "length",
            "metrics": {
                "success": True, "client_queue_s": i * 2, "ttft_visible_s": 1.5,
                "ready_to_first_visible_s": i * 2 + 1.5, "decode_tok_s": 2.25,
                "input_tokens": 2048, "output_tokens": 10, "unrecognized_metric": 123,
                "decode_rate_basis": SECRET,
            },
            "usage": {"prompt_tokens": 2048, "completion_tokens": 10, "private": SECRET},
        })
    n = len(requests)
    payload_suffix = condition.replace(configuration, "configuration")
    trial = {
        "endpoint": {"label": configuration, "cache_condition": "cold-prefix" if stage == "main" else "warm-prefix",
                     "server_log": SECRET},
        "concurrency": concurrency, "requested_requests": n, "successful_requests": n, "makespan_s": 6.,
        "content_makespan_s": 5., "successful_requests_per_min": n * 10.,
        "successful_generations_per_min": n * 10., "completed_answers": 0, "completed_answers_per_min": 0.,
        "output_tokens": 10 * n, "aggregate_tok_s": 10 * n / 6, "aggregate_content_tok_s": 2 * n,
        "pairwise_generated_window_overlap_s": 0.5,
        "cache_evidence": {"observed": cache, "counts": counts, "source": "response_usage", "raw": SECRET},
        "valid_for_cold_comparison": cache == "cold", "input_payload_sha256": digest(payload_suffix),
        "prompt_token_audit": [
            {"request_id": r["id"], "expected": 2048 if stage == "main" else None, "reported": 2048,
             "prompt_sha256": HEX} for r in requests
        ],
        "requests": requests,
    }
    if configuration.startswith("omlx"):
        trial["endpoint"]["mtp_requested"] = configuration == "omlx-mtp-native"
    trial_checkpoint(root / condition, trial)
    put(root / condition / "host-telemetry.json", {
        "before": {"swap": "vm.swapusage: used = 32.00M", "processes": SECRET}, "samples": [],
        "after": {"swap": "vm.swapusage: used = 32.00M", "processes": SECRET},
    })


def write_run(root, stage):
    root.mkdir()
    put(root / "frozen-inputs.json", {
        "stage": stage, "engines": list(LABELS), "prompts": HEX, "tasks": digest(TASKS),
        "source": {"qwen_bench/experiment.py": HEX, SECRET: HEX},
        "isolation_scheme": "post-template-two-word-v1" if stage == "main" else "native-warm-chat",
    })
    put(root / "tasks.json", TASKS)
    put(root / "manifest.json", {
        "hardware": f"Chip: Apple M4 Max\nTotal Number of Cores: 16\nMemory: 128 GB\nSerial Number: {SECRET}",
        "os": "ProductVersion:\t27.2.1\n", "python": "3.13.5 (main, ...)\n", "python_executable": SECRET,
        "engines": {
            "omlx-native": {
                "mlx": "0.32.4", "mlx-lm": "0.32.3.dev8+g0d4d3d04f", "omlx": "0.8.2",
                "runtime_venv": SECRET, "native_kernels": {
                    "status": {"attention": {"available": True, "import_error": SECRET}},
                    "binary_sha256": {"attention/omlx_attention_kernels.metallib": HEX, SECRET: HEX},
                },
            },
            "omlx": {"omlx": "0.8.2"},
            "mtplx": {"mtplx": "2.12.3"},
            "ollama": {"version": ["0.40.16"], "template": SECRET, "model_manifest_sha256": HEX,
                       "config_digest": "sha256:" + HEX, "layers": 3},
        },
        "checkpoint": {"repo": "Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed",
                       "revision": "b" * 40, "omlx_source_commit": "c" * 40, "target": SECRET},
        "original": {"config.json": HEX, SECRET: HEX}, "omlx_compat": {"config.json": HEX},
        "native_controls": {
            "log_level": "info", "model_directory": SECRET, "model_config_sha256": HEX,
            "mtp_norm_overlay": {
                "model_view": SECRET, "patched_source_sha256": HEX, "source_config_sha256": HEX,
                "config_sha256": HEX, "mtp_header_sha256": HEX, "norm_vectors_sha256": {
                    "mtp.pre_fc_norm_embedding.weight": HEX, "mtp.pre_fc_norm_hidden.weight": HEX,
                },
            },
        },
    })
    put(root / "mtp-acceptance-proof.json", {
        "run_id": "20261124-omlx-mtp-norm-diagnostic", "summary_sha256": HEX,
        "approval_sha256": HEX, "restoration_sha256": HEX,
    })
    put(root / "restore-123.json", {**RECEIPT, "private": SECRET})
    events = [
        {"event": "experiment_start", "stage": stage, "engines": list(LABELS),
         "receipt": SECRET + "/restore-123.json"},
        {"event": "timing_complete"}, {"event": "services_restored"},
    ]
    (root / "progress.jsonl").write_text("".join(json.dumps(row) + "\n" for row in events))
    perf = performance_tasks()
    backlog = [(f"{PROFILES[1+i%2]}-{task['id']}", PROFILES[1+i%2], task) for i, task in enumerate(perf)]
    for label in LABELS:
        if stage == "warm":
            for c in (1, 2, 4):
                make_trial(root, f"warm-throughput-{label}-c{c}", label, c, backlog, stage)
            continue
        for r in range(3):
            for c in (1, 2, 4):
                make_trial(root, f"throughput-r{r}-{label}-c{c}", label, c, backlog, stage)
            for i in range(1 if r == 2 else 2):
                for profile in PROFILES:
                    make_trial(root, f"single-{profile}-r{r}-{i}-{label}", label, 1,
                               [(profile, profile, perf[0])], stage)
                for left, right in (("plain", "plain"), ("hermes", "hermes"), ("openclaw", "openclaw"),
                                    ("hermes", "openclaw")):
                    make_trial(root, f"pair-{left}-{right}-r{r}-{i}-{label}", label, 2,
                               [(left + "-0", left, perf[0]), (right + "-1", right, perf[0])], stage)
        for c in (1, 4):
            quality = [(f"{profile}-{task['id']}", profile, task) for task in QUALITY_TASKS
                       if c == 1 or task["id"] in ("math-0", "json-0", "judge-2", "judge-6")
                       for profile in PROFILES[1:]]
            make_trial(root, f"quality-{label}-c{c}", label, c, quality, stage)


def write_grades(directory):
    directory.mkdir()
    mapping, quarantined = [], []
    grade_ids = {
        task["id"]: digest({"item": prepare_item(task, {"text": SECRET}), "rubric": RUBRIC,
                            "model": MODEL, "schema": SCHEMA})
        for task in QUALITY_TASKS if task["kind"] == "judge"
    }
    for label in LABELS:
        for c in (1, 4):
            for task in range(8) if c == 1 else (2, 6):
                for profile in PROFILES[1:]:
                    row = {"condition": f"quality-{label}-c{c}", "request_id": f"{profile}-judge-{task}",
                           "task_id": f"judge-{task}", "profile": profile, "engine": label, "concurrency": c,
                           "grade_id": grade_ids[f"judge-{task}"], "truncated": True}
                    if label == "ollama-ar" and c == 1 and task == 0 and profile == "hermes":
                        quarantined.append({"condition": row["condition"], "request_id": row["request_id"],
                                            "reason": SECRET})
                    else:
                        mapping.append(row)
    put(directory / "mapping.json", mapping)
    put(directory / "quarantined.json", quarantined)
    put(directory / "summary.json", {"model": MODEL, "unique_answers": 8,
                                    "complete": 8, "quarantined_answers": 1, "errors": 0,
                                    "actual_cost_usd": .008, "reserved_ceiling_usd": .08, "private": SECRET})
    for grade_id in grade_ids.values():
        put(directory / ("grade-" + grade_id + ".json"), {
            "id": grade_id, "status": "complete", "actual_usd": .001, "reserved_usd": .01,
            "grade": {"correctness": 3, "instruction_following": 4, "reason": SECRET},
        })


class FollowupExportTest(unittest.TestCase):
    def setUp(self):
        self.sandbox = tempfile.TemporaryDirectory()
        self.addCleanup(self.sandbox.cleanup)
        root = Path(self.sandbox.name)
        self.main = root / "20261124-final-main"
        self.warm = root / "20261124-final-warm"
        self.output = root / "public"
        write_run(self.main, "main")
        write_run(self.warm, "warm")
        write_grades(self.main / "claude-grades")

    def export(self, **options):
        from scripts.export_followup_results import export_results
        return export_results(self.main, self.warm, self.output, **options)

    def test_exports_validated_metrics_and_explicit_analysis_scopes(self):
        pair = self.main / "pair-hermes-openclaw-r0-0-omlx-ar-native"
        def snapshot(pages, swap):
            return {"vm_stat": f"Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
                               f"Pages occupied by compressor: {pages}.\nPages wired down: 128.\n",
                    "swap": f"vm.swapusage: total = 1024.00M used = {swap}M free = 1024.00M",
                    "processes": SECRET}
        put(pair / "host-telemetry.json",
            {"before": snapshot(64, 1), "samples": [snapshot(128, 5)], "after": snapshot(32, 3)})
        self.export()
        data = read(self.output / "measurements.json")
        self.assertEqual(data["schema_version"], 1)
        self.assertEqual(len(data["trials"]), 245)
        self.assertEqual(sum(len(t["requests"]) for t in data["trials"]), 1515)
        rows = {t["condition"]: t for t in data["trials"]}
        self.assertTrue(rows["throughput-r0-omlx-ar-native-c1"]["primary_same_payload"])
        ollama = rows["throughput-r0-ollama-ar-c1"]
        self.assertFalse(ollama["primary_same_payload"])
        self.assertEqual(ollama["cache_state"], "header_only")
        self.assertEqual(ollama["cached_tokens"], [1] * 16)
        self.assertEqual(rows["warm-throughput-mtplx-ar-c4"]["cache_state"], "cold")
        trial = rows[pair.name]
        self.assertEqual(trial["content_makespan_s"], 5.)
        self.assertEqual(trial["aggregate_tok_s"], 20 / 6)
        self.assertEqual(trial["aggregate_content_tok_s"], 4)
        self.assertEqual(trial["pairwise_generated_window_overlap_s"], .5)
        self.assertEqual(trial["successful_requests_per_min"], 20)
        self.assertEqual(trial["truncated_requests"], 2)
        self.assertEqual(trial["requests"][1]["metrics"]["ready_to_first_visible_s"], 3.5)
        self.assertEqual(trial["requests"][1]["metrics"]["decode_tok_s"], 2.25)
        self.assertEqual(trial["telemetry"]["sampled_compressor_peak_bytes"], 2097152)
        self.assertEqual(trial["telemetry"]["sampled_swap_used_peak_bytes"], 5242880)
        self.assertEqual(trial["telemetry"]["swap_used_delta_bytes"], 2097152)

    def test_excludes_private_fields_from_all_exports(self):
        self.export()
        for path in self.output.iterdir():
            self.assertNotIn(SECRET, path.read_text(), path.name)
        provenance = read(self.output / "provenance.json")
        self.assertEqual(provenance["checkpoint"]["revision"], "b" * 40)
        self.assertEqual(provenance["installed_engines"]["mtplx"]["mtplx"], "2.12.3")
        self.assertEqual(provenance["native_binary_sha256"], {"attention/omlx_attention_kernels.metallib": HEX})
        self.assertEqual(provenance["mtp_norm_overlay"]["patched_source_sha256"], HEX)
        row = read(self.output / "measurements.json")["trials"][0]["requests"][0]
        self.assertEqual(set(row) & {"text", "reasoning", "events", "tool_parts", "usage"}, set())
        self.assertNotIn("unrecognized_metric", row["metrics"])
        self.assertNotIn("decode_rate_basis", row["metrics"])

    def test_quality_scores_report_reference_and_judge_denominators(self):
        self.export()
        summary = read(self.output / "judge-summary.json")
        self.assertEqual(summary["complete"], 8)
        self.assertEqual(summary["actual_cost_usd"], .008)
        self.assertEqual(summary["candidate_answers"], 100)
        self.assertEqual(summary["scored_answers"], 99)
        self.assertEqual(summary["quarantined_answers"], 1)
        quality = read(self.output / "quality.json")
        self.assertEqual(sum(r["objective_applicable"] for r in quality["coverage"]), 180)
        focus = next(r for r in quality["coverage"] if r["configuration"] == "omlx-mtp-native"
                     and r["concurrency"] == 4 and r["profile"] == "hermes")
        self.assertEqual((focus["objective_passed"], focus["objective_applicable"]), (1, 2))
        self.assertEqual((focus["mean_correctness"], focus["mean_instruction_following"]), (3, 4))
        pair = next(r for r in quality["agreement"] if r["left_configuration"] == "omlx-ar-native"
                    and r["right_configuration"] == "omlx-mtp-native" and r["left_concurrency"] == 4)
        self.assertEqual((pair["matching"], pair["total"]), (6, 8))

    def test_refuses_missing_condition_without_creating_output(self):
        directory = self.main / "throughput-r0-omlx-ar-native-c1"
        (directory / "trial.json").unlink()
        with self.assertRaisesRegex(ValueError, "condition coverage"):
            self.export()
        self.assertFalse(self.output.exists())

    def test_refuses_tampered_trial_even_after_timing_completed(self):
        condition = self.main / "throughput-r0-omlx-ar-native-c1" / "trial.json"
        put(condition, {**read(condition), "aggregate_tok_s": 500})
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            self.export()
        self.assertFalse(self.output.exists())

    def test_refuses_failed_request_even_with_matching_checkpoint(self):
        directory = self.main / "throughput-r0-omlx-ar-native-c1"
        trial = read(directory / "trial.json")
        trial["requests"][0]["metrics"]["success"] = False
        trial_checkpoint(directory, trial)
        with self.assertRaisesRegex(ValueError, "request success"):
            self.export()

    def test_refuses_token_count_mismatch_and_unverified_cold_cache(self):
        directory = self.main / "throughput-r0-omlx-ar-native-c1"
        trial = read(directory / "trial.json")
        trial["prompt_token_audit"][0]["expected"] = 1
        trial_checkpoint(directory, trial)
        with self.assertRaisesRegex(ValueError, "prompt token"):
            self.export()
        trial["prompt_token_audit"][0]["expected"] = 2048
        trial["cache_evidence"]["observed"] = "unverified"
        trial_checkpoint(directory, trial)
        with self.assertRaisesRegex(ValueError, "cold cache"):
            self.export()

    def test_refuses_cross_configuration_payload_mismatch(self):
        directory = self.main / "throughput-r0-mtplx-ar-c1"
        trial = read(directory / "trial.json")
        trial["input_payload_sha256"] = "e" * 64
        trial_checkpoint(directory, trial)
        with self.assertRaisesRegex(ValueError, "same-payload"):
            self.export()

    def test_refuses_stale_completion_or_unverified_restoration(self):
        progress = self.warm / "progress.jsonl"
        original = progress.read_text()
        start = original.splitlines()[0]
        progress.write_text(original + start + "\n")
        with self.assertRaisesRegex(ValueError, "completion.*latest"):
            self.export()
        progress.write_text(original)
        put(self.warm / "restore-123.json", {**RECEIPT, "config_hashes_changed": [SECRET]})
        with self.assertRaisesRegex(ValueError, "restoration receipts"):
            self.export()
        self.assertFalse(self.output.exists())

    def test_refuses_incomplete_judging_and_existing_destination(self):
        mapping = self.main / "claude-grades" / "mapping.json"
        put(mapping, read(mapping)[:-1])
        with self.assertRaisesRegex(ValueError, "judge coverage"):
            self.export()
        self.assertFalse(self.output.exists())
        self.output.mkdir()
        keep = self.output / "keep"
        keep.write_text("unchanged")
        with self.assertRaises(FileExistsError):
            self.export()
        self.assertEqual(list(self.output.iterdir()), [keep])

    def test_refuses_stale_grade_linked_to_a_different_task(self):
        path = self.main / "claude-grades" / "mapping.json"
        rows = read(path)
        rows[0]["grade_id"] = rows[2]["grade_id"]
        put(path, rows)
        with self.assertRaisesRegex(ValueError, "Judge grade identity"):
            self.export()
        self.assertFalse(self.output.exists())

    def test_rejects_private_string_in_allowlisted_measurement(self):
        directory = self.main / "throughput-r0-omlx-ar-native-c1"
        trial = read(directory / "trial.json")
        trial["requests"][0]["metrics"]["decode_tok_s"] = SECRET
        trial_checkpoint(directory, trial)
        with self.assertRaisesRegex(ValueError, "Invalid numeric field"):
            self.export()
        self.assertFalse(self.output.exists())

    def test_integration_exports_failed_status_without_client_text_or_paths(self):
        from hashlib import sha256
        from unittest.mock import patch
        from scripts import check_agent_integration as probe

        project = self.main.parent / "copied-project"
        runs = project / "runs"
        runs.mkdir(parents=True)
        for timing_run in (self.main, self.warm):
            (runs / timing_run.name).symlink_to(timing_run, target_is_directory=True)
        put(project / "pipeline-status.json", {"status": "complete", "main_run_id": self.main.name,
                                              "warm_run_id": self.warm.name})
        config = {"config_hashes": {"/Users/studio/.hermes/config.yaml": HEX,
                                    "/Users/studio/.openclaw/openclaw.json": HEX}}
        def write_private_client(profile, root, *args):
            workspace = root / profile
            workspace.mkdir()
            value = profile.upper() + "-" + "c" * 32
            fixture = workspace / "input.json"
            put(fixture, {"result": value})
            first = {"allowed": True, "has_tool_result": False, "contains_fixture": False,
                     "fixture_in_tool_result": False}
            reader = profile == "hermes"
            events = [first, {k: True for k in first}] if reader else [first]
            put(workspace / "relay.private.json", {"fixture_sha256": sha256(fixture.read_bytes()).hexdigest(),
                "first_dispatch_offset_s": .01 if reader else .015, "requests": events})
            put(workspace / "launch.private.json", {"returncode": 0 if reader else 1, "timed_out": False,
                                                   "end_to_end_s": 2.0})
            if reader:
                put(workspace / "result.private.json", {"completed": True, "final_response": value,
                                                       "messages": [SECRET]})
            else:
                put(workspace / "stdout.private.log", {"ok": False, "status": "error", "final": SECRET})
        with patch.object(probe, "run_client", write_private_client), patch(
                "qwen_bench.host.snapshot", return_value=config):
            probe.run(project, "integration")
        path = runs / "integration/summary.json"
        self.export(integration=path)
        public_path = self.output / "actual-agent-integration.json"
        public = read(public_path)
        self.assertFalse(public["timing_comparison_eligible"])
        self.assertEqual(public["status"], "failed")
        self.assertAlmostEqual(public["first_dispatch_gap_s"], .005)
        self.assertEqual([client["success"] for client in public["clients"]], [True, False])
        self.assertNotIn(SECRET, public_path.read_text())

        self.assertNotIn("receipt_sha256", public)
        self.assertNotIn("HERMES-" + "c" * 32, public_path.read_text())
        from scripts.export_followup_results import integration_summary
        (path.parent / "configuration-after.private.json").unlink()
        with self.assertRaises(ValueError):
            integration_summary(path)

    def test_unsubstantiated_success_cannot_be_exported(self):
        path = self.main.parent / "runs/probe/summary.json"
        path.parent.mkdir(parents=True)
        put(path, {"schema_version": 1, "status": "complete", "target_configuration": "production-mtplx-restored",
                   "concurrent_clients": 2, "restricted_to_file_read": True, "timing_comparison_eligible": False,
                   "configuration_hashes_unchanged": True, "clients": [
                       {"profile": name, "success": True, "llm_requests": 0, "tool_result_requests": 0}
                       for name in ("hermes", "openclaw")]})
        with self.assertRaises(ValueError):
            self.export(integration=path)
        self.assertFalse(self.output.exists())

    def test_missing_telemetry_refuses_a_complete_run(self):
        condition = self.warm / "warm-throughput-mtplx-mtp-c4"
        (condition / "host-telemetry.json").unlink()
        with self.assertRaisesRegex(ValueError, "Missing host telemetry.*warm-throughput-mtplx-mtp-c4"):
            self.export()
        self.assertFalse(self.output.exists())

    def test_invalid_telemetry_refuses_a_complete_run(self):
        path = self.main / "throughput-r0-omlx-ar-native-c1" / "host-telemetry.json"
        for data in (
            {"before": [], "samples": [], "after": {}},
            {"before": {}, "samples": {}, "after": {}},
            {"before": {}, "samples": [{}], "after": None},
            {"before": {}, "samples": [42], "after": {}},
        ):
            with self.subTest(data=data):
                put(path, data)
                with self.assertRaisesRegex(ValueError, "Invalid host telemetry"):
                    self.export()
                self.assertFalse(self.output.exists())

    def test_missing_optional_host_counters_are_null_with_valid_samples(self):
        self.export()
        trials = read(self.output / "measurements.json")["trials"]
        self.assertTrue(all(r["telemetry"]["samples"] == 2 for r in trials))
        self.assertEqual(trials[0]["telemetry"]["sampled_swap_used_peak_bytes"], 32 * 1024**2)
        self.assertIsNone(trials[0]["telemetry"]["sampled_compressor_peak_bytes"])
        self.assertIsNone(trials[0]["telemetry"]["swap_in_pages_delta"])

    def test_omlx_scope_counts_segments_and_separates_head_and_context_copy(self):
        ar = self.main / "throughput-r0-omlx-ar-native-c2"
        mtp = self.main / "throughput-r0-omlx-mtp-native-c2"
        (ar / "server-log-excerpt.txt").write_text(f"INFO started {SECRET}\n")
        (mtp / "server-log-excerpt.txt").write_text(
            "INFO Lightning MTP batch activated for 2 sequences\n"
            f"INFO MTP[{SECRET}] finish=paused tokens=8 cycles=3 accept=3/7 copy=2/4 "
            "emits[init=1,draft=5,bonus=0,verify=2]\n"
            f"INFO MTP[{SECRET}] finish=length tokens=8 cycles=3 accept=1/2 "
            "emits[init=0,draft=1,bonus=0,verify=2]\n"
            "INFO Lightning MTP batch parked: batch size changed\n"
        )
        self.export()
        public = self.output / "measurements.json"
        rows = {r["condition"]: r for r in read(public)["trials"]}
        self.assertNotIn(SECRET, public.read_text())
        evidence = rows[mtp.name]["speculation"]
        self.assertEqual(evidence["scope"], "observed_segments_in_trial_log_excerpt")
        self.assertTrue(evidence["mtp_requested"])
        self.assertEqual(evidence["status"], "observed")
        self.assertEqual(evidence["observed_segments"], 2)
        self.assertEqual(evidence["observed_request_uids"], 1)
        self.assertEqual((evidence["head_accepted"], evidence["head_examined_positions"]), (4, 9))
        self.assertEqual(evidence["draft_emits"], 6)
        self.assertEqual((evidence["context_copy_accepted"], evidence["context_copy_drafted"]), (2, 4))
        self.assertEqual(evidence["context_copy_segments"], 1)
        self.assertEqual((evidence["batch_activation_messages"], evidence["batch_parking_messages"]), (1, 1))
        self.assertFalse(evidence["multirow_verify_trace_observed"])
        self.assertFalse(evidence["multirow_head_acceptance_observed"])
        ar_evidence = rows[ar.name]["speculation"]
        self.assertFalse(ar_evidence["mtp_requested"])
        self.assertEqual(ar_evidence["status"], "no_matching_log_entries")
        self.assertEqual(ar_evidence["observed_segments"], 0)
        self.assertIsNone(ar_evidence["head_accepted"])

    def test_mtplx_exports_only_latest_request_counters_at_trial_end(self):
        case = self.warm / "warm-throughput-mtplx-mtp-c4"
        put(case / "metrics.json", {
            "latest": {"generation_mode": "mtp", "mtp_depth": 3, "accepted_drafts": 35,
                       "rejected_drafts": 25, "drafted_tokens": 85, "verify_calls": 29,
                       "accepted_by_depth": [21, 11, 3], "drafted_by_depth": [29, 28, 28],
                       "context_copy_active": True, "context_copy_drafted_tokens": 16,
                       "context_copy_accepted_tokens": 12, "context_copy_disabled_reason": SECRET,
                       "request_id": SECRET},
            "recent": [{"accepted_drafts": 2000, "drafted_tokens": 5000, "request_id": SECRET}],
        })
        self.export()
        path = self.output / "measurements.json"
        rows = {r["condition"]: r for r in read(path)["trials"]}
        evidence = rows[case.name]["speculation"]
        self.assertTrue(evidence["available"])
        self.assertEqual(evidence["scope"], "last_request_at_trial_end")
        self.assertEqual((evidence["accepted_drafts"], evidence["drafted_tokens"], evidence["verify_calls"]),
                         (35, 85, 29))
        self.assertEqual(evidence["accepted_by_depth"], [21, 11, 3])
        self.assertEqual(evidence["drafted_by_depth"], [29, 28, 28])
        self.assertEqual(evidence["context_copy_accepted_tokens"], 12)
        self.assertNotIn("recent", evidence)
        self.assertNotIn(SECRET, path.read_text())
        missing = rows["warm-throughput-mtplx-ar-c4"]["speculation"]
        self.assertEqual(missing["status"], "metrics_file_missing")
        self.assertFalse(missing["available"])
        self.assertIsNone(missing["drafted_tokens"])

    def test_ollama_default_speculation_reports_native_request_summary_counts(self):
        case = self.warm / "warm-throughput-ollama-ar-c2"
        (case / "server-log-excerpt.txt").write_text(
            f'INFO msg="speculative decode stats" iterations=6 drafted=14 accepted=4 depth_over_time="{SECRET}"\n'
            'INFO msg="speculative decode stats" iterations=5 drafted=9 accepted=3\n'
            'INFO msg="other stats" drafted=50000 accepted=40000\n'
        )
        self.export()
        rows = {r["condition"]: r for r in read(self.output / "measurements.json")["trials"]}
        evidence = rows[case.name]["speculation"]
        self.assertEqual(evidence["requested_decoder"], "default_speculation")
        self.assertEqual(evidence["scope"], "observed_request_summaries_in_trial_log_excerpt")
        self.assertEqual(evidence["observed_request_summaries"], 2)
        self.assertEqual((evidence["accepted_tokens"], evidence["drafted_tokens"]), (7, 23))
