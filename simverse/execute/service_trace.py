"""Matched-workload service captures and replay for R07b/R09."""
from __future__ import annotations

import hashlib
import json
import shlex
import shutil
import subprocess
import sys
import uuid
from collections import Counter
from pathlib import Path

from ..contracts import digest
from .request_trace import METHODS, _finite_float, _unique_object, raw_file_sha256, summarize_request_trace
from .service_comparison import (aggregate_profiler_repetitions, compare_modes, compare_profiler_pair,
                                 comparison_metrics, memory_coverage)
from .service_repetitions import profiler_schedule, validate_repetition_trials
from .trace_fields import _integer, _list, _object, _text, _tokens

VLLM_REVISION = "11aa1369e297f67bc4dc26e119d10830f39956c6"
SERVER_CLOCK_ID = "linux_host_monotonic"
TARGET_MODEL = "Qwen/Qwen3.6-35B-A3B"
DRAFT_MODEL = "z-lab/Qwen3.6-35B-A3B-DFlash"


def _json(raw):
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object,
                      parse_float=_finite_float, parse_constant=_finite_float)


def _sha(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")


def read_plan(path):
    raw = Path(path).read_bytes()
    plan = _object(_json(raw), "plan")
    extra = set(plan) - {
        "schema_version", "run_id", "model_revision", "tokenizer_revision", "draft_revision",
        "runtime_identity", "topology", "tp", "minimum_device_memory_bytes", "max_model_len",
        "max_num_seqs", "dflash_k", "mtp_k", "enable_expert_parallel", "gpu_memory_utilization",
        "sampling", "window", "arrival_tolerance_ns", "warmup_runs", "warmup_timeout_ns",
        "requests", "slo", "max_unattributed_ns",
    }
    if extra:
        raise ValueError(f"plan 含未支持的字段：{', '.join(sorted(extra))}")
    if plan.get("schema_version") != "1.0":
        raise ValueError("plan.schema_version 必须是 1.0")
    for key in ("run_id", "model_revision", "tokenizer_revision", "runtime_identity", "topology"):
        _text(plan, key, "plan")
    for key in ("model_revision", "tokenizer_revision", "draft_revision"):
        revision = _text(plan, key, "plan")
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError(f"plan.{key} 必须是完整的小写提交哈希")
    for key in ("tp", "minimum_device_memory_bytes", "max_model_len", "max_num_seqs",
                "dflash_k", "mtp_k"):
        if _integer(plan, key, "plan") == 0:
            raise ValueError(f"plan.{key} 必须大于零")
    if type(plan.get("enable_expert_parallel")) is not bool:
        raise ValueError("plan.enable_expert_parallel 必须是布尔值")
    utilization = plan.get("gpu_memory_utilization")
    if type(utilization) not in (int, float) or not 0 < utilization <= 1:
        raise ValueError("plan.gpu_memory_utilization 必须在 (0, 1] 内")
    sampling = _object(plan.get("sampling"), "sampling")
    if _integer(sampling, "max_tokens", "sampling") == 0:
        raise ValueError("sampling.max_tokens 必须大于零")
    _integer(sampling, "seed", "sampling")
    temperature = sampling.get("temperature")
    if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
        raise ValueError("sampling.temperature 必须在 [0, 2] 内")
    if type(sampling.get("ignore_eos")) is not bool:
        raise ValueError("sampling.ignore_eos 必须是布尔值")
    if set(sampling) != {"temperature", "seed", "max_tokens", "ignore_eos"}:
        raise ValueError("sampling 含未支持的配置")
    window = _object(plan.get("window"), "window")
    if set(window) != {"start_ns", "end_ns", "drain_end_ns"}:
        raise ValueError("window 须提供 start_ns、end_ns 和 drain_end_ns")
    start, end, drain = (_integer(window, key, "window") for key in
                         ("start_ns", "end_ns", "drain_end_ns"))
    if not start < end <= drain:
        raise ValueError("window 须满足 start_ns < end_ns ≤ drain_end_ns")
    if plan.get("slo") is not None:
        slo = _object(plan["slo"], "slo")
        for key in ("ttft_max_ns", "mean_itl_max_ns"):
            _integer(slo, key, "slo")
    _integer(plan, "arrival_tolerance_ns", "plan")
    if "max_unattributed_ns" in plan:
        _integer(plan, "max_unattributed_ns", "plan")
    for key in ("warmup_runs", "warmup_timeout_ns"):
        if key in plan and _integer(plan, key, "plan") == 0:
            raise ValueError(f"plan.{key} 必须大于零")
    requests = _list(plan.get("requests"), "requests")
    if not requests:
        raise ValueError("requests 不能为空")
    ids = set()
    for i, item in enumerate(requests):
        field = f"requests[{i}]"
        request = _object(item, field)
        if set(request) != {"request_id", "sample_id", "prompt_token_ids", "planned_arrival_ns"}:
            raise ValueError(f"{field} 含未支持或缺失的字段")
        rid = _text(request, "request_id", field)
        _text(request, "sample_id", field)
        if rid in ids:
            raise ValueError(f"{field}.request_id 重复")
        ids.add(rid)
        tokens = _tokens(request.get("prompt_token_ids"), f"{field}.prompt_token_ids")
        if not tokens or len(tokens) + sampling["max_tokens"] > plan["max_model_len"]:
            raise ValueError(f"{field} 的输入与输出预算超出可用长度")
        if _integer(request, "planned_arrival_ns", field) >= end:
            raise ValueError(f"{field}.planned_arrival_ns 必须早于窗口结束")
    return plan, raw


def speculative_config(method, plan):
    if method == "baseline":
        return None
    if method == "dflash_v1":
        return {"method": "dflash", "model": DRAFT_MODEL, "revision": plan["draft_revision"],
                "num_speculative_tokens": plan["dflash_k"]}
    if method == "mtp":
        return {"method": "mtp", "num_speculative_tokens": plan["mtp_k"]}
    raise ValueError("不支持的采集方法")


def _stage_evidence(capture, source_dir, directory, manifest, window):
    profile = source_dir / "profile.sqlite"
    has_profile = profile.is_file()
    if "nsys" not in capture and not has_profile:
        return capture
    if any(key in capture for key in ("stage_attribution", "stage_spans", "stage_batches")):
        raise ValueError("同一次采集同时提供了 Nsight 和预归约的阶段资源记录")
    if has_profile:
        if source_dir != directory:
            shutil.copyfile(profile, directory / profile.name)
        profile = directory / profile.name
        manifest["raw_files"][profile.name] = raw_file_sha256(profile)
    if has_profile and capture.get("nsys") is not None:
        from .service_trace_nsys import import_nsys_stages

        recorded = _object(capture["nsys"], "server.nsys").get("sqlite_sha256")
        if recorded is not None and recorded != manifest["raw_files"][profile.name]:
            raise ValueError("profile.sqlite 与原始服务记录的 SHA256 不匹配")
        evidence = import_nsys_stages(profile, capture, tp=manifest["tp"], window=window)
    else:
        reason = "缺少 profile.sqlite" if not has_profile else "缺少服务端 Nsight 采集身份与时钟锚点"
        evidence = {"stage_attribution": {}, "nsys_import": {"reason": reason}}
    manifest["nsys_import"] = evidence["nsys_import"]
    return evidence


def _profiler_state(capture, manifest):
    """Identify the recording from its evidence, independently of the requested arm."""
    enabled = capture.get("nsys_enabled")
    if "nsys_enabled" in capture and type(enabled) is not bool:
        return None
    imported = manifest.get("nsys_import")
    if imported is not None or "nsys" in capture["runtime"]:
        if enabled is False or not imported or not imported.get("capture_id"):
            return None
        # A hash-bound export or an independently witnessed mark ties SQLite to
        # this process. Stage completeness is a separate question.
        if capture["nsys"].get("sqlite_sha256") or imported["clock"]["anchors"]:
            return "on"
        return None
    command = capture.get("command")
    args = shlex.split(command) if isinstance(command, str) else []
    ranks = _list(capture.get("rank_observations", []), "server.rank_observations")
    if "--nsys" in args or any("nsys_stages" in _object(row, "rank_observations") for row in ranks):
        return None
    if enabled is False:
        return "off"
    # Older unprofiled captures recorded the exact vLLM worker command.
    if (enabled is None and capture["source_kind"] == "captured" and len(args) == 6
            and args[1:3] == ["-m", "simverse.execute.service_trace_vllm"] and args[4] == capture["method"]):
        return "off"
    return None


def _package_mode(plan, plan_raw, mode, directory, server_raw, source_dir, arm=None, repetition=None):
    capture = _object(_json(server_raw), "server")
    if capture.get("method") != mode or capture.get("plan_sha256") != _sha(plan_raw):
        raise ValueError(f"{mode} 的原始记录与计划或方法不匹配")
    kind = capture.get("source_kind")
    if kind not in ("captured", "synthetic"):
        raise ValueError(f"{mode} 的来源类型无效")
    runtime = _object(capture.get("runtime"), "server.runtime")
    native_config = speculative_config(mode, plan)
    if capture.get("speculative_config") != native_config:
        raise ValueError(f"{mode} 的投机配置与计划不匹配")
    if kind == "captured" and runtime.get("backend_revision") != VLLM_REVISION:
        raise ValueError(f"{mode} 的 vLLM 提交与采集适配器不匹配")
    offered = {r["request_id"]: r for r in plan["requests"]}
    requests, spans, outputs = [], [], {}
    request_coverage = Counter()
    max_drift = 0
    for i, item in enumerate(_list(capture.get("requests"), "server.requests")):
        field = f"server.requests[{i}]"
        row = _object(item, field)
        rid = _text(row, "request_id", field)
        if rid not in offered or rid in outputs:
            raise ValueError(f"{field}.request_id 未在负载登记或重复")
        source = offered[rid]
        if row.get("prompt_token_ids") != source["prompt_token_ids"]:
            raise ValueError(f"{field}.prompt_token_ids 与负载不符")
        actual_arrival = _integer(row, "arrival_ns", field)
        max_drift = max(max_drift, abs(actual_arrival - source["planned_arrival_ns"]))
        emissions, ids = [], []
        for j, chunk in enumerate(_list(row.get("chunks"), f"{field}.chunks")):
            chunk_field = f"{field}.chunks[{j}]"
            record = _object(chunk, chunk_field)
            tokens = _tokens(record.get("token_ids"), f"{chunk_field}.token_ids")
            if "token_start" in record and _integer(record, "token_start", chunk_field) != len(ids):
                raise ValueError(f"{chunk_field}.token_start 与服务端连续输出序号不符")
            if tokens:
                emissions.append({"time_ns": _integer(record, "time_ns", chunk_field),
                                  "token_indices": list(range(len(ids), len(ids) + len(tokens))),
                                  "token_ids": tokens})
                ids.extend(tokens)
        if "emitted_token_count" in row and _integer(row, "emitted_token_count", field) != len(ids):
            raise ValueError(f"{field}.emitted_token_count 与服务端输出组不符")
        if len(ids) > plan["sampling"]["max_tokens"]:
            raise ValueError(f"{field} 的实际输出超出计划上限")
        outputs[rid] = (actual_arrival, (row.get("status"), row.get("end_reason"), row.get("stop_reason"), ids))
        request = {
            "request_id": rid, "sample_id": source["sample_id"],
            "input_tokens": len(source["prompt_token_ids"]), "arrival_ns": actual_arrival,
            "status": row.get("status"), "terminal_ns": row.get("terminal_ns"),
            "end_reason": row.get("end_reason"), "output_tokens": len(ids),
            "emissions": emissions,
        }
        requests.append(request)
        for phase in ("prefill", "decode"):
            timing = _object(_object(row.get("phase_spans", {}), f"{field}.phase_spans").get(
                phase, {}), f"{field}.phase_spans.{phase}")
            span = {"span_id": f"{rid}:{phase}", "request_id": rid, "stage": phase,
                    "role": "target", "resource": "request_wall",
                    "timing_boundary": "engine_core_monotonic",
                    "start_ns": timing.get("start_ns"), "end_ns": timing.get("end_ns")}
            if span["start_ns"] is None and span["end_ns"] is None:
                span["timing_reason"] = "后端未提供可用的请求阶段时间"
            else:
                request_coverage[phase] += 1
            spans.append(span)
        if native_config is not None:
            request["native_speculation"] = row.get("native_speculation")
            request["backend_request_id"] = row.get("backend_request_id")
        elif row.get("native_speculation") is not None:
            raise ValueError("baseline 含原生投机统计")
    if set(outputs) != set(offered):
        raise ValueError(f"{mode} 的原始记录缺少计划请求")

    workload = [{key: r[key] for key in ("request_id", "sample_id", "input_tokens", "arrival_ns")}
                for r in sorted(requests, key=lambda r: r["request_id"])]
    base = plan["window"]
    clock_id = _text(capture, "clock_id", "server")
    if kind == "captured" and clock_id != SERVER_CLOCK_ID:
        raise ValueError(f"{mode} 的采集时钟来源无效")
    trace = {
        "schema_version": "1.0",
        "manifest": {
            "run_id": f'{plan["run_id"]}:{mode}', "source_kind": kind, "method": mode,
            "workload_sha256": digest(workload), "paired_plan_sha256": _sha(plan_raw),
            "raw_files": {"plan.json": _sha(plan_raw), "server.json": _sha(server_raw)},
            "model_revision": plan["model_revision"], "tokenizer_revision": plan["tokenizer_revision"],
            "topology": plan["topology"], "precision": "bfloat16", "tp": plan["tp"],
            "ep": plan["tp"] if plan["enable_expert_parallel"] else 1,
            "backend_revision": runtime.get("backend_revision"), "device": runtime.get("device"),
            "runtime_identity": plan["runtime_identity"], "command": capture.get("command"),
            "method_config": {**(native_config or {}),
                              "revision": plan["draft_revision"] if mode == "dflash_v1" else plan["model_revision"]},
        },
        "window": {**base, "warmup_end_ns": base["start_ns"], "clock_id": clock_id,
                   "time_basis": "server_emitted", "granularity": "commit_group"},
        "requests": requests, "spans": spans, "slo": plan.get("slo"),
        "runtime_observations": {"clock_origin_ns": capture.get("clock_origin_ns"),
                                 "ranks": capture.get("rank_observations", []),
                                 "scheduler": capture.get("scheduler_observations")},
    }
    evidence = _stage_evidence(capture, source_dir, directory, trace["manifest"], plan["window"])
    if arm is not None:
        trace["manifest"]["run_id"] += f":{arm}"
        trace["manifest"]["profiler_state"] = _profiler_state(capture, trace["manifest"])
    if repetition is not None:
        trace["manifest"]["run_id"] += f":repeat-{repetition:03d}"
        trace["manifest"]["profiler_trial"] = capture.get("profiler_trial")
    if "stage_attribution" in evidence:
        trace["stage_attribution"] = _object(evidence["stage_attribution"], "server.stage_attribution")
        spans.extend(_list(evidence.get("stage_spans", []), "server.stage_spans"))
        trace["batches"] = _object(evidence.get("stage_batches", {}), "server.stage_batches")
    elif "stage_spans" in evidence or "stage_batches" in evidence:
        raise ValueError("server.stage_spans 和 stage_batches 须同时登记 stage_attribution")
    (directory / "server.json").write_bytes(server_raw)
    (directory / "plan.json").write_bytes(plan_raw)
    _save(directory / "trace.json", trace)
    summary = summarize_request_trace(directory / "trace.json")
    _save(directory / "summary.json", summary)
    round_commits = summary.get("round_commits", {})
    if round_commits.get("native_request_count"):
        request_coverage["native_speculation"] = round_commits["native_request_count"]
    preflight = capture.get("preflight_free_bytes", [])
    budget_met = (isinstance(preflight, list) and len(preflight) == plan["tp"] and
                  all(type(value) is int and value >= plan["minimum_device_memory_bytes"] for value in preflight))
    result = {
        "source_kind": kind, "runtime": runtime, "max_arrival_drift_ns": max_drift,
        "arrivals_within_tolerance": max_drift <= plan["arrival_tolerance_ns"],
        "observed_phase_requests": dict(request_coverage),
        "native_acceptance_histogram": round_commits.get("native_acceptance_histogram"),
        "native_round_distribution": round_commits.get("native_round_distribution", []),
        "runtime_observations_complete": summary["runtime_observations"]["complete"],
        "round_commit_reason": round_commits.get("reason"),
        "status_counts": summary["status_counts"],
        "window": summary["window"], "metrics": comparison_metrics(summary),
        "stage_reconciliation": summary["stage_reconciliation"],
        "memory_coverage": memory_coverage(summary["runtime_observations"]["ranks"]),
        "preflight_budget_met": budget_met,
    }
    if arm is not None:
        result.update(profiler_state=trace["manifest"]["profiler_state"], trace_sha256=summary["trace_sha256"],
                      ttft_sample_count=summary["ttft"]["sample_count"], warmup_runs=capture.get("warmup_runs"))
    if repetition is not None:
        result["profiler_trial"] = capture.get("profiler_trial")
        result["nsys_capture_id"] = summary["manifest"].get("nsys_import", {}).get("capture_id")
    return result, outputs


def _capture_mode(plan_path, method, directory, nsys_version, trial_slot=None):
    spool = directory / "captured.json"
    log_path = directory / "backend.log"
    command = [sys.executable, "-m", "simverse.execute.service_trace_vllm", str(plan_path), method, str(spool)]
    commands = [command]
    if nsys_version:
        options = ["--trace=cuda,nvtx", "--cuda-graph-trace=node", "--sample=none", "--cpuctxsw=none"]
        profile = directory / "profile"
        commands = [
            ["nsys", "profile", *options, "-o", str(profile), *command, "--nsys"],
            ["nsys", "export", "--type=sqlite", "-o", str(profile.with_suffix(".sqlite")),
             str(profile.with_suffix(".nsys-rep"))],
        ]
    with log_path.open("wb") as log:
        for args in commands:
            result = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise ValueError(f"{method} 的 {args[0]} 退出码 {result.returncode}，详见 {log_path}")
    capture = _json(spool.read_bytes())
    capture["nsys_enabled"] = nsys_version is not None
    if trial_slot is not None:
        capture["profiler_trial"] = trial_slot
    if nsys_version:
        capture["runtime"]["nsys"] = {"version": nsys_version, "options": options}
        capture["nsys"]["commands"] = commands
        capture["nsys"]["sqlite_sha256"] = raw_file_sha256(directory / "profile.sqlite")
    _save(spool, capture)
    return spool


def _nsys_version():
    version = subprocess.run(["nsys", "--version"], capture_output=True, text=True)
    if version.returncode or not version.stdout.strip():
        raise ValueError("无法读取 Nsight Systems 版本")
    return version.stdout.strip()


def _collect_trial(plan, raw, output, replay, method, nsys_version, relative, arm=None, trial_slot=None):
    directory = output / relative
    source_dir = directory if replay is None else replay / relative
    if replay is not None:
        try:
            server_raw = (source_dir / "server.json").read_bytes()
        except FileNotFoundError:
            return None, None
    directory.mkdir(parents=True)
    if replay is None:
        spool = _capture_mode(output / "plan.json", method, directory, nsys_version, trial_slot)
        server_raw = spool.read_bytes()
    repetition = trial_slot["repetition"] if trial_slot is not None else None
    result = _package_mode(plan, raw, method, directory, server_raw, source_dir, arm, repetition)
    if replay is None:
        spool.unlink()
    return result


def _profiler_round(plan, raw, output, replay, version, version_error, schedule, repetition, order):
    repeated = schedule["repetitions"] > 1
    prefix = Path(f"repeat-{repetition:03d}") if repeated else Path()
    pairs = {}
    for method in METHODS:
        trials, sequences, traces, missing = {}, {}, {}, {}
        for position, arm in enumerate(order, 1):
            relative = prefix / arm / method
            trial, outputs = None, None
            if arm == "on" and version_error:
                missing[arm] = version_error
            else:
                slot = None
                if repeated:
                    slot = {"series_id": schedule["series_id"], "repetition": repetition, "position": position}
                    if replay is None:
                        slot["trial_id"] = uuid.uuid4().hex
                try:
                    trial, outputs = _collect_trial(plan, raw, output, replay, method,
                                                    version if arm == "on" else None, relative, arm, slot)
                    if trial is None:
                        missing[arm] = "缺少原始 server.json"
                except (OSError, ValueError) as exc:
                    missing[arm] = str(exc)
            trials[arm], sequences[arm] = trial, outputs
            traces[arm] = None
            if trial is not None:
                ref = {"path": (relative / "trace.json").as_posix(), "trace_sha256": trial["trace_sha256"],
                       "source_kind": trial["source_kind"], "profiler_state": trial["profiler_state"]}
                if repeated:
                    ref.update(profiler_trial=trial["profiler_trial"], nsys_capture_id=trial["nsys_capture_id"])
                traces[arm] = ref
        pair = compare_profiler_pair(plan, trials["off"], trials["on"], sequences["off"], sequences["on"], missing)
        if repeated and pair["paired"]:
            off, on = trials["off"], trials["on"]
            stamp = off["profiler_trial"]
            pair["series_identity"] = digest({
                "series_id": stamp.get("series_id") if isinstance(stamp, dict) else None,
                "source_kind": off["source_kind"], "runtime": on["runtime"], "window": off["window"],
                "warmup_runs": off["warmup_runs"],
                "outputs": {rid: outcome for rid, (_, outcome) in sequences["off"].items()},
            })
        pairs[method] = {**pair, "traces": traces}
    return pairs


def _profiler_pairs(plan, raw, output, replay, schedule):
    version, version_error = None, None
    if replay is None:
        try:
            version = _nsys_version()
        except (OSError, ValueError) as exc:
            version_error = str(exc)
    count = schedule["repetitions"]
    if count > 1:
        _save(output / "profiler_schedule.json", schedule)
    rounds = []
    for repetition in range(1, count + 1):
        order = ["off", "on"] if repetition % 2 else ["on", "off"]
        pairs = _profiler_round(plan, raw, output, replay, version, version_error, schedule, repetition, order)
        rounds.append({"repetition": repetition, "arm_order": order, "pairs": pairs})
    result = {"run_id": plan["run_id"], "plan_sha256": schedule["plan_sha256"]}
    if count == 1:
        result["pairs"] = rounds[0]["pairs"]
    else:
        validate_repetition_trials(rounds, schedule)
        result.update(repetitions=count, rounds=rounds, aggregate=aggregate_profiler_repetitions(rounds))
    _save(output / "profiler_overhead.json", result)
    return result


def collect_service_traces(plan_path: Path, output: Path, replay: Path | None = None, *, nsys=False,
                           nsys_pair=False, repetitions=None):
    plan, raw = read_plan(plan_path)
    if nsys and nsys_pair:
        raise ValueError("--nsys 与 --nsys-pair 不能同时使用")
    if nsys and replay is not None:
        raise ValueError("--nsys 用于实采，离线重放使用 --replay")
    if repetitions is not None and not nsys_pair:
        raise ValueError("--repetitions 须与 --nsys-pair 一起使用")
    if replay is not None and not replay.is_dir():
        raise ValueError(f"重放目录不存在：{replay}")
    nsys_version = _nsys_version() if nsys else None
    schedule = profiler_schedule(_sha(raw), replay, repetitions) if nsys_pair else None
    output.mkdir(parents=True, exist_ok=False)
    (output / "plan.json").write_bytes(raw)
    if nsys_pair:
        return _profiler_pairs(plan, raw, output, replay, schedule)
    modes, output_sequences, missing_modes = {}, {}, {}
    for method in METHODS:
        trial, sequences = _collect_trial(plan, raw, output, replay, method, nsys_version, Path(method))
        if trial is None:
            missing_modes[method] = "缺少原始 server.json"
            continue
        modes[method], output_sequences[method] = trial, sequences

    baseline = modes.get("baseline")
    eligibility, output_mismatches = compare_modes(plan, modes, output_sequences, missing_modes)
    result = {
        "run_id": plan["run_id"], "plan_sha256": _sha(raw), "modes": modes, "missing_modes": missing_modes,
        "same_source_and_runtime": not missing_modes and all(m["source_kind"] == baseline["source_kind"]
                                                            and m["runtime"] == baseline["runtime"] for m in modes.values()),
        "arrivals_within_tolerance": not missing_modes and all(m["arrivals_within_tolerance"] for m in modes.values()),
        "output_mismatches": output_mismatches,
        "comparison_eligibility": eligibility,
    }
    result["paired"] = result["same_source_and_runtime"] and result["arrivals_within_tolerance"]
    _save(output / "comparison.json", result)
    return result
