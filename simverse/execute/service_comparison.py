"""Pair already-reduced service traces and keep evidence gates explicit."""
from statistics import median

from .request_trace import METHODS


_PROFILER_METRICS = ("completed_token_per_s", "event_token_per_s", "ttft_p50_ms", "ttft_p95_ms")


def comparison_metrics(summary):
    goodput = summary["goodput"] or {}
    return {"completed_token_per_s": summary["completed_token_per_s"],
            "event_token_per_s": summary["event_token_per_s"],
            "ttft_p50_ms": summary["ttft"]["p50_ms"], "ttft_p95_ms": summary["ttft"]["p95_ms"],
            "goodput_requests_per_s": goodput.get("requests_per_s"), "goodput_token_per_s": goodput.get("token_per_s")}


def memory_coverage(ranks):
    observed = sum(
        rank["device_memory"]["complete"] and all(v["peak_bytes"] is not None for v in rank["memory"].values())
        and rank["requested_memory_bytes"]["value"] is not None and rank["kv_cache_budget_bytes"]["value"] is not None
        for rank in ranks
    )
    return {"expected_count": len(ranks), "observed_count": observed, "complete": bool(ranks) and observed == len(ranks)}


def _pair_checks(plan, left, right, left_outputs, right_outputs, *, ignore_nsys=False):
    # Packaging has already validated both request inventories against the same plan.
    same_window = left["window"] == right["window"]
    mismatches = []
    pair_drift = 0 if same_window else None
    for rid, (arrival, result) in right_outputs.items():
        other_arrival, other_result = left_outputs[rid]
        if same_window:
            pair_drift = max(pair_drift, abs(arrival - other_arrival))
        if result != other_result:
            mismatches.append(rid)
    runtimes = [row["runtime"] for row in (left, right)]
    if ignore_nsys:
        runtimes = [{k: v for k, v in runtime.items() if k != "nsys"} for runtime in runtimes]
    same_identity = left["source_kind"] == right["source_kind"] and runtimes[0] == runtimes[1]
    arrivals_match = left["arrivals_within_tolerance"] and right["arrivals_within_tolerance"] and (
        pair_drift is None or pair_drift <= plan["arrival_tolerance_ns"]
    )
    return {
        "source_and_runtime": None if same_identity else "采集来源或运行时身份不匹配",
        "arrival_alignment": None if arrivals_match else "到达偏差超过计划门槛",
        "window_and_clock": None if same_window else "观测窗口、时钟或时间基准不匹配",
        "output_consistency": None if not mismatches else "输出 token、结束状态或停止原因不匹配",
    }, pair_drift, mismatches


def _hardware_reason(runs, eligible):
    if not all(row["source_kind"] == "captured" for row in runs):
        return "两路须均为硬件采集记录"
    if not eligible:
        return "同负载对账资格未通过"
    if not all(row["preflight_budget_met"] for row in runs):
        return "缺少通过前置显存门槛的证据"
    return None


def compare_profiler_pair(plan, off, on, off_outputs, on_outputs, missing):
    """Compare one method's two service summaries using the unprofiled run as reference."""
    if off is None or on is None:
        checks = {"availability": "缺少配对采集记录"}
        pair_drift = mismatches = None
        hardware_reason = checks["availability"]
    else:
        checks, pair_drift, mismatches = _pair_checks(plan, off, on, off_outputs, on_outputs, ignore_nsys=True)
        checks["profiler_state"] = (None if (off["profiler_state"], on["profiler_state"]) == ("off", "on")
                                    else "采集证据与 Nsight 开关不匹配")
        expected_warmups = plan.get("warmup_runs", 1)
        warmups = (off.get("warmup_runs"), on.get("warmup_runs"))
        legacy_fixture = warmups == (None, None) and off["source_kind"] == on["source_kind"] == "synthetic"
        warmups_match = legacy_fixture or all(type(n) is int and n == expected_warmups for n in warmups)
        checks["warmup_runs"] = None if warmups_match else "两侧预热次数缺失或与计划不匹配"
        hardware_reason = _hardware_reason((off, on), not any(checks.values()))
        if hardware_reason is None and not (off["ttft_sample_count"] and on["ttft_sample_count"]):
            hardware_reason = "缺少可核对 TTFT 开销的硬件样本"
    pair_reason = next((reason for reason in checks.values() if reason is not None), None)
    arms = {"off": off, "on": on}
    metrics = {}
    for name in _PROFILER_METRICS:
        values = {arm: row["metrics"][name] if row is not None else None for arm, row in arms.items()}
        before, after = values["off"], values["on"]
        reason = pair_reason
        delta = percent = None
        if reason is None:
            if before is None or after is None:
                reason = "缺少可配对的指标样本"
            else:
                delta = after - before
                if before == 0:
                    reason = "关闭 Nsight 的指标为零，无法计算相对开销"
                else:
                    loss = before - after if name.endswith("_per_s") else delta
                    percent = loss / before * 100
        metrics[name] = {**values, "delta": delta, "overhead_percent": percent, "reason": reason}
    return {"paired": pair_reason is None, "hardware_eligible": hardware_reason is None,
            "hardware_reason": hardware_reason, "checks": checks, "missing": missing,
            "output_mismatches": mismatches, "max_arrival_delta_ns": pair_drift,
            "sample_counts": {arm: row["ttft_sample_count"] if row is not None else None for arm, row in arms.items()},
            "metrics": metrics}


def _paired_distribution(values, reason):
    center = median(values) if values else None
    mad = None
    if len(values) >= 2:
        mad = median(abs(value - center) for value in values)
    elif values:
        reason = "仅有一个有效配对，轮间波动未知"
    elif reason is None:
        reason = "缺少可归约的配对指标值"
    return {"valid_pair_count": len(values), "median": center, "mad": mad, "reason": reason}


def _summarize_profiler_pairs(scheduled):
    pairs = [pair for pair in scheduled if pair["paired"]]
    identities = {pair.get("series_identity") for pair in pairs}
    sources = {pair["traces"]["off"]["source_kind"] for pair in pairs}
    reason = None
    if not pairs:
        reason = "缺少有效的 Nsight 开关配对"
    elif len(identities) != 1 or not all(identities) or len(sources) != 1:
        reason = "重复试次的采集来源或运行身份缺失或不一致"
        pairs = []
    metrics = {}
    for name in _PROFILER_METRICS:
        metrics[name] = {}
        for field in ("delta", "overhead_percent"):
            values = [pair["metrics"][name][field] for pair in pairs]
            metrics[name][field] = _paired_distribution([v for v in values if v is not None], reason)
    return {
        "expected_pair_count": len(scheduled), "valid_pair_count": len(pairs),
        "hardware_pair_count": sum(pair["hardware_eligible"] for pair in pairs),
        "source_kind": next(iter(sources)) if len(sources) == 1 else None,
        "reason": reason, "metrics": metrics,
    }


def _compare_order_medians(on_first, off_first, reason):
    difference = opposite_sign = None
    if reason is None:
        missing = [label for label, value in (("先开组", on_first), ("先关组", off_first)) if value is None]
        if missing:
            reason = "、".join(missing) + "缺少该指标的有效配对"
        else:
            difference = on_first - off_first
            opposite_sign = on_first < 0 < off_first or off_first < 0 < on_first
    return {"on_first_minus_off_first": difference, "opposite_sign": opposite_sign, "reason": reason}


def aggregate_profiler_repetitions(rounds):
    """Give each validated pair one vote, overall and within its recorded execution order."""
    result = {}
    for method in METHODS:
        overall = _summarize_profiler_pairs([row["pairs"][method] for row in rounds])
        by_order = {}
        for arm in ("off", "on"):
            scheduled = [row["pairs"][method] for row in rounds if row["arm_order"][0] == arm]
            by_order[f"{arm}_first"] = _summarize_profiler_pairs(scheduled)
        on_first = by_order["on_first"]["metrics"]
        off_first = by_order["off_first"]["metrics"]
        comparison = {
            name: {
                field: _compare_order_medians(on_first[name][field]["median"], off_first[name][field]["median"],
                                             overall["reason"])
                for field in fields
            }
            for name, fields in overall["metrics"].items()
        }
        result[method] = {**overall, "by_order": by_order, "order_comparison": comparison}
    return result


def compare_modes(plan, modes, outputs, missing_modes):
    baseline = modes.get("baseline")
    pairs, output_mismatches = {}, {}
    for method in (*modes, *missing_modes):
        if method == "baseline":
            continue
        candidate = modes.get(method)
        if baseline is None or candidate is None:
            missing = [name for name in ("baseline", method) if name in missing_modes]
            pairs[method] = {"max_arrival_delta_ns": None, "service_metrics_comparable": False,
                             "eligible": False, "hardware_eligible": False, "hardware_reason": "缺少配对采集记录",
                             "checks": {"mode_availability": "缺少配对采集记录"}, "missing_modes": missing,
                             "candidate_minus_baseline": None}
            output_mismatches[method] = None
            continue
        checks, pair_drift, mismatches = _pair_checks(plan, baseline, candidate, outputs["baseline"], outputs[method])
        output_mismatches[method] = mismatches
        runs = (baseline, candidate)
        checks["successful_samples"] = (None if all(row["metrics"]["ttft_p95_ms"] is not None for row in runs)
                                        else "缺少窗口内成功请求的样本")
        comparable = all(reason is None for reason in checks.values())
        residuals = [row["stage_reconciliation"]["attribution"]["unattributed_ns"] for row in runs]
        limit = plan.get("max_unattributed_ns")
        if limit is None:
            residual_reason = "计划未登记未归属时长门槛"
        elif None in residuals:
            residual_reason = "未归属时长未知"
        elif max(residuals) > limit:
            residual_reason = "未归属时长超过计划门槛"
        else:
            residual_reason = None
        checks.update({
            "stage_coverage": None if all(row["stage_reconciliation"]["phase_coverage_complete"] for row in runs)
            else "请求或运行时阶段覆盖不完整",
            "round_commits": candidate["round_commit_reason"],
            "memory_coverage": None if all(row["memory_coverage"]["complete"] for row in runs)
            else "逐 rank 显存或预算证据不完整",
            "unattributed_limit": residual_reason,
        })
        eligible = all(reason is None for reason in checks.values())
        hardware_reason = _hardware_reason(runs, eligible)
        deltas = {}
        for key, value in candidate["metrics"].items():
            base = baseline["metrics"][key]
            deltas[key] = value - base if comparable and base is not None and value is not None else None
        pairs[method] = {"max_arrival_delta_ns": pair_drift, "service_metrics_comparable": comparable,
                         "eligible": eligible, "hardware_eligible": hardware_reason is None,
                         "hardware_reason": hardware_reason, "checks": checks, "candidate_minus_baseline": deltas}
    return {"eligible": all(pair["eligible"] for pair in pairs.values()),
            "hardware_eligible": all(pair["hardware_eligible"] for pair in pairs.values()),
            "max_unattributed_ns": plan.get("max_unattributed_ns"), "pairs": pairs}, output_mismatches
