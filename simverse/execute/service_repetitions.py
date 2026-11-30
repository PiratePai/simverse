"""Schedule and capture provenance for independent Nsight on/off repetitions."""
import json
from collections import defaultdict
from uuid import uuid4

from .request_trace import _unique_object
from .trace_fields import _object


def _positive_count(value):
    if type(value) is not int or value < 1:
        raise ValueError("repetitions 须为正整数")
    return value


def _identifier(value):
    return isinstance(value, str) and bool(value.strip())


def profiler_schedule(plan_sha256, replay, repetitions):
    if repetitions is not None:
        _positive_count(repetitions)
    series_id = None
    if replay is not None and (replay / "profiler_schedule.json").is_file():
        raw = (replay / "profiler_schedule.json").read_text(encoding="utf-8")
        schedule = _object(json.loads(raw, object_pairs_hook=_unique_object), "profiler_schedule")
        archived_count = _positive_count(schedule.get("repetitions"))
        if schedule.get("plan_sha256") != plan_sha256:
            raise ValueError("重复采集计划与原始 plan.json 的 SHA256 不匹配")
        if repetitions is not None and repetitions != archived_count:
            raise ValueError("--repetitions 与归档的预定轮数不一致")
        repetitions = archived_count
        series_id = schedule.get("series_id")
        if series_id is not None and not _identifier(series_id):
            raise ValueError("profiler_schedule.series_id 无效")
    elif replay is not None and repetitions is None and any(path.is_dir() for path in replay.glob("repeat-*")):
        raise ValueError("缺少 profiler_schedule.json，请通过 --repetitions 指定原定轮数")
    elif replay is None and repetitions is not None and repetitions > 1:
        series_id = uuid4().hex
    return {"plan_sha256": plan_sha256, "repetitions": repetitions or 1, "series_id": series_id}


def _slot_error(trial, repetition, position, scheduled_series):
    if not isinstance(trial, dict) or not all(_identifier(trial.get(k)) for k in ("series_id", "trial_id")):
        return "缺少有效的重复采集系列或试次 ID"
    if scheduled_series is not None and trial["series_id"] != scheduled_series:
        return "试次与预定的采集系列不一致"
    if (type(trial.get("repetition")) is not int or trial["repetition"] != repetition
            or type(trial.get("position")) is not int or trial["position"] != position):
        return "原始试次记录的轮次或开关顺序与计划不匹配"
    return None


def _invalidate(pair, reason):
    pair["checks"]["trial_identity"] = reason
    pair.update(paired=False, hardware_eligible=False, hardware_reason=reason)
    for metric in pair["metrics"].values():
        metric.update(delta=None, overhead_percent=None, reason=reason)


def validate_repetition_trials(rounds, schedule):
    """Only slot-matched raw witnesses can establish or conflict with an independent trial."""
    if schedule["repetitions"] == 1:
        return
    owners = defaultdict(list)
    for row in rounds:
        for pair in row["pairs"].values():
            keys, series = [], set()
            reason = None
            for position, arm in enumerate(row["arm_order"], 1):
                ref = pair["traces"][arm]
                if ref is None:
                    continue
                trial = ref.get("profiler_trial")
                reason = _slot_error(trial, row["repetition"], position, schedule["series_id"])
                if reason:
                    break
                series.add(trial["series_id"])
                keys.append(("trial", trial["trial_id"]))
                if arm == "on" and ref.get("nsys_capture_id") is not None:
                    capture_id = ref["nsys_capture_id"]
                    if not _identifier(capture_id):
                        reason = "Nsight 采集 ID 无效"
                        break
                    keys.append(("nsys", capture_id))
            if len(series) > 1:
                reason = "开关试次来自不同采集系列"
            if reason:
                _invalidate(pair, reason)
                continue
            pair["checks"]["trial_identity"] = None
            for key in keys:
                owners[key].append(pair)
    for (kind, _), pairs in owners.items():
        if len(pairs) > 1:
            reason = "原始试次 ID 重复" if kind == "trial" else "开启侧 Nsight 采集 ID 重复"
            for pair in pairs:
                _invalidate(pair, reason)
