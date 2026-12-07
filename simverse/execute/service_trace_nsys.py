"""Import NVTX-owned CUDA activity from a finalized Nsight Systems SQLite export."""
from bisect import bisect_right
from collections import defaultdict
from contextlib import closing
from pathlib import Path
import sqlite3

from .trace_fields import _integer, _list, _object, _text


_API_TABLES = ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER")
_GPU_TABLES = tuple("CUPTI_ACTIVITY_KIND_" + kind for kind in ("KERNEL", "MEMCPY", "MEMSET"))
_TID_MASK = (1 << 24) - 1
_LAUNCH_NAMES = tuple(prefix + operation for prefix in ("cu", "cuda") for operation in
                      ("LaunchKernel", "LaunchCooperativeKernel", "GraphLaunch", "Memcpy", "Memset"))


def _markers(db, tables, prefix):
    result = defaultdict(list)
    if "NVTX_EVENTS" not in tables:
        return result
    columns = {row[1] for row in db.execute("PRAGMA table_info(NVTX_EVENTS)")}
    text = "n.text"
    join = ""
    if "StringIds" in tables and "textId" in columns:
        text = "coalesce(nullif(n.text,''),s.value)"
        join = "LEFT JOIN StringIds s ON s.id=n.textId"
    for name, rowid, start, end, kind, tid, end_tid in db.execute(
        f"SELECT {text}, n.rowid,n.start,n.end,n.eventType,n.globalTid,n.endGlobalTid "
        f"FROM NVTX_EVENTS n {join} WHERE substr({text},1,?)=? ORDER BY n.rowid",
        (len(prefix), prefix),
    ):
        result[name].append((rowid, start, end, kind, tid, end_tid))
    return result


def _clock(markers, prefix, info, origin, window):
    # The same offset must satisfy both host brackets. Never extrapolate beyond the marks.
    anchors = {}
    clock = {"anchors": anchors, "offset_ns": None, "uncertainty_ns": None, "reason": None}
    host = _object(info["anchors"], "nsys.anchors") if info.get("anchors") is not None else {}
    for name in ("begin", "end"):
        rows = markers.get(f"{prefix}anchor:{name}", [])
        if host.get(name) is None or len(rows) != 1 or rows[0][3] != 34:
            clock["reason"] = f"缺少唯一的 {name} 时钟锚点"
            return clock
        rowid, start, _, _, tid, _ = rows[0]
        bracket = _object(host[name], f"nsys.anchors.{name}")
        if (any(bracket.get(key) is None for key in ("before_ns", "after_ns"))
                or not _valid_ids(start, tid)):
            clock["reason"] = f"{name} 时钟锚点记录不完整"
            return clock
        before, after = (_integer(bracket, key, name) for key in ("before_ns", "after_ns"))
        anchors[name] = {"report_ns": start, "nvtx_rowid": rowid, "global_tid": tid,
                         "before_ns": before, "after_ns": after}
    begin, end = anchors.values()
    lower = max(a["before_ns"] - a["report_ns"] for a in anchors.values())
    upper = min(a["after_ns"] - a["report_ns"] for a in anchors.values())
    if (origin is None or lower > upper or begin["report_ns"] >= end["report_ns"]
            or begin["after_ns"] > end["before_ns"]
            or (begin["global_tid"] >> 24) != (end["global_tid"] >> 24)):
        clock["reason"] = "时钟锚点的顺序、进程或偏移不一致"
    elif window is not None and (begin["report_ns"] + upper > origin + window["start_ns"]
                                or end["report_ns"] + lower < origin + window["end_ns"]):
        clock["reason"] = "时钟锚点未覆盖完整观测窗口"
    else:
        midpoint = (lower + upper) // 2
        clock.update(offset_ns=midpoint - origin, uncertainty_ns=upper - midpoint)
    return clock


def _inventory(capture, prefix, tp, requests, gaps):
    expected = {}
    seen = set()
    peer_members = {}
    for rank_row in _list(capture.get("rank_observations", []), "rank_observations"):
        rank = _integer(rank_row, "rank", "rank_observations")
        if rank in seen or (tp is not None and rank >= tp):
            raise ValueError("Nsight rank 重复或越界")
        seen.add(rank)
        inventory = rank_row.get("nsys_stages")
        if inventory is None:
            gaps[f"{prefix}{rank}:inventory"] = ("nsys_inventory", "缺少 rank 的 NVTX 阶段清单")
            continue
        for item in _list(inventory, "nsys_stages"):
            step = _integer(item, "step", "nsys_stages")
            stage = _text(item, "stage", "nsys_stages")
            marker = f"{prefix}{rank}:{step}:{stage}"
            if marker in expected:
                raise ValueError(f"重复的 NVTX 阶段清单项 {marker}")
            native = _list(item.get("request_ids"), "nsys_stages.request_ids")
            if any(not isinstance(rid, str) for rid in native) or len(set(native)) != len(native):
                raise ValueError(f"{marker} 的请求清单无效")
            members = [requests[rid] for rid in native if rid in requests]
            expected[marker] = (stage, rank, step, members)
            identity = frozenset(native)
            if peer_members.setdefault((step, stage), identity) != identity:
                gaps[marker] = (stage, "同一 TP 阶段的请求归属不一致")
            if not members or len(members) != len(native):
                gaps[marker] = (stage, "缺少后端请求与服务端请求的映射")
        # CUDA-event samples are an independent witness even if all NVTX records
        # of a speculative stage were removed from every rank.
        for step_row in rank_row.get("steps", []):
            for stage in step_row.get("phases", {}):
                marker = f"{prefix}{rank}:{step_row['step']}:{stage}"
                if marker not in expected:
                    gaps[marker] = (stage, "后端轮内阶段缺少 NVTX 清单项")
                elif peer_members[step_row["step"], stage] != frozenset(step_row["batch_request_ids"]):
                    gaps[marker] = (stage, "NVTX 阶段与后端轮次的请求归属不一致")
    for rank in set(range(tp or 0)) - seen:
        gaps[f"{prefix}{rank}:inventory"] = ("nsys_inventory", "缺少 rank 的 NVTX 阶段清单")
    for step, stage in peer_members:
        for rank in seen:
            marker = f"{prefix}{rank}:{step}:{stage}"
            if marker not in expected:
                gaps.setdefault(marker, (stage, "同一 TP 轮次缺少该 rank 的阶段清单项"))
    return expected


def _valid_ids(*values):
    return all(type(v) is int and v >= 0 for v in values)


def _launch_ranges(markers, expected, gaps):
    """Index disjoint worker push/pop scopes by thread and start time."""
    by_thread = defaultdict(list)
    for marker, (stage, *_) in expected.items():
        rows = markers.get(marker, [])
        if len(rows) != 1:
            gaps[marker] = (stage, "缺少唯一的 NVTX 阶段范围")
            continue
        rowid, lo, hi, kind, tid, end_tid = rows[0]
        if (kind not in (59, 60) or not _valid_ids(lo, hi, tid) or hi <= lo
                or end_tid not in (None, tid) or (kind == 60 and end_tid is None)):
            gaps[marker] = (stage, "NVTX 阶段范围未在同一线程闭合")
        elif marker not in gaps:
            by_thread[tid].append((lo, hi, marker, rowid))
    ranges = {}
    for tid, entries in by_thread.items():
        entries.sort()
        last = None
        for entry in entries:
            if last and entry[0] < last[1]:
                for marker in (last[2], entry[2]):
                    gaps[marker] = (expected[marker][0], "同线程 NVTX 阶段范围重叠")
            if last is None or last[1] < entry[1]:
                last = entry
        valid = [entry for entry in entries if entry[2] not in gaps]
        if valid:
            ranges[tid] = ([entry[0] for entry in valid], valid)
    return ranges


def _cuda_activities(db, tables, ranges, expected, gaps):
    # Index only launch keys that actually appeared inside a worker range.
    if not ranges:
        return
    first = min(starts[0] for starts, _ in ranges.values())
    last = max(entries[-1][1] for _, entries in ranges.values())
    owners = defaultdict(list)
    launches = {}
    for table in _API_TABLES:
        if table not in tables:
            continue
        columns = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
        names = "StringIds" in tables and "nameId" in columns
        join = "LEFT JOIN StringIds s ON a.nameId=s.id" if names else ""
        for rowid, lo, hi, tid, corr, name in db.execute(
            f"SELECT a.rowid,a.start,a.end,a.globalTid,a.correlationId,{'s.value' if names else 'NULL'} "
            f"FROM {table} a {join} WHERE a.start BETWEEN ? AND ?", (first, last),
        ):
            if tid not in ranges:
                continue
            if not _valid_ids(lo, hi) or lo > hi:
                raise ValueError(f"{table} 的 API 区间无效")
            starts, entries = ranges[tid]
            index = bisect_right(starts, lo) - 1
            if index < 0 or hi > entries[index][1]:
                continue
            _, _, marker, marker_rowid = entries[index]
            launch = isinstance(name, str) and name.startswith(_LAUNCH_NAMES)
            if not _valid_ids(corr) or corr == 0:  # CUPTI_CORRELATION_ID_UNKNOWN
                if launch:
                    gaps[f"{marker}:{table}:{rowid}"] = (expected[marker][0], "CUDA launch 缺少 correlationId")
                continue
            key = (tid & ~_TID_MASK, corr)
            owners[key].append((marker, marker_rowid, table, rowid))
            if launch:
                launches[key] = marker, f"{marker}:{table}:{rowid}"
    if not owners:
        return
    db.execute("CREATE TEMP TABLE scoped(pid INTEGER, corr INTEGER, PRIMARY KEY(pid,corr)) WITHOUT ROWID")
    db.executemany("INSERT INTO scoped VALUES (?,?)", owners.keys())
    # A repeated ID in another process is normal. A second API with the same full
    # process key is ambiguous, even if the other API fell outside every marker.
    counts = defaultdict(int)
    for table in _API_TABLES:
        if table in tables:
            for pid, corr, count in db.execute(
                f"SELECT s.pid,s.corr,count(*) FROM {table} a CROSS JOIN scoped s "
                "WHERE (a.globalTid & ~16777215)=s.pid AND a.correlationId=s.corr GROUP BY s.pid,s.corr"
            ):
                counts[pid, corr] += count
    for key, count in counts.items():
        if count != 1:
            for marker, *_ in owners.pop(key):
                gaps[marker] = (expected[marker][0], "同进程 CUDA API correlationId 不唯一")
    for table in _GPU_TABLES:
        if table not in tables:
            continue
        for rowid, lo, hi, device, context, stream, pid, corr in db.execute(
            f"SELECT g.rowid,g.start,g.end,g.deviceId,g.contextId,g.streamId,g.globalPid,g.correlationId "
            f"FROM {table} g CROSS JOIN scoped s WHERE g.globalPid=s.pid AND g.correlationId=s.corr "
            "ORDER BY g.rowid"
        ):
            calls = owners.get((pid, corr))
            if calls:
                (marker, nvtx_id, api, api_id), = calls
                if not _valid_ids(device, context, stream, lo, hi) or lo > hi:
                    raise ValueError(f"{table} 的 GPU activity 区间或资源标识无效")
                launches.pop((pid, corr), None)
                source = {"table": table, "rowid": rowid, "api_table": api, "api_rowid": api_id,
                          "nvtx_rowid": nvtx_id, "global_pid": pid, "correlation_id": corr,
                          "device_id": device, "context_id": context, "stream_id": stream,
                          "start_ns": lo, "end_ns": hi}
                yield marker, lo, hi, f"cuda:{pid}:{device}:{context}:{stream}", source
    for marker, missing_id in launches.values():
        gaps[missing_id] = (expected[marker][0], "CUDA launch 缺少唯一关联的 GPU activity")


def _import(db, capture, tp, window):
    info = _object(capture.get("nsys"), "server.nsys")
    capture_id = _text(info, "capture_id", "server.nsys")
    prefix = f"simverse:{capture_id}:"
    local_clock = f"nsys_report:{capture_id}"
    host_clock = _text(capture, "clock_id", "server")
    if host_clock == local_clock:
        raise ValueError("Nsight 报告时钟与服务时钟标识冲突")
    origin = (_integer(capture, "clock_origin_ns", "server")
              if capture.get("clock_origin_ns") is not None else None)
    requests = {}
    for row in capture["requests"]:
        rid = row.get("backend_request_id")
        if rid is not None:
            if rid in requests:
                raise ValueError("Nsight 后端请求 ID 重复")
            requests[rid] = row["request_id"]
    gaps = {}
    expected = _inventory(capture, prefix, tp, requests, gaps)
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    markers = _markers(db, tables, prefix)
    clock = _clock(markers, prefix, info, origin, window)
    for marker in markers.keys() - expected.keys() - {prefix + "anchor:begin", prefix + "anchor:end"}:
        gaps[marker] = ("nsys_inventory", "NVTX 阶段缺少独立清单项")
    if clock["reason"]:
        gaps[prefix + "clock"] = ("nsys_clock", clock["reason"])

    ledger, batches, spans, observed = defaultdict(list), {}, [], set()
    ranges = _launch_ranges(markers, expected, gaps)
    for marker, lo, hi, resource, source in _cuda_activities(db, tables, ranges, expected, gaps):
        stage, rank, step, members = expected[marker]
        batch = f"nsys:{rank}:{step}:{stage}"
        batches[batch] = members
        clock_id = local_clock
        if clock["offset_ns"] is not None and (
            clock["anchors"]["begin"]["report_ns"] <= lo <= hi <= clock["anchors"]["end"]["report_ns"]
        ):
            clock_id = host_clock
            # The trace contract starts at server origin; retain the original bounds in source.
            lo, hi = (max(0, t + clock["offset_ns"]) for t in (lo, hi))
        span_id = f"nsys:{source['table']}:{source['rowid']}"
        ledger[stage].append(span_id)
        observed.add(marker)
        spans.append({"span_id": span_id, "stage": stage, "rank": rank, "step": step, "batch_id": batch,
                      "role": "draft" if stage == "draft" else "target", "resource": resource,
                      "clock_id": clock_id, "start_ns": lo, "end_ns": hi,
                      "timing_boundary": "nsys_cuda_activity", "source": source})
    for marker in expected.keys() - observed:
        gaps.setdefault(marker, (expected[marker][0], "缺少关联的 CUDA activity"))

    scheduler = capture.get("scheduler_observations") or {}
    for i, rollback in enumerate(scheduler.get("rollbacks", [])):
        span_id = f"nsys:scheduler_rollback:{i}"
        rid = requests.get(rollback["request_id"])
        if rid is None or origin is None:
            gaps[span_id] = ("scheduler_rollback", "CPU 回退缺少请求映射或服务时钟原点")
            continue
        ledger["scheduler_rollback"].append(span_id)
        spans.append({"span_id": span_id, "stage": "scheduler_rollback", "request_id": rid,
                      "role": "scheduler", "resource": "engine_core_cpu_thread", "clock_id": host_clock,
                      "step": rollback["step"], "start_ns": max(0, rollback["start_ns"] - origin),
                      "end_ns": max(0, rollback["end_ns"] - origin),
                      "timing_boundary": "update_from_output.rejection_counter_rollback",
                      "source": {"file": "server.json", "rollback_index": i}})
    for missing_id, (stage, _) in sorted(gaps.items()):
        ledger[stage].append(missing_id)
    return {"stage_attribution": dict(ledger), "stage_spans": spans, "stage_batches": batches,
            "nsys_import": {"capture_id": capture_id, "clock": clock,
                            "missing": {key: reason for key, (_, reason) in sorted(gaps.items())}}}


def import_nsys_stages(path, capture, *, tp=None, window=None):
    """Import one mode's report with its independently recorded host and worker inventory."""
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.execute("PRAGMA temp_store=MEMORY")
            return _import(db, capture, tp, window)
    except sqlite3.Error as exc:
        raise ValueError(f"无法读取 Nsight Systems SQLite 导出：{exc}") from exc
