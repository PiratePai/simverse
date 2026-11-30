"""CPU checks of the worker's NVTX ranges and service-clock witnesses."""
import asyncio
import sys
from types import SimpleNamespace

import pytest

from simverse.execute import service_trace_vllm
from simverse.execute.service_trace_cuda import _RankCapture


@pytest.mark.parametrize("speculative", [False, True])
def test_nvtx_stage_inventory_and_device_launch_boundaries(speculative):
    active, observed = [], []
    stream = SimpleNamespace(cuda_stream=4)
    cuda = SimpleNamespace(
        get_allocator_backend=lambda: "other", synchronize=lambda device: None, current_stream=lambda device: stream,
        Event=lambda **kw: SimpleNamespace(record=lambda stream: None, elapsed_time=lambda end: 0),
        nvtx=SimpleNamespace(range_push=active.append, range_pop=active.pop),
    )

    def launch():
        assert len(active) <= 1
        observed.append(active[-1] if active else None)

    runner = SimpleNamespace(
        kv_connector=SimpleNamespace(pre_forward=lambda *_: None, finish_forward=lambda: None),
        speculator=SimpleNamespace(propose=launch), rejection_sampler=launch, postprocess_sampled=launch,
    )

    def execute(output, tensors, dummy):
        runner.kv_connector.pre_forward(output, output.batch)
        launch()
        runner.kv_connector.finish_forward()
        if speculative:
            runner.execute_model_state = SimpleNamespace(num_spec_tokens_to_schedule=1)

    def sample(output):
        if output.scheduled_spec_decode_tokens:
            runner.rejection_sampler()
            runner.postprocess_sampled()
        if speculative:
            runner.speculator.propose()

    runner.execute_model, runner.sample_tokens = execute, sample
    worker = SimpleNamespace(device=SimpleNamespace(index=0), rank=1, model_runner=runner)
    capture = _RankCapture(worker, cuda, speculative, capture_id="scope")
    flags_by_batch = ([True, True], [False, False], [True, False], None, [False, False], [True, True])
    for index, flags in enumerate(flags_by_batch, 1):
        batch = SimpleNamespace(req_ids=None if index == 6 else ["b", "a"], is_prefilling_np=flags)
        row = SimpleNamespace(batch=batch, total_num_scheduled_tokens=2, num_scheduled_tokens={"a": 1, "b": 1},
                              scheduled_spec_decode_tokens={"b": [3]} if index == 5 and speculative else {})
        runner.execute_model(row)
        runner.sample_tokens(row)
        assert active == []
    report = capture.finish()
    phases = {i: [stage["stage"] for stage in report["nsys_stages"] if stage["step"] == i]
              for i in range(1, len(flags_by_batch) + 1)}
    expected = ["prefill", "decode", "mixed_forward", "unclassified_forward",
                "verify" if speculative else "decode", "unclassified_forward"]
    expected_markers = []
    for step, forward in enumerate(expected, 1):
        stages = [forward]
        if forward == "verify":
            stages.extend(["rejection_sampling", "recovery"])
        if speculative:
            stages.append("draft")
        assert phases[step] == stages
        expected_markers.extend(None if stage == "unclassified_forward" else f"simverse:scope:1:{step}:{stage}"
                                for stage in stages)
    assert observed == expected_markers
    assert all(row["request_ids"] == ["a", "b"] for row in report["nsys_stages"])
    assert bool(report["steps"]) == speculative
    assert runner.execute_model is execute


def test_baseline_profile_brackets_worker_and_maps_native_request(monkeypatch):
    events = []
    now = 1_000_000_000
    waits = []

    async def sleep(seconds):
        nonlocal now
        duration = round(seconds * 1_000_000_000)
        waits.append(duration)
        # Event loops can wake a timer up to one clock tick early.
        now += duration - (1_000_000 if len(waits) == 1 else 0)

    async def rpc(name, timeout, args=()):
        events.append((name, args))
        return []

    async def pause(**kwargs):
        pass

    async def requests(engine, params, plan, origin):
        engine.output_processor.add_request(SimpleNamespace(external_req_id="a", request_id="backend-a"))
        return [{"request_id": "a"}]

    def mark(label):
        events.append(label)

    engine = SimpleNamespace(pause_generation=pause, resume_generation=pause, collective_rpc=rpc,
                             output_processor=SimpleNamespace(add_request=lambda req: None))
    monkeypatch.setattr(service_trace_vllm, "capture_requests", requests)
    monkeypatch.setattr(service_trace_vllm, "time", SimpleNamespace(monotonic_ns=lambda: now))
    monkeypatch.setattr(asyncio, "sleep", sleep)
    monkeypatch.setitem(sys.modules, "torch.cuda", SimpleNamespace(nvtx=SimpleNamespace(mark=mark)))
    nsys = {"capture_id": "scope", "anchors": {}}
    plan = {"window": {"end_ns": 1_000_000}}
    origin, rows, _, _ = asyncio.run(service_trace_vllm.capture_service_window(engine, None, plan, False, nsys))
    assert rows == [{"request_id": "a", "backend_request_id": "backend-a"}]
    assert events == ["simverse:scope:anchor:begin", ("simverse_begin_trace", (False, "scope")),
                      ("simverse_end_trace", ()), "simverse:scope:anchor:end"]
    begin, end = nsys["anchors"]["begin"], nsys["anchors"]["end"]
    assert begin["before_ns"] <= begin["after_ns"] < origin
    assert origin + plan["window"]["end_ns"] <= end["before_ns"] <= end["after_ns"]
    assert waits == [101_000_000, 1_000_000]
