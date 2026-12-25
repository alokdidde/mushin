"""Machine choice and launch guards, offline (no API calls)."""

import json
from pathlib import Path

import pytest

from mushin.runpod import launch
from mushin.runpod.catalog import OVERHEAD_HOURS, Offer, rank

ROOT = Path(__file__).parents[1]
OFFERS = ROOT / "configs" / "stages" / "offers_example.json"


def offer(gpu, price, memory=24, spot=False, vcpus=8, available=True):
    return Offer(gpu, memory, vcpus, price, "COMMUNITY", spot, available)


def test_rank_by_total_cost_not_hourly_price():
    resources = {"min_gpu_gb": 24, "min_vcpus": 8, "est_hours_per_unit": 1.0}
    slow_cheap = offer("NVIDIA GeForce RTX 3090", 0.22)  # 0.55x
    fast = offer("NVIDIA H100 80GB HBM3", 0.50, 80)  # 2.4x
    ranked = rank([slow_cheap, fast], resources, work_units=10)
    assert ranked[0].offer is fast
    assert ranked[0].est_hours == pytest.approx(10 / 2.4 + OVERHEAD_HOURS)


def test_rank_filters_memory_availability_spot_and_unknown_gpus():
    resources = {"min_gpu_gb": 24, "min_vcpus": 8, "est_hours_per_unit": 1.0}
    offers = [offer("NVIDIA RTX A4000", 0.1, 16), offer("NVIDIA L40S", 0.5, 48, available=False),
              offer("Mystery GPU", 0.01, 80), offer("NVIDIA GeForce RTX 4090", 0.2, spot=True),
              offer("NVIDIA GeForce RTX 4090", 0.3)]
    assert [r.offer.price_hr for r in rank(offers, resources, 1)] == [0.2, 0.3]
    assert [r.offer.price_hr for r in rank(offers, resources, 1, allow_spot=False)] == [0.3]


def test_measured_speed_overrides_the_table():
    resources = {"min_gpu_gb": 24, "est_hours_per_unit": 1.0}
    offers = [offer("NVIDIA GeForce RTX 4090", 0.34), offer("NVIDIA GeForce RTX 3090", 0.22)]
    assert rank(offers, resources, 10)[0].offer.gpu.endswith("4090")
    measured = {"NVIDIA GeForce RTX 3090": 0.9}
    assert rank(offers, resources, 10, measured)[0].offer.gpu.endswith("3090")


def test_cpu_stage_uses_cpu_offers_only():
    resources = {"min_gpu_gb": 0, "min_vcpus": 32, "core_hours_per_unit": 1.6}
    offers = [offer("cpu", 0.64, 0, vcpus=32), offer("cpu", 0.2, 0, vcpus=16),
              offer("NVIDIA GeForce RTX 4090", 0.2)]
    ranked = rank(offers, resources, 200)
    assert [r.offer.vcpus for r in ranked] == [32]


@pytest.mark.parametrize("stage", sorted((ROOT / "configs" / "stages").glob("*.yaml")))
def test_dry_run_starts_nothing(stage, capsys, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("dry run must not call the API")

    monkeypatch.setattr(launch, "RunPodClient", fail)
    assert launch.main([str(stage), "--dry-run", "--offers", str(OFFERS)]) == 0
    out = capsys.readouterr().out
    assert "chosen:" in out and "cost cap" in out and "nothing started" in out


def test_start_requires_an_approved_cap(monkeypatch, capsys):
    monkeypatch.setattr(launch, "RunPodClient", lambda: pytest.fail("must not start"))
    stage = ROOT / "configs" / "stages" / "sft_lora.yaml"
    assert launch.main([str(stage), "--offers", str(OFFERS)]) == 3
    assert launch.main([str(stage), "--offers", str(OFFERS), "--approve-cap", "0.5"]) == 3


def test_pod_spec_keeps_secrets_out_and_pins_the_commit():
    stage = launch.load_stage(ROOT / "configs" / "stages" / "sft_warmup.yaml")
    pick = launch.choose(stage, launch.read_offers(OFFERS))[0]
    spec = launch.pod_spec(stage, pick, "abc123")
    assert spec["env"]["MUSHIN_COMMIT"] == "abc123"
    assert spec["env"]["HF_TOKEN"] == "{{ RUNPOD_SECRET_HF_TOKEN }}"
    assert "abc123/scripts/pod_job.sh" in " ".join(spec["dockerStartCmd"])
    assert spec["gpuTypeIds"] == [pick.offer.gpu]
    json.dumps(spec)


def test_pod_deadline_keeps_an_orphaned_pod_under_its_cap():
    stage = launch.load_stage(ROOT / "configs" / "stages" / "sft_warmup.yaml")
    pick = launch.choose(stage, launch.read_offers(OFFERS))[0]
    hours = int(launch.pod_spec(stage, pick, "abc")["env"]["MUSHIN_MAX_SECONDS"]) / 3600
    assert hours <= stage["max_hours"]
    assert (hours + launch.UPLOAD_GRACE_H) * pick.offer.price_hr <= pick.cap + 1e-6


@pytest.mark.parametrize("stage", sorted((ROOT / "configs" / "stages").glob("*.yaml")))
def test_stage_command_is_one_shell_line(stage):
    # In a folded YAML block a more-indented line keeps its newline, which splits the command
    # in two and drops the arguments after it (this hit the first datagen relaunch).
    assert "\n" not in launch.load_stage(stage)["command"]


def test_pods_go_through_graphql_when_the_rest_host_is_unreachable(monkeypatch):
    import urllib.error

    from mushin.runpod import client as C

    calls = []

    def request(self, method, url, body=None):
        calls.append((method, url, body))
        if url.startswith(C.REST):
            raise urllib.error.URLError("Tunnel connection failed: 502")
        return {"data": {"pod": {"id": "p1", "desiredStatus": "RUNNING"}}}

    monkeypatch.setattr(C.RunPodClient, "_request", request)
    api = C.RunPodClient(api_key="k")
    stage = launch.load_stage(ROOT / "configs" / "stages" / "sft_warmup.yaml")
    pick = next(r for r in launch.choose(stage, launch.read_offers(OFFERS)) if not r.offer.spot)
    spec = launch.pod_spec(stage, pick, "abc123")
    assert api.create_pod(spec)["id"] == "p1"
    sent = calls[-1][2]["variables"]["input"]
    assert sent["gpuTypeId"] == pick.offer.gpu and "abc123/scripts/pod_job.sh" in sent["dockerArgs"]
    assert {"key": "HF_TOKEN", "value": "{{ RUNPOD_SECRET_HF_TOKEN }}"} in sent["env"]
    assert api.get_pod("p1")["desiredStatus"] == "RUNNING"
    api.stop_pod("p1")
    api.terminate_pod("p1")
    # One read decided it; nothing was ever created or stopped twice.
    assert [m for m, u, _ in calls if u.startswith(C.REST)] == ["GET"]


def test_pods_use_rest_when_it_answers(monkeypatch):
    from mushin.runpod import client as C

    calls = []
    monkeypatch.setattr(C.RunPodClient, "_request",
                        lambda self, method, url, body=None: calls.append((method, url)) or {})
    C.RunPodClient(api_key="k").create_pod({"name": "x"})
    assert calls == [("GET", f"{C.REST}/pods"), ("POST", f"{C.REST}/pods")]


def test_cpu_pod_as_graphql():
    from mushin.runpod.client import graphql_pod

    stage = launch.load_stage(ROOT / "configs" / "stages" / "relabel_trial.yaml")
    pick = launch.choose(stage, launch.read_offers(OFFERS))[0]
    query, variables = graphql_pod(launch.pod_spec(stage, pick, "abc"))
    assert "deployCpuPod" in query
    assert variables["input"]["instanceId"].startswith(f"{pick.offer.flavor or 'cpu3c'}-32-")
    assert not {"volumeInGb", "volumeMountPath"} & set(variables["input"])


def test_launch_moves_on_when_a_machine_is_gone(monkeypatch, tmp_path):
    from mushin.runpod.client import NoMachine

    asked = []

    class Client:
        def create_pod(self, spec):
            asked.append(spec["gpuTypeIds"][0])
            if len(asked) == 1:
                raise NoMachine("gone")
            return {"id": "p2"}

    monkeypatch.setattr(launch, "RunPodClient", Client)
    monkeypatch.setattr(launch, "REPO", tmp_path)
    monkeypatch.setattr(launch, "git_commit", lambda: "abc")
    watched = []
    monkeypatch.setattr(launch, "watch", lambda client, pod, *rest: watched.append(pod))
    stage = ROOT / "configs" / "stages" / "sft_lora.yaml"
    assert launch.main([str(stage), "--offers", str(OFFERS), "--approve-cap", "50"]) == 0
    assert len(asked) == 2 and watched == ["p2"]
