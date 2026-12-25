"""Minimal RunPod API client (standard library only).

Prices and availability come from the GraphQL API (``gpuTypes`` and ``cpuFlavors``); pods are
created, read, stopped and terminated through the REST API (``/v1/pods``), or through the GraphQL
API's pod calls when the REST host cannot be reached at all. The key is read from
``RUNPOD_API_KEY`` and never logged. Field names follow RunPod's public API docs; the training
thread checks them with a read-only ``offers`` call before the first paid start.
"""

from __future__ import annotations

import json
import os
import shlex
import urllib.error
import urllib.request
from typing import Any

from mushin.runpod.catalog import Offer

GRAPHQL = "https://api.runpod.io/graphql"
REST = "https://rest.runpod.io/v1"

GPU_QUERY = """
query GpuTypes {
  gpuTypes {
    id displayName memoryInGb secureCloud communityCloud
    securePrice communityPrice secureSpotPrice communitySpotPrice
    lowestPrice(input: {gpuCount: 1}) { stockStatus maxUnreservedGpuCount }
  }
}
"""

CPU_FLAVORS = ("cpu3c", "cpu3g", "cpu5c", "cpu5g")
#: vCPU counts offered for CPU pods; RAM is the flavor's multiplier times this.
CPU_SIZES = (8, 16, 32)
CPU_QUERY = """
query CpuFlavor {
  cpuFlavors(input: {id: "%s"}) {
    id ramMultiplier
    specifics(input: {instanceId: "%s"}) { stockStatus securePrice }
  }
}
"""


class RunPodError(RuntimeError):
    pass


class NoMachine(RunPodError):
    """The offer was gone by the time the pod was requested; nothing was started."""


def graphql_pod(spec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """A REST pod spec (``launch.pod_spec``) as a GraphQL mutation and its variables."""
    pod = {
        "name": spec["name"], "imageName": spec["imageName"], "cloudType": spec["cloudType"],
        "containerDiskInGb": spec["containerDiskInGb"], "volumeInGb": spec["volumeInGb"],
        "volumeMountPath": spec["volumeMountPath"],
        "dockerArgs": shlex.join(spec["dockerStartCmd"]),
        "env": [{"key": k, "value": v} for k, v in spec["env"].items()],
    }
    if spec.get("networkVolumeId"):
        pod["networkVolumeId"] = spec["networkVolumeId"]
    if spec["computeType"] == "CPU":
        flavor, vcpus = spec["cpuFlavorIds"][0], spec["vcpuCount"]
        ram = vcpus * (2 if flavor.endswith("c") else 4)
        pod["instanceId"] = f"{flavor}-{vcpus}-{ram}"
        # CPU pods have no separate volume here: /workspace lives on the container disk.
        pod["containerDiskInGb"] += pod.pop("volumeInGb")
        del pod["volumeMountPath"]
        return ("mutation Start($input: deployCpuPodInput!) { deployCpuPod(input: $input) "
                "{ id desiredStatus } }", {"input": pod})
    pod.update(gpuCount=spec["gpuCount"], gpuTypeId=spec["gpuTypeIds"][0])
    if spec.get("interruptible"):
        raise RunPodError("spot pods need the REST API (they take a bid); set allow_spot: false")
    return ("mutation Start($input: PodFindAndDeployOnDemandInput) "
            "{ podFindAndDeployOnDemand(input: $input) { id desiredStatus } }", {"input": pod})


class RunPodClient:
    def __init__(self, api_key: str | None = None, timeout: float = 30.0) -> None:
        self.api_key = api_key or os.environ.get("RUNPOD_API_KEY")
        if not self.api_key:
            raise RunPodError("RUNPOD_API_KEY is not set")
        self.timeout = timeout
        self._rest_up: bool | None = None

    def _request(self, method: str, url: str, body: Any = None) -> Any:
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(url, data=data, method=method, headers={
            "Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
            # rest.runpod.io rejects urllib's default User-Agent (Cloudflare error 1010).
            "User-Agent": "mushin-launcher/0.1"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:  # noqa: S310
                text = response.read().decode()
        except urllib.error.HTTPError as error:
            raise RunPodError(f"{method} {url.split('?')[0]}: HTTP {error.code} "
                              f"{error.read().decode()[:300]}") from None
        return json.loads(text) if text else None

    def offers(self, vcpus_per_gpu: int = 8) -> list[Offer]:
        reply = self._request("POST", GRAPHQL, {"query": GPU_QUERY})
        if reply.get("errors"):
            raise RunPodError(f"gpuTypes: {reply['errors']}")
        out = []
        for gpu in reply["data"]["gpuTypes"]:
            stock = (gpu.get("lowestPrice") or {}).get("stockStatus")
            available = stock not in (None, "", "None")
            for cloud, flag, price, spot_price in (
                ("COMMUNITY", "communityCloud", "communityPrice", "communitySpotPrice"),
                ("SECURE", "secureCloud", "securePrice", "secureSpotPrice"),
            ):
                if not gpu.get(flag):
                    continue
                for spot, value in ((False, gpu.get(price)), (True, gpu.get(spot_price))):
                    if value:
                        out.append(Offer(gpu["id"], int(gpu.get("memoryInGb") or 0),
                                         vcpus_per_gpu, float(value), cloud, spot, available))
        return out + self.cpu_offers()

    def cpu_offers(self) -> list[Offer]:
        """CPU pods (secure cloud, on-demand only), one offer per flavor and size."""
        out = []
        for flavor in CPU_FLAVORS:
            ram = 2 if flavor.endswith("c") else 4
            for vcpus in CPU_SIZES:
                instance = f"{flavor}-{vcpus}-{vcpus * ram}"
                reply = self._request("POST", GRAPHQL, {"query": CPU_QUERY % (flavor, instance)})
                for row in (reply.get("data") or {}).get("cpuFlavors") or []:
                    info = row.get("specifics") or {}
                    if info.get("securePrice"):
                        out.append(Offer("cpu", 0, vcpus, float(info["securePrice"]), "SECURE",
                                         False, info.get("stockStatus") not in (None, "", "None"),
                                         flavor))
        return out

    def rest_up(self) -> bool:
        """Whether the REST host answers. Checked once with a read, before anything is created,
        so a pod is never requested twice."""
        if self._rest_up is None:
            try:
                self._request("GET", f"{REST}/pods")
                self._rest_up = True
            except urllib.error.URLError:
                self._rest_up = False
        return self._rest_up

    def _graphql(self, query: str, variables: dict[str, Any]) -> Any:
        reply = self._request("POST", GRAPHQL, {"query": query, "variables": variables})
        if reply.get("errors"):
            messages = [str(e.get("message")) for e in reply["errors"]]
            gone = any("no longer any instances available" in m
                       or "does not have the resources" in m for m in messages)
            raise (NoMachine if gone else RunPodError)(f"GraphQL: {messages}")
        return next(iter(reply["data"].values()))

    def create_pod(self, spec: dict[str, Any]) -> dict[str, Any]:
        if self.rest_up():
            return self._request("POST", f"{REST}/pods", spec)
        query, variables = graphql_pod(spec)
        pod = self._graphql(query, variables)
        if not pod:
            raise NoMachine("no machine is free for this pod right now")
        return pod

    def get_pod(self, pod_id: str) -> dict[str, Any]:
        if self.rest_up():
            return self._request("GET", f"{REST}/pods/{pod_id}")
        return self._graphql("query Pod($input: PodFilter) { pod(input: $input) "
                             "{ id desiredStatus } }", {"input": {"podId": pod_id}})

    def stop_pod(self, pod_id: str) -> None:
        if self.rest_up():
            self._request("POST", f"{REST}/pods/{pod_id}/stop")
            return
        self._graphql("mutation Stop($input: PodStopInput!) { podStop(input: $input) "
                      "{ id desiredStatus } }", {"input": {"podId": pod_id}})

    def terminate_pod(self, pod_id: str) -> None:
        if self.rest_up():
            self._request("DELETE", f"{REST}/pods/{pod_id}")
            return
        self._request("POST", GRAPHQL, {
            "query": "mutation End($input: PodTerminateInput!) { podTerminate(input: $input) }",
            "variables": {"input": {"podId": pod_id}}})

    def balance(self) -> float | None:
        reply = self._request("POST", GRAPHQL, {"query": "query { myself { clientBalance } }"})
        return ((reply.get("data") or {}).get("myself") or {}).get("clientBalance")
