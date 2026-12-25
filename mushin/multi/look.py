"""How a several-object scene looks: textures, props, lights, cameras and image quality.

Nothing here touches the physics: ``decorate`` adds materials and props that collide with nothing
to the filmed run only, and ``SceneFrames`` changes what the renderer reads and puts it back. Both
draw from the pair's seed, so the two twins of a pair differ only in their objects.
"""

from __future__ import annotations

import colorsys
import io
import random
import time
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from mushin.data.render import Frames
from mushin.multi.scene import IDS, body_name

SIZE = 384
#: Textures for training scenes, and one kept for the held-out scenes.
TEXTURES = ("plain", "grain", "speckle", "checker", "blotches")
#: Light styles: brightness, tint spread, tilt, ambient share. ``coloured`` is held out.
LIGHTS = {
    "normal": ((0.7, 1.2), 0.08, 0.3), "dim": ((0.22, 0.45), 0.12, 0.6),
    "bright": ((1.5, 2.4), 0.05, 0.5), "side": ((0.8, 1.5), 0.1, 2.2),
    "warm_or_cool": ((0.7, 1.3), 0.25, 0.6), "coloured": ((0.8, 1.4), 0.55, 0.8),
}
HELD_OUT_LIGHT = "coloured"
HELD_OUT_TEXTURE = "stripes"


def _rgb(rng: random.Random, muted: bool = True) -> np.ndarray:
    s = rng.uniform(0.0, 0.35 if muted else 0.9)
    return np.array(colorsys.hsv_to_rgb(rng.random(), s, rng.uniform(0.2, 0.95)))


def texture(kind: str, rng: random.Random, size: int = 128) -> np.ndarray:
    noise = np.random.default_rng(rng.getrandbits(32))
    first, second = _rgb(rng), _rgb(rng)
    y, x = np.mgrid[0:size, 0:size] / size
    if kind == "plain":
        mix = np.full((size, size), 0.0)
    elif kind == "speckle":
        mix = (noise.random((size, size)) < rng.uniform(0.05, 0.3)).astype(float)
    elif kind == "checker":
        n = rng.choice((4, 6, 8, 12))
        mix = ((np.floor(x * n) + np.floor(y * n)) % 2)
    elif kind == "stripes":
        mix = (np.floor(x * rng.choice((6, 10, 16))) % 2)
    else:
        coarse = noise.random((3, 24) if kind == "grain" else (8, 8))
        image = Image.fromarray((coarse * 255).astype("uint8")).resize((size, size),
                                                                        Image.BICUBIC)
        mix = np.asarray(image) / 255.0
    mix = np.clip(mix + noise.normal(0, 0.04, mix.shape), 0, 1)[..., None]
    return ((first * (1 - mix) + second * mix) * 255).astype("uint8")


def decorate(seed: str, held_out: bool) -> Any:
    """A ``spec`` edit: textured table and floor, a backdrop, and props around the table."""

    def apply(spec: Any) -> None:
        rng = random.Random(seed + ":look")
        # uzumaki asks for a 1280 x 960 buffer; these frames are smaller (saves about 1 GB).
        spec.visual.global_.offwidth = spec.visual.global_.offheight = SIZE
        spec.visual.quality.shadowsize = 2048
        for name in ("table", "floor"):
            kind = HELD_OUT_TEXTURE if held_out else rng.choice(TEXTURES)
            pixels = texture(kind, rng)
            tex = spec.add_texture()
            tex.name = f"look_{name}"
            tex.type = mujoco.mjtTexture.mjTEXTURE_2D
            tex.width = tex.height = pixels.shape[0]
            tex.nchannel = 3
            tex.data = pixels.tobytes()
            material = spec.add_material()
            material.name = f"look_{name}"
            material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
            repeat = rng.choice((1, 2, 3))
            material.texrepeat = [repeat, repeat]
            material.specular = rng.uniform(0, 0.6)
            material.shininess = rng.uniform(0, 0.8)
            geom = spec.geom(name)
            geom.material = material.name
            geom.rgba = [1, 1, 1, 1]
        kinds = (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER,
                 mujoco.mjtGeom.mjGEOM_SPHERE)
        for _ in range(rng.randint(0, 7)):
            # Props stand off the table (its edge is at 0.25 m), so none is ever a listed object.
            prop = spec.worldbody.add_geom()
            prop.type = rng.choice(kinds)
            size = [rng.uniform(0.03, 0.14) for _ in range(3)]
            prop.size = size
            angle, far = rng.uniform(0, 2 * np.pi), rng.uniform(0.55, 0.95)
            prop.pos = [far * np.cos(angle), far * np.sin(angle), -0.4 + size[2]]
            prop.rgba = [*_rgb(rng, muted=False), 1.0]
            prop.contype = prop.conaffinity = 0
        marker = spec.geom("target_marker")
        if marker is None:  # some tabletop goals have no target spot
            return
        marker.rgba = [*_rgb(rng, muted=False), rng.uniform(0.3, 0.6)]
        # uzumaki draws it as big as the object that belongs there, which would name the object.
        # Twins share this seed, so both get the same mark.
        marker.size = [rng.uniform(0.012, 0.036)] * 2 + [0.0005]

    return apply


class SceneFrames(Frames):
    """``Frames`` with a closer, widely varied table camera, varied lights and image quality, and
    each object's place and visible pixels in the scene image."""

    def __init__(self, view: tuple[float, ...], wrist_camera: str | None, tool_site: str | None,
                 seed: str, count: int, held_out: bool = False,
                 disturbance: dict[str, Any] | None = None) -> None:
        super().__init__(view, wrist_camera, tool_site, random.Random(seed + ":render"), SIZE)
        rng = random.Random(seed + ":camera")
        # One camera per episode, as a mounted camera would be; Frames adds nothing on top.
        self.lookat = [rng.uniform(-0.04, 0.04), rng.uniform(-0.09, 0.0), rng.uniform(0.0, 0.04)]
        self.distance = rng.uniform(0.75, 1.15)
        self.azimuth = view[4] + rng.uniform(-35, 35)
        # The held-out scenes look down from nearly overhead, which training never does.
        self.elevation = rng.uniform(-84, -72) if held_out else rng.uniform(-68, -32)
        what = disturbance or {"name": None}
        self.what, name = what, what["name"]
        style = HELD_OUT_LIGHT if held_out else rng.choice(
            [k for k in LIGHTS if k != HELD_OUT_LIGHT])
        if name == "dim_or_bright":
            style = rng.choice(("dim", "bright"))
        self.style = style
        (low, high), spread, tilt = LIGHTS[style]
        self.light = rng.uniform(low, high)
        self.tint = np.array([rng.uniform(1 - spread, 1 + spread) for _ in range(3)])
        self.tilt = np.array([rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt), 0.0])
        self.later = rng.choice((0.35, 1.9)) if name == "light_change" else 1.0
        self.blur = rng.uniform(1.2, 2.4) if name == "blur" else rng.choice((0.0, 0.0, 0.5))
        self.noise = rng.uniform(12, 26) if name == "noise" else rng.choice((0.0, 3.0, 6.0))
        self.quality = rng.randint(45, 92)
        self.exposure = rng.choice((0.35, 1.9)) if name == "dim_or_bright" else 1.0
        self.shift = ([rng.choice((-1, 1)) * rng.uniform(4, 9), rng.uniform(-5, 5)]
                      if name == "camera_shifted" else [0.0, 0.0])
        self.spot = (rng.uniform(0.25, 0.75), rng.uniform(0.25, 0.75), rng.uniform(0.1, 0.2))
        self.first: dict[str, bytes | None] = {}
        self.renders = 0
        self.count = count
        self.truth: dict[str, Any] = {}
        #: Reported x, y of each object (``settled_pose``); the builder sets it.
        self.where: Any = None

    def _scene_camera(self, nominal: bool = False) -> Any:
        camera = mujoco.MjvCamera()
        camera.lookat[:] = self.lookat
        turn, nod = (0.0, 0.0) if nominal else self.shift
        camera.distance, camera.azimuth = self.distance, self.azimuth + turn
        camera.elevation = self.elevation + nod
        return camera

    def _randomize(self) -> list[tuple[Any, Any]]:
        model = self.model
        saved = [(a, a.copy()) for a in (model.light_diffuse, model.light_dir)]
        model.light_diffuse[:] = np.clip(model.light_diffuse * self.light * self.tint * (
            self.later if self.renders else 1.0), 0, 1)
        model.light_dir[:] = model.light_dir + self.tilt
        return saved

    def _finish(self, pixels: np.ndarray, step_seed: int, view: str) -> bytes:
        if self.exposure != 1.0:
            pixels = np.clip(pixels * self.exposure, 0, 255).astype("uint8")
        if self.noise:
            grain = np.random.default_rng(step_seed).normal(0, self.noise, pixels.shape)
            pixels = np.clip(pixels + grain, 0, 255).astype("uint8")
        image = Image.fromarray(pixels)
        if self.what["name"] == "smudge" and self.what["view"] == view:
            u, v, r = (int(c * self.size) for c in self.spot)
            blot = Image.new("L", image.size, 0)
            ImageDraw.Draw(blot).ellipse((u - r, v - r, u + r, v + r), fill=235)
            image = Image.composite(Image.new("RGB", image.size, (70, 66, 60)), image,
                                    blot.filter(ImageFilter.GaussianBlur(r / 4)))
        if self.blur:
            image = image.filter(ImageFilter.GaussianBlur(self.blur))
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=self.quality)
        return buffer.getvalue()

    def _uv(self, point: Any) -> list[float]:
        a, b = self.renderer.scene.camera[0], self.renderer.scene.camera[1]
        eye = (np.array(a.pos) + np.array(b.pos)) / 2
        forward, up = np.array(a.forward), np.array(a.up)
        right = np.cross(forward, up)
        d = np.asarray(point) - eye
        depth = float(d @ forward)
        scale = a.frustum_near / depth
        half = (a.frustum_top - a.frustum_bottom) / 2
        return [round(0.5 + float(d @ right) * scale / (2 * half), 2),
                round(0.5 - float(d @ up) * scale / (2 * half), 2)]

    def render(self) -> dict[str, bytes | None]:
        if self.model is None:
            return {"scene": None, "wrist": None}
        started = time.monotonic()
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, self.size, self.size)
        model, step_seed = self.model, self.rng.getrandbits(32)
        geoms = {}
        for i in range(self.count):
            body = model.body(body_name(i)).id
            geoms.update({g: i for g in range(model.ngeom) if model.geom_bodyid[g] == body})
        saved = self._randomize()
        out: dict[str, bytes | None] = {}
        self.truth = {"uv": {}, "visible_px": {}, "seen_rgb": {}}
        try:
            self.renderer.update_scene(self.data, self._scene_camera(nominal=True))
            for i in range(self.count):
                # The point on the table below it: its centre height would give its size away.
                x, y = self.where(i) if self.where else self.data.body(body_name(i)).xpos[:2]
                self.truth["uv"][IDS[i]] = self._uv([x, y, 0.0])
            for name, camera in (("scene", self._scene_camera()), ("wrist", self._wrist_camera())):
                if camera is None:
                    out[name] = None
                    continue
                self.renderer.update_scene(self.data, camera)
                pixels = self.renderer.render().copy()
                out[name] = self._finish(pixels, step_seed, name)
                self.renderer.enable_segmentation_rendering()
                self.renderer.update_scene(self.data, camera)
                mask = self.renderer.render()
                self.renderer.disable_segmentation_rendering()
                ids = np.where(mask[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), mask[..., 0], -1)
                counts = {}
                for i in range(self.count):
                    own = np.isin(ids, [g for g, k in geoms.items() if k == i])
                    counts[IDS[i]] = int(own.sum())
                    if name == "scene":
                        main = ids == model.geom(body_name(i)).id
                        self.truth["seen_rgb"][IDS[i]] = (
                            [int(c) for c in np.median(pixels[main], axis=0)]
                            if main.any() else None)
                if not (self.what["name"] == "camera_missing" and self.what["view"] == name):
                    self.truth["visible_px"][name] = counts
        finally:
            for array, copy in saved:
                array[:] = copy
        self.renders += 1
        if self.what["name"] == "camera_missing":
            out[self.what["view"]] = None
        elif self.what["name"] == "camera_frozen":
            view = self.what["view"]
            out[view] = self.first.setdefault(view, out[view])
        self.render_s += time.monotonic() - started
        return out
