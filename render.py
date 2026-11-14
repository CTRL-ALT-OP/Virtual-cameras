"""Two camera passes over one hall. The wide shot is fixed; the PTZ sits 0.4 m above it."""

from __future__ import annotations

import math

import moderngl
import numpy as np
import pygame
from PIL import Image

from ptz import PTZ_EYE, PtzView, WIDE_EYE, WIDE_HFOV, WIDE_TARGET
from scene import HallScene
from slides import SLIDE_H, SLIDE_W

_LIT_VERT = """
#version 330
uniform mat4 mvp;
uniform float time;
uniform float sway;
in vec3 in_pos;
in vec3 in_normal;
in vec3 in_color;
in float in_part;
in vec3 in_origin;
in vec3 in_tint;
in float in_phase;
in float in_yaw;
out vec3 v_color;
out vec3 v_normal;
void main() {
    vec3 p = in_pos;
    if (sway > 0.5 && in_part > 1.5) {
        float c = cos(in_yaw);
        float s = sin(in_yaw);
        p.x = in_pos.x * c - in_pos.z * s;
        p.z = in_pos.x * s + in_pos.z * c;
    }
    if (sway > 0.5) {
        float h = clamp(p.y, 0.0, 1.7) / 1.7;
        p.x += sin(time * 1.7 + in_phase) * 0.028 * h;
    }
    gl_Position = mvp * vec4(p + in_origin, 1.0);
    v_normal = in_normal;
    vec3 albedo = in_color;
    if (in_part > 0.5 && in_part < 1.5) {
        albedo *= in_tint;
    }
    v_color = albedo;
}
"""

_LIT_FRAG = """
#version 330
in vec3 v_color;
in vec3 v_normal;
out vec4 frag;
void main() {
    vec3 n = normalize(v_normal);
    float key = max(dot(n, normalize(vec3(0.18, 0.86, 0.42))), 0.0);
    float fill = max(dot(n, normalize(vec3(-0.15, 0.2, 0.95))), 0.0);
    frag = vec4(v_color * (0.34 + 0.56 * key + 0.18 * fill), 1.0);
}
"""

_SCREEN_VERT = """
#version 330
uniform mat4 mvp;
in vec3 in_pos;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    gl_Position = mvp * vec4(in_pos, 1.0);
    v_uv = in_uv;
}
"""

_SCREEN_FRAG = """
#version 330
uniform sampler2D slide;
in vec2 v_uv;
out vec4 frag;
void main() {
    frag = vec4(texture(slide, v_uv).rgb * 1.2, 1.0);
}
"""

_POST_VERT = """
#version 330
in vec2 in_pos;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    gl_Position = vec4(in_pos, 0.0, 1.0);
    v_uv = in_uv;
}
"""

_POST_FRAG = """
#version 330
uniform sampler2D tex;
uniform float flip_h;
uniform float flip_v;
uniform float distort;
uniform float brightness;
uniform float contrast;
uniform float gain;
uniform vec3 wb;
uniform float blur;
uniform float power;
in vec2 v_uv;
out vec4 frag;
void main() {
    vec2 uv = v_uv;
    if (flip_h > 0.5) uv.x = 1.0 - uv.x;
    if (flip_v > 0.5) uv.y = 1.0 - uv.y;
    if (distort > 0.5) {
        vec2 p = uv * 2.0 - 1.0;
        // Barrel curve that stays inside the frame, so the wide shot still fills 16:9.
        p *= 1.0 - 0.14 * dot(p, p);
        uv = p * 0.5 + 0.5;
    }
    vec3 color;
    if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) {
        color = vec3(0.0);
    } else {
        color = texture(tex, uv).rgb;
        if (blur > 0.02) {
            vec2 off = vec2(blur * 0.014);
            color = color * 0.36
                + texture(tex, uv + vec2(off.x, 0.0)).rgb * 0.16
                + texture(tex, uv - vec2(off.x, 0.0)).rgb * 0.16
                + texture(tex, uv + vec2(0.0, off.y)).rgb * 0.16
                + texture(tex, uv - vec2(0.0, off.y)).rgb * 0.16;
        }
        color = (color - 0.5) * contrast + 0.5;
        color *= brightness * gain * wb;
        color = pow(max(color, vec3(0.0)), vec3(1.0 / 2.2));
    }
    if (power < 0.5) color = vec3(0.0);
    frag = vec4(color, 1.0);
}
"""

_BLIT_FRAG = """
#version 330
uniform sampler2D tex;
in vec2 v_uv;
out vec4 frag;
void main() {
    frag = vec4(texture(tex, v_uv).rgb, 1.0);
}
"""


def _mat_bytes(matrix: np.ndarray) -> bytes:
    return np.ascontiguousarray(matrix.T, dtype=np.float32).tobytes()


def vertical_fov(horizontal_deg: float, aspect: float) -> float:
    half = math.tan(math.radians(horizontal_deg) / 2.0) / aspect
    return math.degrees(2.0 * math.atan(half))


def perspective(fovy_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fovy_deg) / 2.0)
    matrix = np.zeros((4, 4), dtype=np.float32)
    matrix[0, 0] = f / aspect
    matrix[1, 1] = f
    matrix[2, 2] = (far + near) / (near - far)
    matrix[2, 3] = (2.0 * far * near) / (near - far)
    matrix[3, 2] = -1.0
    return matrix


def look_at(eye: np.ndarray, center: np.ndarray, up: np.ndarray) -> np.ndarray:
    forward = center - eye
    forward = forward / np.linalg.norm(forward)
    side = np.cross(forward, up)
    length = np.linalg.norm(side)
    if length < 1e-5:
        alt = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        side = np.cross(forward, alt)
        length = np.linalg.norm(side)
    side = side / length
    new_up = np.cross(side, forward)
    matrix = np.eye(4, dtype=np.float32)
    matrix[0, 0:3] = side
    matrix[1, 0:3] = new_up
    matrix[2, 0:3] = -forward
    matrix[0, 3] = -float(np.dot(side, eye))
    matrix[1, 3] = -float(np.dot(new_up, eye))
    matrix[2, 3] = float(np.dot(forward, eye))
    return matrix


def _camera_mvp(eye, target, hfov: float, aspect: float) -> np.ndarray:
    view = look_at(np.asarray(eye, dtype=np.float32), np.asarray(target, dtype=np.float32), np.array([0.0, 1.0, 0.0], np.float32))
    proj = perspective(vertical_fov(hfov, aspect), aspect, 0.08, 90.0)
    return proj @ view


class Renderer:
    def __init__(self, ctx: moderngl.Context, scene: HallScene) -> None:
        self.ctx = ctx
        self.width = 1280
        self.height = 720
        self.time = 0.0
        self.lit = ctx.program(vertex_shader=_LIT_VERT, fragment_shader=_LIT_FRAG)
        self.screen_prog = ctx.program(vertex_shader=_SCREEN_VERT, fragment_shader=_SCREEN_FRAG)
        self.post = ctx.program(vertex_shader=_POST_VERT, fragment_shader=_POST_FRAG)
        self.blit = ctx.program(vertex_shader=_POST_VERT, fragment_shader=_BLIT_FRAG)
        self.screen_prog["slide"].value = 0
        self.post["tex"].value = 0
        self.blit["tex"].value = 0

        self.wide_target, self.wide_fbo = self._target()
        self.ptz_target, self.ptz_fbo = self._target()
        self.wide_present, self.wide_present_fbo = self._target()
        self.ptz_present, self.ptz_present_fbo = self._target()

        self.slide_tex = ctx.texture((SLIDE_W, SLIDE_H), 3)
        self.slide_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.slide_tex.repeat_x = False
        self.slide_tex.repeat_y = False

        quad = np.array(
            [
                -1, -1, 0, 0,
                1, -1, 1, 0,
                1, 1, 1, 1,
                -1, -1, 0, 0,
                1, 1, 1, 1,
                -1, 1, 0, 1,
            ],
            dtype="f4",
        )
        self.quad = ctx.buffer(quad.tobytes())
        self.post_vao = ctx.vertex_array(self.post, [(self.quad, "2f 2f", "in_pos", "in_uv")])
        self.blit_vao = ctx.vertex_array(self.blit, [(self.quad, "2f 2f", "in_pos", "in_uv")])

        identity = np.zeros((1, 8), dtype=np.float32)
        identity[0, 3:6] = (1, 1, 1)
        self.hall_vao = self._mesh_vao(scene.hall, identity)
        self.chair_vao = self._mesh_vao(scene.chair, scene.chairs)
        self.people_buf = ctx.buffer(scene.people.tobytes(), dynamic=True)
        self.people_vao = self._mesh_vao(scene.seated, None, self.people_buf)
        self.speaker_buf = ctx.buffer(scene.speaker.tobytes(), dynamic=True)
        self.speaker_vao = self._mesh_vao(scene.standing, None, self.speaker_buf)
        self.screen_vao = ctx.vertex_array(
            self.screen_prog,
            [(ctx.buffer(scene.screen.tobytes()), "3f 2f", "in_pos", "in_uv")],
        )
        self.people_count = scene.people.shape[0]
        self.chair_count = scene.chairs.shape[0]
        self.ptz_label = self._label("PTZ")
        self.wide_label = self._label("WIDE")

    def _target(self):
        color = self.ctx.texture((self.width, self.height), 3)
        color.filter = (moderngl.LINEAR, moderngl.LINEAR)
        color.repeat_x = False
        color.repeat_y = False
        depth = self.ctx.depth_renderbuffer((self.width, self.height))
        return color, self.ctx.framebuffer(color_attachments=[color], depth_attachment=depth)

    def _mesh_vao(self, vertices: np.ndarray, instances: np.ndarray | None, instance_buffer=None):
        vbo = self.ctx.buffer(np.ascontiguousarray(vertices).tobytes())
        if instance_buffer is None:
            instance_buffer = self.ctx.buffer(np.ascontiguousarray(instances).tobytes())
        return self.ctx.vertex_array(
            self.lit,
            [
                (vbo, "3f 3f 3f 1f", "in_pos", "in_normal", "in_color", "in_part"),
                (instance_buffer, "3f 3f 1f 1f /i", "in_origin", "in_tint", "in_phase", "in_yaw"),
            ],
        )

    def _label(self, text: str):
        font = pygame.font.SysFont("segoeui", 22, bold=True)
        surface = font.render(text, True, (255, 255, 255), (0, 0, 0))
        data = pygame.image.tobytes(surface, "RGBA", True)
        texture = self.ctx.texture(surface.get_size(), 4, data)
        texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
        return texture

    def render(self, scene: HallScene, view: PtzView, window_size: tuple[int, int]) -> None:
        if scene.slide_dirty:
            self.slide_tex.write(scene.slide)
            scene.slide_dirty = False
        self.people_buf.write(np.ascontiguousarray(scene.people).tobytes())
        self.speaker_buf.write(np.ascontiguousarray(scene.speaker).tobytes())

        aspect = self.width / self.height
        wide_mvp = _camera_mvp(WIDE_EYE, WIDE_TARGET, WIDE_HFOV, aspect)
        ptz_mvp = _camera_mvp(PTZ_EYE, PTZ_EYE + view.forward, view.hfov, aspect)
        self._draw_world(self.wide_fbo, wide_mvp)
        self._draw_world(self.ptz_fbo, ptz_mvp)
        self._present_wide()
        self._present_ptz(view)
        self._draw_window(window_size)

    def read_wide(self) -> bytes:
        return self._read_present(self.wide_present_fbo)

    def read_ptz(self) -> bytes:
        return self._read_present(self.ptz_present_fbo)

    def _read_present(self, fbo) -> bytes:
        fbo.use()
        raw = fbo.read(components=3, alignment=1)
        image = np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.width, 3)
        return np.ascontiguousarray(image[::-1]).tobytes()

    def save_preview(self, path: str) -> None:
        stacked = Image.new("RGB", (self.width, self.height * 2))
        stacked.paste(self._fbo_image(self.ptz_present_fbo), (0, 0))
        stacked.paste(self._fbo_image(self.wide_present_fbo), (0, self.height))
        stacked.save(path)

    def _fbo_image(self, fbo) -> Image.Image:
        fbo.use()
        raw = fbo.read(components=3, alignment=1)
        image = Image.frombytes("RGB", (self.width, self.height), raw)
        return image.transpose(Image.FLIP_TOP_BOTTOM)

    def _draw_world(self, fbo, mvp: np.ndarray) -> None:
        fbo.use()
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.viewport = (0, 0, self.width, self.height)
        fbo.clear(0.07, 0.075, 0.085, 1.0, depth=1.0)
        self.lit["mvp"].write(_mat_bytes(mvp))
        self.lit["time"].value = self.time
        self.lit["sway"].value = 0.0
        self.hall_vao.render()
        self.chair_vao.render(instances=self.chair_count)
        self.lit["sway"].value = 1.0
        self.people_vao.render(instances=self.people_count)
        self.speaker_vao.render(instances=1)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.screen_prog["mvp"].write(_mat_bytes(mvp))
        self.slide_tex.use(0)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.screen_vao.render()

    def _present_wide(self) -> None:
        self._post_to(
            self.wide_target,
            self.wide_present_fbo,
            distort=1.0,
            flip_h=0.0,
            flip_v=0.0,
            brightness=1.0,
            contrast=1.0,
            gain=1.0,
            wb=(1.0, 1.0, 1.0),
            blur=0.0,
            power=1.0,
        )

    def _present_ptz(self, view: PtzView) -> None:
        self._post_to(
            self.ptz_target,
            self.ptz_present_fbo,
            distort=0.0,
            flip_h=1.0 if view.flip_h else 0.0,
            flip_v=1.0 if view.flip_v else 0.0,
            brightness=view.brightness,
            contrast=view.contrast,
            gain=view.gain,
            wb=view.wb,
            blur=view.blur,
            power=1.0 if view.power else 0.0,
        )

    def _post_to(self, source, fbo, **uniforms) -> None:
        fbo.use()
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.viewport = (0, 0, self.width, self.height)
        source.use(0)
        for name, value in uniforms.items():
            self.post[name].value = value
        self.post_vao.render()

    def _draw_window(self, window_size: tuple[int, int]) -> None:
        win_w, win_h = window_size
        half = win_h // 2
        self.ctx.screen.use()
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.viewport = (0, 0, win_w, win_h)
        self.ctx.clear(0.0, 0.0, 0.0)
        self._blit(self.ptz_present, self._fit(0, half, win_w, win_h - half))
        self._blit(self.wide_present, self._fit(0, 0, win_w, half))
        ptz_view = self._fit(0, half, win_w, win_h - half)
        wide_view = self._fit(0, 0, win_w, half)
        self._blit(self.ptz_label, (ptz_view[0] + 12, ptz_view[1] + ptz_view[3] - 40, self.ptz_label.size[0], self.ptz_label.size[1]))
        self._blit(self.wide_label, (wide_view[0] + 12, wide_view[1] + wide_view[3] - 40, self.wide_label.size[0], self.wide_label.size[1]))

    def _blit(self, texture, viewport) -> None:
        self.ctx.viewport = tuple(int(v) for v in viewport)
        texture.use(0)
        self.blit_vao.render()

    def _fit(self, x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
        aspect = self.width / self.height
        if h <= 0 or w <= 0:
            return (x, y, max(w, 1), max(h, 1))
        if (w / h) > aspect:
            fitted = int(h * aspect)
            x += (w - fitted) // 2
            w = fitted
        else:
            fitted = int(w / aspect)
            y += (h - fitted) // 2
            h = fitted
        return (x, y, max(w, 1), max(h, 1))
