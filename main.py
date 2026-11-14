"""Wide broadcast camera under a VISCA PTZ, both looking at one conference hall."""

from __future__ import annotations

import argparse
import logging
import sys

import pygame

from ptz import PTZ_EYE, PtzState
from render import Renderer
from rtsp_out import RtspOutput
from scene import HallScene
from visca_server import ViscaServer


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulated conference-hall cameras")
    parser.add_argument("--port", type=int, default=1259, help="VISCA UDP port (controller default is 1259)")
    parser.add_argument("--frames", type=int, default=0, help="Render this many frames and exit (0 runs until the window closes)")
    parser.add_argument("--screenshot", default="", help="Save a stacked PTZ-over-wide PNG on the last frame")
    parser.add_argument("--rtsp-port", type=int, default=8554, help="RTSP port for OBS (default 8554; the next free port is used if this one is taken)")
    parser.add_argument("--no-rtsp", action="store_true", help="Do not start the RTSP publishers")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    pygame.init()
    pygame.display.set_caption("Conference hall  —  PTZ above wide")
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
    flags = pygame.OPENGL | pygame.DOUBLEBUF
    try:
        pygame.display.set_mode((960, 1080), flags, vsync=0)
    except TypeError:
        pygame.display.set_mode((960, 1080), flags)

    import moderngl

    scene = HallScene()
    ctx = moderngl.create_context()
    ctx.disable(moderngl.CULL_FACE)
    renderer = Renderer(ctx, scene)
    ptz = PtzState()
    visca = ViscaServer(ptz, port=args.port)
    rtsp = RtspOutput(renderer.width, renderer.height, fps=30, port=args.rtsp_port)

    if visca.start():
        print(f"VISCA UDP 0.0.0.0:{args.port}")
        print("In the controller cameras.json set the camera ip to 127.0.0.1.")
    else:
        print(f"VISCA port {args.port} is busy. The pictures still run; control will not.")

    if not args.no_rtsp:
        rtsp.start()

    clock = pygame.time.Clock()
    remaining = args.frames
    try:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return 0
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    return 0

            dt = min(clock.tick(30) / 1000.0, 0.1)
            scene.update(dt)
            distance = scene.focus_distance(PTZ_EYE, ptz.forward())
            ptz.update(dt, distance)
            renderer.time += dt
            renderer.render(scene, ptz.snapshot(), pygame.display.get_window_size())
            if rtsp.wants_frame("1"):
                rtsp.submit("1", renderer.read_wide())
            if rtsp.wants_frame("2"):
                rtsp.submit("2", renderer.read_ptz())
            pygame.display.flip()

            if args.frames:
                remaining -= 1
                if remaining <= 0:
                    if args.screenshot:
                        renderer.save_preview(args.screenshot)
                    return 0
    finally:
        rtsp.close()
        visca.close()
        pygame.quit()


if __name__ == "__main__":
    raise SystemExit(main())
