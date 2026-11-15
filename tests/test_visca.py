"""VISCA packets in the shape the PTZOptics controller actually sends."""

from __future__ import annotations

import socket
import sys
from pathlib import Path

import pytest

from ptz import PAN_LIMIT_UNITS, PtzState, aim_direction
from visca_server import ACK, COMPLETED, ViscaCodec, ViscaServer

CONTROLLER = Path(r"C:\Code\Repos\Camera-controller")


def _builder():
    if not (CONTROLLER / "visca.py").is_file():
        pytest.skip("Camera-controller is not beside this project")
    sys.path.insert(0, str(CONTROLLER))
    from visca import ViscaCommandBuilder

    return ViscaCommandBuilder("ptzoptics")


def _parser():
    sys.path.insert(0, str(CONTROLLER))
    from visca import ViscaParser

    return ViscaParser("ptzoptics")


def _packet(builder, name, *args):
    return bytes.fromhex(builder.build_command(name, *args))


def _decode_signed(packet: bytes, start: int) -> int:
    value = 0
    for offset in range(4):
        value = (value << 4) | packet[start + offset]
    if value >= 0x8000:
        value -= 0x10000
    return value


def test_empty_and_unknown_commands_complete():
    codec = ViscaCodec(PtzState())
    assert codec.handle(b"") == COMPLETED
    assert codec.handle(bytes.fromhex("81aabbccff")) == COMPLETED


def test_focus_mode_inquiry_matches_controller_startup():
    builder = _builder()
    parser = _parser()
    ptz = PtzState()
    codec = ViscaCodec(ptz)
    reply = codec.handle(bytes.fromhex(builder.commands["inq"]["focus_mode"]))
    assert reply == bytes.fromhex("905002ff")
    assert parser.interpret_inquire(reply.hex()) == ["02"]

    codec.handle(_packet(builder, "focus_mode_manual"))
    reply = codec.handle(bytes.fromhex(builder.commands["inq"]["focus_mode"]))
    assert reply == bytes.fromhex("905003ff")
    assert parser.interpret_inquire(reply.hex()) == ["03"]
    assert ptz.inquiry_focus_auto() is False


def test_pan_drive_then_stop():
    builder = _builder()
    ptz = PtzState()
    codec = ViscaCodec(ptz)
    assert codec.handle(_packet(builder, "pan_left", 7, 7)) == COMPLETED
    ptz.update(0.5)
    assert ptz.pan_units < -100
    stopped = ptz.pan_units
    codec.handle(_packet(builder, "pan_stop", 0, 0))
    ptz.update(0.5)
    assert ptz.pan_units == pytest.approx(stopped)


def test_speed_above_24_is_capped():
    ptz = PtzState()
    ptz.pan_drive(1, 0, 255, 0)
    fast = ptz.pan_rate
    ptz.pan_drive(1, 0, 24, 0)
    assert fast == ptz.pan_rate
    ptz.update(30)
    assert ptz.pan_units == pytest.approx(PAN_LIMIT_UNITS)


def test_absolute_pan_tilt_round_trip():
    builder = _builder()
    parser = _parser()
    ptz = PtzState()
    codec = ViscaCodec(ptz)
    codec.handle(_packet(builder, "pan_direct_abs", 24, 24, 1000, 400))
    ptz.update(3.0)
    pan, tilt = ptz.inquiry_pan_tilt()
    assert pan == 1000
    assert tilt == 400
    reply = codec.handle(bytes.fromhex(builder.commands["inq"]["pan_tilt_pos"]))
    assert _decode_signed(reply, 2) == 1000
    assert _decode_signed(reply, 6) == 400
    parsed = parser.interpret_inquire(reply.hex())
    assert parsed[0] == "00030e08"
    assert parsed[1] == "00010900"


def test_relative_pan():
    builder = _builder()
    ptz = PtzState()
    codec = ViscaCodec(ptz)
    codec.handle(_packet(builder, "pan_direct_abs", 24, 24, 200, 0))
    ptz.update(2.0)
    codec.handle(_packet(builder, "pan_direct_rel", 24, 24, 150, 50))
    ptz.update(2.0)
    pan, tilt = ptz.inquiry_pan_tilt()
    assert pan == 350
    assert tilt == 50


def test_zoom_direct_and_inquiry_scale():
    builder = _builder()
    ptz = PtzState()
    codec = ViscaCodec(ptz)
    codec.handle(_packet(builder, "zoom_direct", 4096))
    assert ptz.zoom == 4096
    reply = codec.handle(bytes.fromhex(builder.commands["inq"]["zoom_pos"]))
    assert len(reply) == 7
    assert reply[0:2] == bytes.fromhex("9050")
    assert reply[-1] == 0xFF

    codec.handle(_packet(builder, "zoom_tele_std"))
    ptz.update(0.4)
    assert ptz.zoom > 4096
    held = ptz.zoom
    codec.handle(_packet(builder, "zoom_stop"))
    ptz.update(0.4)
    assert ptz.zoom == held


def test_focus_direct_from_controller_builder():
    builder = _builder()
    ptz = PtzState()
    codec = ViscaCodec(ptz)
    codec.handle(_packet(builder, "focus_direct", 850))
    assert ptz.focus == 850
    assert ptz.inquiry_focus_auto() is False
    reply = codec.handle(bytes.fromhex(builder.commands["inq"]["focus_pos"]))
    assert _decode_signed(reply, 2) == 850


def test_preset_recall_returns_to_stored_pose():
    builder = _builder()
    ptz = PtzState()
    codec = ViscaCodec(ptz)
    codec.handle(_packet(builder, "pan_direct_abs", 24, 24, 800, 120))
    codec.handle(_packet(builder, "zoom_direct", 20000))
    ptz.update(2.0)
    codec.handle(_packet(builder, "preset_set", 4))
    codec.handle(_packet(builder, "pan_direct_abs", 24, 24, 0, 0))
    codec.handle(_packet(builder, "zoom_direct", 0))
    ptz.update(2.0)
    assert ptz.inquiry_pan_tilt() == (0, 0)
    codec.handle(_packet(builder, "preset_recall", 4))
    ptz.update(3.0)
    assert ptz.inquiry_pan_tilt() == (800, 120)
    assert ptz.zoom == 20000


def test_power_and_flip():
    builder = _builder()
    ptz = PtzState()
    codec = ViscaCodec(ptz)
    codec.handle(_packet(builder, "power_off"))
    assert ptz.inquiry_power() is False
    reply = codec.handle(bytes.fromhex(builder.commands["inq"]["other_block"]))
    assert reply[2] == 0x00
    assert len(reply) == 16
    codec.handle(_packet(builder, "power_on"))
    assert ptz.inquiry_power() is True
    codec.handle(_packet(builder, "flip_h"))
    view = ptz.snapshot()
    assert view.flip_h is True
    assert view.flip_v is False
    assert view.power is True


def test_position_move_completes_only_after_arrival():
    ptz = PtzState()
    codec = ViscaCodec(ptz)
    # Absolute pan to 1000 at speed 24. Tilt stays at 0.
    packet = bytes.fromhex("81010602181800030e0800000000ff")
    assert codec.handle(packet) == ACK
    assert ptz.inquiry_pan_tilt() == (0, 0)
    assert codec.handle(b"") == ACK
    ptz.update(0.05)
    assert ptz.inquiry_pan_tilt() != (1000, 0)
    assert codec.handle(b"") == ACK
    ptz.update(3.0)
    assert ptz.inquiry_pan_tilt() == (1000, 0)
    assert codec.handle(b"") == COMPLETED
    assert codec.handle(packet) == COMPLETED


def test_home_and_preset_complete_only_after_arrival():
    ptz = PtzState()
    codec = ViscaCodec(ptz)
    away = bytes.fromhex("81010602181800030e0800000000ff")
    assert codec.handle(away) == ACK
    ptz.update(3.0)
    assert codec.handle(b"") == COMPLETED
    assert codec.handle(bytes.fromhex("8101044700004e20ff")) == COMPLETED
    assert ptz.zoom == 20000
    assert codec.handle(bytes.fromhex("8101043f0104ff")) == COMPLETED

    assert codec.handle(bytes.fromhex("81010604ff")) == ACK
    ptz.update(0.05)
    assert ptz.inquiry_pan_tilt() != (0, 0)
    assert codec.handle(b"") == ACK
    ptz.update(3.0)
    assert ptz.inquiry_pan_tilt() == (0, 0)
    assert codec.handle(b"") == COMPLETED

    assert codec.handle(bytes.fromhex("8101043f0204ff")) == ACK
    ptz.update(0.05)
    assert ptz.inquiry_pan_tilt() != (1000, 0)
    assert codec.handle(b"") == ACK
    ptz.update(3.0)
    assert codec.handle(b"") == COMPLETED
    assert ptz.inquiry_pan_tilt() == (1000, 0)
    assert ptz.zoom == 20000


def test_stop_and_continuous_drive_complete_immediately():
    ptz = PtzState()
    codec = ViscaCodec(ptz)
    assert codec.handle(bytes.fromhex("81010602181800030e0800000000ff")) == ACK
    assert codec.handle(bytes.fromhex("8101060100000303ff")) == COMPLETED
    assert ptz.motion_active() is False
    assert codec.handle(b"") == COMPLETED
    assert codec.handle(bytes.fromhex("8101060107070103ff")) == COMPLETED
    assert codec.handle(bytes.fromhex("8101040702ff")) == COMPLETED
    ptz.update(0.2)
    assert ptz.pan_units < 0
    assert ptz.zoom > 0


def test_udp_server_answers_like_the_controller_socket():
    ptz = PtzState()
    server = ViscaServer(ptz, host="127.0.0.1", port=18765)
    assert server.start()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(1.0)
    try:
        sock.connect(("127.0.0.1", 18765))
        sock.send(bytes.fromhex("81090438ff"))
        assert sock.recv(256) == bytes.fromhex("905002ff")
        sock.send(b"")
        assert sock.recv(256) == bytes.fromhex("9051ff")
        sock.send(bytes.fromhex("81010602181800030e0800000000ff"))
        assert sock.recv(256) == ACK
        ptz.update(0.05)
        sock.send(b"")
        assert sock.recv(256) == ACK
        ptz.update(3.0)
        sock.send(b"")
        assert sock.recv(256) == COMPLETED
        assert ptz.inquiry_pan_tilt() == (1000, 0)
    finally:
        sock.close()
        server.close()


def test_state_inquiries_match_the_controller_parser():
    builder = _builder()
    parser = _parser()
    ptz = PtzState()
    codec = ViscaCodec(ptz)

    def ask(name):
        reply = codec.handle(bytes.fromhex(builder.commands["inq"][name]))
        assert reply not in (ACK, COMPLETED)
        assert reply[0:2] == bytes.fromhex("9050") and reply[-1] == 0xFF
        parsed = parser.interpret_inquire(reply.hex())
        assert isinstance(parsed, list) and parsed, (name, reply.hex())
        return reply, parsed

    for name, command in builder.commands["inq"].items():
        if not command:
            continue
        ask(name)

    codec.handle(_packet(builder, "focus_mode_manual"))
    assert ask("focus_mode")[1] == ["03"]

    codec.handle(_packet(builder, "brightness_direct", 0xAB))
    reply, parsed = ask("brightness")
    assert reply == bytes.fromhex("905000000a0bff")
    assert parsed == ["0a0b"]

    codec.handle(_packet(builder, "contrast_direct", 0x10))
    assert ask("contrast") == (bytes.fromhex("905000000100ff"), ["0100"])

    codec.handle(_packet(builder, "color_temp_direct", 40))
    assert ask("color_temp")[1] == ["28"]
    assert ask("wb_mode")[1] == ["20"]

    codec.handle(_packet(builder, "wb_indoor"))
    assert ask("wb_mode")[1] == ["01"]
    _, camera = ask("camera_block")
    assert camera[2] == "1"

    codec.handle(_packet(builder, "backlight", 2))
    assert ask("backlight_mode")[1] == ["02"]
    _, camera = ask("camera_block")
    assert camera[5] == "4"

    codec.handle(_packet(builder, "flip_hv"))
    assert ask("flip")[1] == ["03"]
    codec.handle(_packet(builder, "lr_reverse_on"))
    assert ask("lr_reverse")[1] == ["02"]
    codec.handle(_packet(builder, "ud_reverse_on"))
    assert ask("picture_flip")[1] == ["02"]
    assert ask("other_block")[1][0] == "1"
    assert ask("other_block")[1][1] == "4"

    codec.handle(_packet(builder, "power_off"))
    assert ask("other_block")[1][0] == "0"

    reply = codec.handle(bytes.fromhex("91097e7e03ff"))
    assert len(reply) == 16 and reply[0:2] == bytes.fromhex("9050")

    codec.handle(_packet(builder, "power_on"))
    assert codec.handle(_packet(builder, "pan_direct_abs", 24, 24, 1000, 0)) == ACK
    reply, parsed = ask("pan_tilt_pos")
    assert len(parsed) == 2
    assert reply != ACK
    assert codec.handle(b"") == ACK
    _, lens = ask("lens_block")
    assert len(lens) == 3


def test_home_aim_frames_the_stage():
    home = aim_direction(0, 0)
    assert home[2] < -0.9
    assert home[1] < 0
    assert abs(float(home[0])) < 0.05
    right = aim_direction(25, 0)
    assert right[0] > 0.25
