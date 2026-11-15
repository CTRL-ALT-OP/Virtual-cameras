"""Raw VISCA-over-UDP, the dialect the PTZOptics controller sends on port 1259.

The controller's run() treats 90 41 FF as accepted and polls with an empty
datagram until it sees 90 51 FF. A move onto a position (absolute, relative,
home, preset recall) is accepted at once and completed only once the head has
arrived. A command that finishes in place, including a continuous drive, is
already done, so that reply is the completion.

An inquiry (81 09 ..., or the controller's 91 09 7E 7E 03 enlargement read)
is answered at once with the state packet its parser reads.
"""

from __future__ import annotations

import logging
import socket
import threading
from collections.abc import Callable

from ptz import Inquiry, PtzState

log = logging.getLogger("visca")

ACK = bytes.fromhex("9041ff")
COMPLETED = bytes.fromhex("9051ff")

_WB = {
    0x00: (1.0, 1.0, 1.0),
    0x01: (1.06, 0.98, 0.90),
    0x02: (0.92, 0.98, 1.06),
    0x03: (1.0, 1.0, 1.0),
    0x05: (1.02, 1.0, 0.98),
    0x20: (1.0, 1.0, 1.0),
}


def _signed16(value: int) -> int:
    value &= 0xFFFF
    return value - 0x10000 if value >= 0x8000 else value


def _nibbles(data: bytes, start: int, count: int) -> int:
    value = 0
    for index in range(count):
        value = (value << 4) | (data[start + index] & 0x0F)
    return value


def _nibble_bytes(value: int) -> bytes:
    value &= 0xFFFF
    return bytes(
        (
            (value >> 12) & 0x0F,
            (value >> 8) & 0x0F,
            (value >> 4) & 0x0F,
            value & 0x0F,
        )
    )


def _status(value: int) -> bytes:
    """90 50 vv FF. Focus mode, white balance, color temperature, and the on/off flags."""
    return bytes((0x90, 0x50, value & 0xFF, 0xFF))


def _on_off(on: bool) -> bytes:
    return _status(0x02 if on else 0x03)


def _byte_nibbles(value: int) -> bytes:
    value &= 0xFF
    return bytes(((value >> 4) & 0x0F, value & 0x0F))


def _wide_byte(value: int) -> bytes:
    """90 50 00 00 0p 0q FF. Brightness, contrast, and the gain inquiries."""
    return bytes((0x90, 0x50, 0x00, 0x00)) + _byte_nibbles(value) + bytes((0xFF,))


def _low_nibble(value: int) -> bytes:
    """90 50 00 00 00 0p FF."""
    return bytes((0x90, 0x50, 0x00, 0x00, 0x00, value & 0x0F, 0xFF))


def _short_pair(value: int) -> bytes:
    """90 50 0p 0q FF. Shutter, iris, and bright position."""
    return bytes((0x90, 0x50)) + _byte_nibbles(value) + bytes((0xFF,))


def _position(value: int) -> bytes:
    return bytes((0x90, 0x50)) + _nibble_bytes(value) + bytes((0xFF,))


def _flip_code(state: Inquiry) -> int:
    return (1 if state.flip_h else 0) | (2 if state.flip_v else 0)


def _lens_block(state: Inquiry) -> bytes:
    focus_bit = 0x01 if state.focus_auto else 0x00
    return (
        bytes((0x90, 0x50))
        + _nibble_bytes(state.zoom)
        + bytes((0x00, 0x00))
        + _nibble_bytes(state.focus)
        + bytes((0x00, focus_bit, 0x00, 0xFF))
    )


def _camera_block(state: Inquiry) -> bytes:
    # r is one nibble, so color-temp mode 0x20 is reported by the wb inquiry instead.
    flags = 0x04 if state.backlight else 0x00
    return bytes(
        (
            0x90,
            0x50,
            0x00,
            0x00,
            0x00,
            0x00,
            state.wb_mode & 0x0F,
            0x00,
            0x00,
            flags,
            0x00,
            0x00,
            0x00,
            0x00,
            0x00,
            0xFF,
        )
    )


def _other_block(state: Inquiry) -> bytes:
    power = 0x01 if state.power else 0x00
    reverse = 0x04 if state.flip_h else 0x00
    return bytes((0x90, 0x50, power, reverse, 0x00, 0x00)) + bytes(9) + bytes((0xFF,))


def _enlargement_block(state: Inquiry) -> bytes:
    return bytes(
        (
            0x90,
            0x50,
            0x00,
            0x00,
            0x00,
            0x00,
            0x00,
            0x00,
            0x00,
            0x02,
            0x01 if state.flip_v else 0x00,
            0x00,
            _flip_code(state),
            0x00,
            0x00,
            0xFF,
        )
    )


def _pan_tilt_reply(state: Inquiry) -> bytes:
    return bytes((0x90, 0x50)) + _nibble_bytes(state.pan) + _nibble_bytes(state.tilt) + bytes((0xFF,))


# Payloads of the controller's inq table, without the 8x 09 header and the FF tail.
_STATE_REPLIES: dict[bytes, Callable[[Inquiry], bytes]] = {
    bytes.fromhex("0447"): lambda state: _position(state.zoom),
    bytes.fromhex("0438"): lambda state: _on_off(state.focus_auto),
    bytes.fromhex("0448"): lambda state: _position(state.focus),
    bytes.fromhex("0435"): lambda state: _status(state.wb_mode),
    bytes.fromhex("0443"): lambda state: _wide_byte(0),
    bytes.fromhex("0444"): lambda state: _wide_byte(0),
    bytes.fromhex("0420"): lambda state: _status(state.color_temp),
    bytes.fromhex("0439"): lambda state: _status(0x00),
    bytes.fromhex("044a"): lambda state: _short_pair(0),
    bytes.fromhex("044b"): lambda state: _short_pair(0),
    bytes.fromhex("044d"): lambda state: _short_pair(0),
    bytes.fromhex("043e"): lambda state: _status(0x03),
    bytes.fromhex("044e"): lambda state: _wide_byte(0),
    bytes.fromhex("0433"): lambda state: _on_off(state.backlight),
    bytes.fromhex("0405"): lambda state: _status(0x02),
    bytes.fromhex("0442"): lambda state: _wide_byte(0),
    bytes.fromhex("0606"): lambda state: _status(0x03),
    bytes.fromhex("0463"): lambda state: _status(0x02),
    bytes.fromhex("0461"): lambda state: _on_off(state.flip_h),
    bytes.fromhex("0466"): lambda state: _on_off(state.flip_v),
    bytes.fromhex("0449"): lambda state: _low_nibble(0),
    bytes.fromhex("0612"): _pan_tilt_reply,
    bytes.fromhex("042c"): lambda state: _status(0x00),
    bytes.fromhex("0458"): lambda state: _status(0x02),
    bytes.fromhex("04a1"): lambda state: _wide_byte(state.brightness),
    bytes.fromhex("04a2"): lambda state: _wide_byte(state.contrast),
    bytes.fromhex("04a4"): lambda state: _status(_flip_code(state)),
    bytes.fromhex("044f"): lambda state: _low_nibble(0),
    bytes.fromhex("04a9"): lambda state: _status(0x01),
    bytes.fromhex("7e7e00"): _lens_block,
    bytes.fromhex("7e7e01"): _camera_block,
    bytes.fromhex("7e7e02"): _other_block,
    bytes.fromhex("7e7e03"): _enlargement_block,
}


class ViscaCodec:
    def __init__(self, ptz: PtzState) -> None:
        self.ptz = ptz
        self._unknown: set[bytes] = set()

    def handle(self, data: bytes) -> bytes:
        if not data:
            return self._settle_reply()
        if len(data) < 3 or data[-1] != 0xFF:
            return self._unknown_complete(data)
        # 0x81 is a normal command address. 0x91 is the controller's enlargement inquiry.
        if data[1] == 0x09 and (data[0] & 0xF0) in (0x80, 0x90):
            return self._inquiry(data)
        if data[0] & 0xF0 != 0x80 or data[1] != 0x01:
            return self._unknown_complete(data)
        self._command(data)
        return self._settle_reply()

    def _settle_reply(self) -> bytes:
        if self.ptz.motion_active():
            return ACK
        return COMPLETED

    def _unknown_complete(self, data: bytes) -> bytes:
        if data not in self._unknown:
            self._unknown.add(data)
            log.info("VISCA command had no picture change: %s", data.hex())
        return self._settle_reply()

    def _command(self, data: bytes) -> None:
        kind = data[2] if len(data) > 2 else 0
        if kind == 0x06:
            self._pan_tilt(data)
        elif kind == 0x04:
            self._camera(data)
        else:
            self._unknown_complete(data)

    def _pan_tilt(self, data: bytes) -> None:
        if len(data) < 5:
            return
        op = data[3]
        if op == 0x01 and len(data) == 6:
            self.ptz.set_recall_speed(data[4])
            return
        if op == 0x01 and len(data) >= 9:
            pan_dir = data[6]
            tilt_dir = data[7]
            if pan_dir == 0x03 and tilt_dir == 0x03:
                self.ptz.pan_stop()
                return
            pan_sign = {0x01: -1, 0x02: 1}.get(pan_dir, 0)
            tilt_sign = {0x01: 1, 0x02: -1}.get(tilt_dir, 0)
            self.ptz.pan_drive(pan_sign, tilt_sign, data[4], data[5])
            return
        if op in (0x02, 0x03) and len(data) >= 15:
            pan = _signed16(_nibbles(data, 6, 4))
            tilt = _signed16(_nibbles(data, 10, 4))
            if op == 0x03:
                cur_pan, cur_tilt = self.ptz.inquiry_pan_tilt()
                pan += cur_pan
                tilt += cur_tilt
            self.ptz.goto_abs(pan, tilt, data[4], data[5])
            return
        if op == 0x04:
            self.ptz.goto_home(zoom=False)
            return
        if op == 0x05:
            self.ptz.goto_home(zoom=True)
            return
        self._unknown_complete(data)

    def _camera(self, data: bytes) -> None:
        if len(data) < 5:
            self._unknown_complete(data)
            return
        op = data[3]
        if op == 0x00:
            if data[4] == 0x02:
                self.ptz.set_power(True)
            elif data[4] == 0x03:
                self.ptz.set_power(False)
            return
        if op == 0x07:
            self._zoom(data[4])
            return
        if op == 0x47 and len(data) >= 9:
            # This controller packs zoom direct as 8 hex digits, four raw bytes.
            self.ptz.zoom_direct(int.from_bytes(data[4:8], "big"))
            return
        if op == 0x08:
            self._focus(data[4])
            return
        if op == 0x48 and len(data) >= 9:
            self.ptz.focus_direct(_nibbles(data, 4, 4))
            return
        if op == 0x38:
            if data[4] == 0x02:
                self.ptz.set_focus_auto(True)
            elif data[4] == 0x03:
                self.ptz.set_focus_auto(False)
            elif data[4] == 0x10:
                self.ptz.set_focus_auto(None)
            return
        if op == 0x3F and len(data) >= 7:
            self._preset(data[4], data[5])
            return
        if op == 0xA4 and len(data) >= 6:
            mode = data[4]
            self.ptz.set_flip(horizontal=mode in (1, 3), vertical=mode in (2, 3))
            return
        if op == 0x61:
            self.ptz.set_flip(horizontal=data[4] == 0x02)
            return
        if op == 0x66:
            self.ptz.set_flip(vertical=data[4] == 0x02)
            return
        if op == 0xA1 and len(data) >= 9:
            self.ptz.set_image(brightness=_nibbles(data, 6, 2))
            return
        if op == 0xA2 and len(data) >= 9:
            self.ptz.set_image(contrast=_nibbles(data, 6, 2))
            return
        if op == 0x4C and len(data) >= 9:
            self.ptz.set_image(gain=_nibbles(data, 6, 2))
            return
        if op == 0x0D and data[4] in (0x02, 0x03):
            self.ptz.bump_image("brightness", 8 if data[4] == 0x02 else -8)
            return
        if op == 0x0C and data[4] in (0x02, 0x03):
            self.ptz.bump_image("gain", 8 if data[4] == 0x02 else -8)
            return
        if op == 0x33 and data[4] in (0x02, 0x03):
            self.ptz.set_backlight(data[4] == 0x02)
            return
        if op == 0x35 and data[4] in _WB:
            self.ptz.set_wb(_WB[data[4]], data[4])
            return
        if op == 0x20:
            # Direct color temperature is 7 bytes. Up/down/reset are 6, and a
            # direct value whose high nibble is 2 would otherwise look like "up".
            if len(data) >= 7:
                self.ptz.set_color_temp(_nibbles(data, 4, 2))
            elif data[4] == 0x02:
                self.ptz.bump_color_temp(1)
            elif data[4] == 0x03:
                self.ptz.bump_color_temp(-1)
            elif data[4] == 0x00:
                self.ptz.set_color_temp(28)
            return
        self._unknown_complete(data)

    def _zoom(self, byte: int) -> None:
        if byte == 0x00:
            self.ptz.zoom_drive(0, 0)
        elif byte == 0x02 or 0x20 <= byte <= 0x27:
            speed = 2 if byte == 0x02 else byte & 0x0F
            self.ptz.zoom_drive(1, max(speed, 1))
        elif byte == 0x03 or 0x30 <= byte <= 0x37:
            speed = 2 if byte == 0x03 else byte & 0x0F
            self.ptz.zoom_drive(-1, max(speed, 1))

    def _focus(self, byte: int) -> None:
        if byte == 0x00:
            self.ptz.focus_stop()
        elif byte == 0x02 or 0x20 <= byte <= 0x27:
            speed = 2 if byte == 0x02 else byte & 0x0F
            self.ptz.focus_drive(1, max(speed, 1))
        elif byte == 0x03 or 0x30 <= byte <= 0x37:
            speed = 2 if byte == 0x03 else byte & 0x0F
            self.ptz.focus_drive(-1, max(speed, 1))

    def _preset(self, action: int, number: int) -> None:
        if action == 0x00:
            self.ptz.preset_reset(number)
        elif action == 0x01:
            self.ptz.preset_set(number)
        elif action == 0x02:
            self.ptz.preset_recall(number)

    def _inquiry(self, data: bytes) -> bytes:
        reply = _STATE_REPLIES.get(data[2:-1])
        if reply is None:
            return bytes.fromhex("905002ff")
        return reply(self.ptz.inquiry())


class ViscaServer:
    def __init__(self, ptz: PtzState, host: str = "0.0.0.0", port: int = 1259) -> None:
        self.codec = ViscaCodec(ptz)
        self.host = host
        self.port = port
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._running = False

    def start(self) -> bool:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.bind((self.host, self.port))
        except OSError as exc:
            log.error("VISCA UDP %s:%s is not available: %s", self.host, self.port, exc)
            sock.close()
            return False
        sock.settimeout(0.4)
        self._sock = sock
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="visca", daemon=True)
        self._thread.start()
        log.info("VISCA listening on udp://%s:%s", self.host, self.port)
        return True

    def close(self) -> None:
        self._running = False
        sock = self._sock
        self._sock = None
        if sock is not None:
            sock.close()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def _loop(self) -> None:
        sock = self._sock
        if sock is None:
            return
        while self._running:
            try:
                data, addr = sock.recvfrom(512)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                reply = self.codec.handle(data)
                sock.sendto(reply, addr)
            except OSError:
                break
