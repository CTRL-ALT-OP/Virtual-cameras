# Simulated conference-hall cameras

A wide broadcast camera and a PTZ camera look at the same hall. The PTZ is mounted 0.4 m directly above the wide camera. People shift in their seats, a speaker walks the stage, and the projector cycles through generated slides.

The PTZ speaks the raw VISCA-over-UDP dialect used by the PTZOptics controller in `C:\Code\Repos\Camera-controller` (UDP port 1259). Both pictures are published for OBS on one local RTSP server: the wide shot at `rtsp://127.0.0.1:8554/1` and the PTZ at `rtsp://127.0.0.1:8554/2`.

## Run

```
py -3 -m pip install -r requirements.txt
py -3 main.py
```

The window stacks the feeds: PTZ on top, wide shot below. Esc closes it.

In the controller's `cameras.json`, set the camera ip to `127.0.0.1` and leave the type as `ptzoptics`. Do not change that project.

```json
{ "cameras": [ { "ip": "127.0.0.1", "type": "ptzoptics" } ] }
```

## OBS

Install the two tools once:

```
winget install Gyan.FFmpeg
winget install bluenviron.mediamtx
```

Start the simulator and add an OBS Media Source for each URL it prints. The defaults are:

```
rtsp://127.0.0.1:8554/1
rtsp://127.0.0.1:8554/2
```

`/1` is the wide shot and `/2` is the PTZ. If 8554 is taken, both paths move together to the next free port and the app prints those URLs. Choose another starting port with `py -3 main.py --rtsp-port 8600`.

Each stream is H.264 over RTSP on localhost. MediaMTX is the server; ffmpeg only pushes frames into it. Encoding runs while that push is accepting frames. The preview window and VISCA control still run if either tool is missing.

## Tests

```
py -3 -m pytest
```
