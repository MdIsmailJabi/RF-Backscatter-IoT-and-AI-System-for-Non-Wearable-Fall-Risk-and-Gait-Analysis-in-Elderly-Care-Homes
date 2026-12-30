"""Multipath CSI simulator. h(f) = sum_i a_i * exp(-2j*pi*f*d_i/c)."""
import uuid, datetime as dt
import numpy as np

FS, NSUB, C = 50, 52, 3e8
F = 2.437e9 + (np.arange(NSUB) - 26) * 312.5e3
TX, RX = np.array([0.0, 2.0]), np.array([5.0, 2.0])
REFLECTORS = [(np.array([2.5, 0.0]), .35), (np.array([2.5, 4.0]), .3), (np.array([5.0, 0.5]), .2)]
EVENTS = {"walk": "normal_gait", "shuffle_walk": "fall_risk_gait", "unsteady_walk": "fall_risk_gait",
          "simulated_fall": "fall", "sit": "non_event", "sleep_still": "non_event"}

def path(a, p, b):
    return np.linalg.norm(p - a, axis=-1) + np.linalg.norm(b - p, axis=-1)

def trajectory(event, n, rng):
    t = np.arange(n) / FS
    p = np.tile(rng.uniform([1, .5], [4, 3.5]), (n, 1))
    ang = rng.uniform(0, 2 * np.pi)
    u = np.array([np.cos(ang), np.sin(ang)])
    wave = lambda f, a: a * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28))
    if event == "walk":
        s = rng.uniform(.8, 1.2) * t + wave(rng.uniform(1.5, 2), .05)
    elif event == "shuffle_walk":
        s = rng.uniform(.2, .4) * t + wave(rng.uniform(.8, 1.2), .015)
    elif event == "unsteady_walk":
        s = rng.uniform(.35, .6) * t + wave(rng.uniform(.5, .9), .12)
        p += np.outer(wave(rng.uniform(1, 1.6), .1), [-u[1], u[0]])
    elif event == "simulated_fall":
        x = np.clip((t - rng.uniform(.3, 1.6)) / rng.uniform(.6, .9), 0, 1)
        s = rng.uniform(.8, 1.3) * x**2
    else:
        s = wave(rng.uniform(.2, .3), .006)
    return p + np.outer(s, u)

def episode(event, seed, seconds=3, resident="R001", start=None):
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    start = start or dt.datetime(2026, 1, 1)
    static = np.exp(-2j * np.pi * F * path(TX, RX, RX) / C)
    for point, a in REFLECTORS:
        static = static + a * np.exp(-2j * np.pi * F * path(TX, point, RX) / C)
    d = path(TX, trajectory(event, n, rng), RX)
    h = static + rng.uniform(.2, .35) * np.exp(-2j * np.pi * np.outer(d, F) / C)
    h += .02 * (rng.standard_normal(h.shape) + 1j * rng.standard_normal(h.shape))  # AWGN
    h *= np.exp(1j * np.cumsum(rng.normal(0, .05, n)))[:, None]                     # CFO drift
    h *= np.exp(1j * np.outer(rng.normal(0, .02, n), np.arange(NSUB) - 26))        # SFO slope
    for i in range(1, n):
        if rng.random() < .02:                                                      # packet loss
            h[i] = h[i - 1]
    return [{"frame_id": str(uuid.uuid4()), "resident_id": resident, "room_id": "room-1",
             "timestamp": (start + dt.timedelta(seconds=i / FS)).isoformat(),
             "tx_id": "esp32-tx", "rx_id": "esp32-rx", "subcarriers": NSUB,
             "amplitude": np.abs(h[i]).tolist(), "phase": np.angle(h[i]).tolist(),
             "rssi_dbm": float(-47 + rng.normal()),
             "ground_truth": {"event": event, "confidence": 1.0}} for i in range(n)]

class SimulatedCsiSource:
    def frames(self, event, seed, **kw):
        return episode(event, seed, **kw)

class HardwareCsiSource:
    def frames(self, *args, **kw):
        raise NotImplementedError("Parse ESP32/Nexmon CSI into the same frame dicts here.")

def strip(frames):
    return [{k: v for k, v in f.items() if k != "ground_truth"} for f in frames]
