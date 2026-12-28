"""
ankab_signal.py — Signal processing and multi-cue victim detection.
Implements Section 3.6 (Equation 13, Listings 4–5, Sections 3.6.3–3.6.5) of Ankab_Final_Report:
  - 12-bit encoder quantization (0.088 deg resolution)
  - 7-point sliding median filter for LiDAR dust-spike removal
  - Moving-average FIR low-pass filter for IMU gait-sway removal
  - Frequency-domain DFT band-pass filter (300–3400 Hz) for microphone voice/knock detection
  - Thermal 3x3 median filter + human-skin temperature detector
  - Multi-cue victim fusion (>= 2 of 3 cues: RGB + Thermal + Acoustic)
  - Lossy JPEG (DCT) image compression for low-bandwidth rescue telemetry
"""

from collections import deque
import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None


# 12-bit encoder quantization over 360 deg (Equation 13: Q = 0.088 deg)
ENCODER_BITS = 12
ENCODER_Q_RAD = (2.0 * np.pi) / ((1 << ENCODER_BITS) - 1)


def quantize_encoder(angle_rad):
    """Quantize a joint angle to 12-bit resolution (0.088 deg per step, Eq. 13)."""
    return float(np.round(angle_rad / ENCODER_Q_RAD) * ENCODER_Q_RAD)


def median_filter(x, k=7):
    """Listing 4 (Section 3.6.3): Sliding median filter of odd window k for LiDAR scans.
    Removes isolated dust/smoke short-range spikes without blurring wall corners.
    """
    arr = np.asarray(x, dtype=float)
    if arr.size == 0 or k <= 1:
        return arr.copy()
    pad = k // 2
    # Circular padding works best for 360-degree LiDAR wrap-around
    xp = np.pad(arr, pad, mode="wrap")
    return np.array([np.median(xp[i : i + k]) for i in range(len(arr))], dtype=float)


def median_filter_2d_3x3(img):
    """3x3 median filter for FLIR Lepton thermal frames (Table 7)."""
    arr = np.asarray(img, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] < 3:
        return arr.copy()
    if cv2 is not None:
        return cv2.medianBlur(arr.astype(np.float32), 3).astype(float)
    padded = np.pad(arr, 1, mode="edge")
    stack = np.stack([
        padded[dy : dy + arr.shape[0], dx : dx + arr.shape[1]]
        for dy in range(3)
        for dx in range(3)
    ], axis=0)
    return np.median(stack, axis=0)


def moving_average(x, k):
    """Listing 5 (Section 3.6.3): Causal FIR low-pass filter h[n] = 1/k."""
    arr = np.asarray(x, dtype=float)
    if arr.size == 0 or k <= 1:
        return arr.copy()
    h = np.ones(k, dtype=float) / float(k)
    return np.convolve(arr, h)[: len(arr)]


class StreamingFIRLowPass:
    """Real-time moving-average FIR filter for IMU roll/pitch gait-sway rejection.
    Choosing k equal to one gait period places a spectral zero at the step frequency (Section 3.6.3).
    """

    def __init__(self, window_size=31):
        self.window_size = max(1, int(window_size))
        self._buf = deque(maxlen=self.window_size)

    def update(self, value):
        self._buf.append(float(value))
        return float(sum(self._buf) / len(self._buf))


def bandpass_dft(signal, fs=16000.0, low_hz=300.0, high_hz=3400.0):
    """Section 3.6.3: Frequency-domain DFT band-pass filter (300–3400 Hz) for microphones.
    Removes 60 Hz motor hum and high-frequency hiss, retaining human voice / knock band.
    """
    x = np.asarray(signal, dtype=float)
    n = len(x)
    if n == 0:
        return x.copy()
    X = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mask = (freqs >= low_hz) & (freqs <= high_hz)
    X_filtered = np.where(mask, X, 0.0)
    return np.fft.irfft(X_filtered, n=n)


def detect_voice_energy(signal, fs=16000.0, energy_threshold=0.035):
    """Filter microphone frame with 300–3400 Hz DFT band-pass and check voice-band RMS energy."""
    clean = bandpass_dft(signal, fs=fs, low_hz=300.0, high_hz=3400.0)
    rms = float(np.sqrt(np.mean(clean**2))) if clean.size else 0.0
    return rms > energy_threshold, rms


def synthesize_acoustic_frame(victim_distance, fs=16000.0, duration=0.032, rng=None):
    """Simulate a 32 ms microphone frame containing 60 Hz servo hum + wideband hiss,
    plus a 900 Hz human voice / knocking cue if a victim is within acoustic range (< 4.5 m).
    """
    if rng is None:
        rng = np.random.default_rng()
    n = int(fs * duration)
    t = np.arange(n) / fs
    # 60 Hz motor hum + high-frequency hiss (from Section 3.6.3)
    noise = 0.25 * np.sin(2.0 * np.pi * 60.0 * t) + rng.normal(0.0, 0.03, size=n)
    if victim_distance is not None and victim_distance < 4.5:
        atten = max(0.0, 1.0 - victim_distance / 4.5)
        voice = (0.18 * atten) * (
            np.sin(2.0 * np.pi * 850.0 * t) + 0.5 * np.sin(2.0 * np.pi * 1650.0 * t)
        )
        return noise + voice
    return noise


def _get_primary_rgb(obj):
    """Safely read the first (r, g, b) recognition color from a Webots CameraRecognitionObject.
    In Webots Python bindings, getColors() returns a ctypes LP_c_double (no len()),
    with count given by getNumberOfColors().
    """
    n_colors = obj.getNumberOfColors() if hasattr(obj, "getNumberOfColors") else 1
    if n_colors < 1:
        return None
    colors = obj.getColors()
    if colors is None:
        return None
    return float(colors[0]), float(colors[1]), float(colors[2])


def fuse_victim_cues(rgb_objects, thermal_objects, rng=None):
    """Section 3.6.4 Multi-cue victim detection:
    A victim is reported ONLY when at least TWO of the three cues
    {RGB person visual, Thermal human-skin heat, Acoustic voice/knock} agree in direction.
    Rejects thermal-only false alarms like Hot_Pipe_FalseAlarm!

    Returns
    -------
    tuple[list[dict], list[dict]]
        Confirmed victim detections and rejected thermal-only false alarms.
    """
    confirmed = []
    # Index thermal detections by object id/model name
    thermal_by_id = {}
    for obj in thermal_objects:
        oid = obj.getId()
        pos = obj.getPosition()  # Webots camera frame: +X forward, +Y left, +Z up
        rng_m = float(np.hypot(pos[0], pos[1]))
        bearing = float(np.arctan2(pos[1], pos[0]))
        rgb = _get_primary_rgb(obj)
        # Human vest/skin recognition color [1.0, 0.25, 0.05] OR hot pipe [0.90, 0.10, 0.80]
        is_warm = (rgb is not None and rgb[0] > 0.80 and rgb[1] < 0.35)
        if is_warm:
            thermal_by_id[oid] = {
                "model": obj.getModel() or f"obj_{oid}",
                "range": rng_m,
                "bearing": bearing,
                "colors": rgb,
            }

    seen_ids = set()
    for obj in rgb_objects:
        oid = obj.getId()
        rgb = _get_primary_rgb(obj)
        # RGB victim cue: matches SarVictim vest color [1.0, 0.25, 0.05] (not hot pipe blue/magenta channel)
        is_rgb_victim = (
            rgb is not None
            and rgb[0] > 0.85
            and 0.15 < rgb[1] < 0.40
            and rgb[2] < 0.15
        )
        if not is_rgb_victim:
            continue

        pos = obj.getPosition()
        rng_m = float(np.hypot(pos[0], pos[1]))
        bearing = float(np.arctan2(pos[1], pos[0]))
        cues = ["RGB"]
        seen_ids.add(oid)

        # Check thermal agreement (within 15 deg bearing)
        if oid in thermal_by_id:
            if abs(thermal_by_id[oid]["bearing"] - bearing) < np.radians(15.0):
                cues.append("Thermal")

        # Check acoustic cue via DFT 300–3400 Hz band-pass filter
        mic_frame = synthesize_acoustic_frame(rng_m, rng=rng)
        heard, rms = detect_voice_energy(mic_frame)
        if heard:
            cues.append("Acoustic")

        if len(cues) >= 2:
            confirmed.append({
                "id": oid,
                "range": rng_m,
                "bearing": bearing,
                "cues": cues,
                "confidence": len(cues) / 3.0,
                "voice_rms": rms,
            })

    # Log any thermal-only false alarms (e.g., Hot_Pipe_FalseAlarm) that fail >=2-of-3 fusion
    rejected_thermal = [
        info for oid, info in thermal_by_id.items() if oid not in seen_ids
    ]
    return confirmed, rejected_thermal


def compress_rgb_jpeg(raw_bgra, width, height, out_path=None, quality=75):
    """Section 3.6.5: Lossy JPEG (DCT) compression of RGB camera snapshot for radio telemetry."""
    if raw_bgra is None or cv2 is None:
        return None
    img = np.frombuffer(raw_bgra, dtype=np.uint8).reshape((height, width, 4))
    bgr = img[:, :, :3]
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return None
    if out_path is not None:
        with open(out_path, "wb") as f:
            f.write(buf.tobytes())
    return buf.tobytes()
