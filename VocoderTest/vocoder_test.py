#!/usr/bin/env python3
"""
CIStream Vocoder Test
---------------------
Simulates cochlear implant hearing to validate audio preprocessing quality.

What it does:
  1. Loads (or generates) speech + noise, mixes at 0 dB SNR
  2. Applies the Wiener filter (matches the live app's DSPProcessor)
  3. Runs the pretrained Conv-TasNet DNN as a postfilter on the Wiener output
     (offline only — see SECTION 1b for why this can't run live yet)
  4. Runs all conditions through a 16-channel CI vocoder, 4 brand profiles
  5. Saves WAV files you can listen to and share
  6. Reports objective metrics (SNR, envelope correlation, STOI) per condition

Usage:
  python3 vocoder_test.py                          # generated test audio, with DNN
  python3 vocoder_test.py speech.wav noise.wav      # real audio files, with DNN
  python3 vocoder_test.py speech.wav noise.wav --no-dnn   # skip the DNN stage

The DNN stage needs torch + asteroid. If you see it get skipped, run instead with:
  tools/ml_export/venv/bin/python3 vocoder_test.py speech.wav noise.wav
"""

import numpy as np
from scipy import signal
from scipy.io import wavfile
import sys, os

SR = 44100

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1b — DNN POSTFILTER (Conv-TasNet, offline only)
#
# This runs the actual pretrained Conv-TasNet checkpoint (Keles 2022, the same
# model used in Schulz et al. 2026's CI SRT-benefit study). It is deliberately
# NOT part of the live Swift app: this checkpoint uses Global Layer Norm, which
# needs the statistics of a whole clip to normalise correctly, so it cannot run
# causally on a live 256-sample microphone buffer without retraining. Offline,
# on a complete recorded file, that constraint does not apply, so this is a
# legitimate way to preview what a causal, trained version of this idea could
# sound like — not a preview of the live app's real-time behaviour.
#
# Pipeline position: this runs on the WIENER FILTER'S OUTPUT, not raw noisy
# input, matching the hybrid architecture decided for the eventual live design
# (classical filter does the primary suppression; DNN only refines its output).
# ─────────────────────────────────────────────────────────────────────────────

_CONV_TASNET_SR = 16000
_conv_tasnet_model = None


def _load_conv_tasnet():
    """Lazily load and cache the pretrained Conv-TasNet checkpoint."""
    global _conv_tasnet_model
    if _conv_tasnet_model is not None:
        return _conv_tasnet_model
    try:
        import torch
        from asteroid.models import BaseModel
    except ImportError as e:
        raise RuntimeError(
            "Conv-TasNet DNN postfilter requires torch + asteroid. "
            "Run this script with: tools/ml_export/venv/bin/python3 vocoder_test.py ..."
        ) from e

    # The checkpoint predates torch 2.6's weights_only=True default; it is a
    # trusted source (the exact model cited in Schulz et al. 2026), so we
    # explicitly allow the legacy unpickling path for this one load.
    _orig_load = torch.load

    def _patched_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return _orig_load(*args, **kwargs)

    torch.load = _patched_load
    try:
        model = BaseModel.from_pretrained("cankeles/ConvTasNet_WHAMR_enhsingle_16k")
    finally:
        torch.load = _orig_load
    model.eval()
    _conv_tasnet_model = model
    return model


def conv_tasnet_denoise(audio: np.ndarray, sr: int = SR) -> np.ndarray:
    """
    Run audio through the pretrained Conv-TasNet enhancement model.
    Resamples sr -> 16 kHz (model's native rate) -> back to sr.

    Uses asteroid.separate.numpy_separate rather than calling the model
    directly: this checkpoint's raw forward-pass output is not naturally
    scaled to match its input (confirmed empirically — raw output RMS came
    back ~15000x louder than the input). Asteroid's own separate() wrapper
    applies a corrective rescale (`out *= in.abs().sum() / out.abs().sum()`,
    flagged in their source as a known FIXME) that a direct model() call
    skips. Using their wrapper avoids re-deriving that correction by hand.
    """
    # _load_conv_tasnet() raises a clear RuntimeError if torch/asteroid are
    # missing — must happen before any other torch-dependent import below.
    model = _load_conv_tasnet()
    from asteroid.separate import numpy_separate

    # Exact rational resampling: 44100 * (160/441) = 16000
    if sr != _CONV_TASNET_SR:
        g = np.gcd(sr, _CONV_TASNET_SR)
        up, down = _CONV_TASNET_SR // g, sr // g
        audio_16k = signal.resample_poly(audio.astype(np.float64), up, down)
    else:
        audio_16k = audio.astype(np.float64)

    # numpy_separate expects (channels, time); this checkpoint is mono (in_channels=1).
    out = numpy_separate(model, audio_16k.astype(np.float32)[None, :])
    out_16k = np.asarray(out).squeeze()

    if sr != _CONV_TASNET_SR:
        g = np.gcd(sr, _CONV_TASNET_SR)
        up, down = sr // g, _CONV_TASNET_SR // g
        out_sr = signal.resample_poly(out_16k, up, down)
    else:
        out_sr = out_16k

    # Length can drift by a sample or two through the resample round-trip.
    n = len(audio)
    if len(out_sr) < n:
        out_sr = np.pad(out_sr, (0, n - len(out_sr)))
    else:
        out_sr = out_sr[:n]

    return out_sr.astype(np.float32)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — AUDIO GENERATION
# Produces speech-like and noise-like signals without needing real recordings.
# The temporal envelope structure (slow amplitude modulations) is what matters
# for CI users — so even synthetic signals reveal the DSP effect.
# ─────────────────────────────────────────────────────────────────────────────

def generate_speech(duration=3.3, sr=SR, onset_ms=300) -> np.ndarray:
    """
    Voiced speech analogue: 300 ms silence then harmonic tone modulated at
    syllable rate (~4 Hz). The silent onset lets the Wiener filter estimate
    the noise floor before speech begins — matching real-world conditions
    (you enter a noisy room, then someone starts talking).
    """
    onset_samples = int(onset_ms * sr / 1000)
    speech_duration = duration - onset_ms / 1000
    n_speech = int(speech_duration * sr)
    t = np.linspace(0, speech_duration, n_speech, endpoint=False)

    # Harmonic stack (simulates vowel formants)
    voice = (np.sin(2 * np.pi * 150 * t) +
             0.6 * np.sin(2 * np.pi * 300 * t) +
             0.4 * np.sin(2 * np.pi * 500 * t) +
             0.3 * np.sin(2 * np.pi * 800 * t) +
             0.2 * np.sin(2 * np.pi * 1200 * t) +
             0.1 * np.sin(2 * np.pi * 2000 * t))

    # Syllable-rate amplitude modulation (4 Hz on-beats, silence between)
    syllable = np.clip(np.sin(2 * np.pi * 4 * t), 0, None) ** 0.5
    for start in np.arange(0.4, speech_duration, 0.7):
        mask = (t >= start) & (t < start + 0.12)
        syllable[mask] *= 0.05

    speech_part = _norm(voice * syllable, 0.70)
    # Prepend silence — noise only during onset, speech after
    return np.concatenate([
        np.zeros(onset_samples, dtype=np.float32), speech_part
    ])


def generate_cafeteria_noise(duration=3.3, sr=SR) -> np.ndarray:
    """
    Restaurant/cafeteria noise: pink noise + a competing talker.
    Pink noise is perceptually realistic background chatter.
    """
    n = int(duration * sr)
    t = np.linspace(0, duration, n, endpoint=False)

    # Pink noise via bilinear-transform approximation
    rng = np.random.default_rng(0)
    white = rng.standard_normal(n)
    b = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
    a = [1, -2.494956002, 2.017265875, -0.522189400]
    pink = signal.lfilter(b, a, white)

    # Interfering talker (different modulation frequency — 3 Hz)
    interferer = (np.sin(2 * np.pi * 220 * t) *
                  np.clip(np.sin(2 * np.pi * 3 * t + 1.2), 0, None) ** 0.5)

    noise = 0.7 * pink + 0.3 * interferer
    return _norm(noise, 0.75).astype(np.float32)


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Scale noise so speech+noise has the requested SNR, then sum."""
    speech_rms = _rms(speech)
    noise_rms  = _rms(noise)
    target_noise_rms = speech_rms / 10 ** (snr_db / 20)
    scaled_noise = noise * (target_noise_rms / (noise_rms + 1e-12))
    mixed = speech + scaled_noise
    return _norm(mixed, 0.90).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — DSP SIMULATION
# Approximates what CIStream's DSPProcessor will do in Phase 2.
# Real app will use this same logic on the audio thread, per buffer.
# ─────────────────────────────────────────────────────────────────────────────

def wiener_filter(noisy: np.ndarray, sr=SR,
                  noise_est_ms=200, strength=0.80) -> np.ndarray:
    """
    Spectral Wiener filter — matches the live app's DSPProcessor.swift frame by
    frame, not just in formula but in the frame geometry and (crucially) the
    recursive gain smoothing across frames.

    An earlier version of this function computed each frame's gain independently
    (via scipy's batched stft/istft), which is NOT what the app does. Without
    smoothing, per-bin noise estimates jitter frame to frame even over steady
    background noise, so gain flips between "pass" and "kill" on isolated bins —
    heard as musical noise / a choppy, warbly quality. DSPProcessor.swift avoids
    this by blending each frame's gain with the previous frame's (IIR, alpha=0.85)
    and using a higher floor (0.20, not 0.05) so bins are attenuated, not silenced.
    This version replicates both, using the same 1024-sample window / 256-sample
    hop (75% overlap, Hann, COLA-compliant) as the app.

    `strength` maps directly to the user's "suppression" slider in the app:
      0.0 = passthrough
      0.8 = moderate suppression (good default)
      1.0 = aggressive suppression (risks speech distortion)
    """
    n   = 1024
    hop = 256
    h   = n // 2
    smoothing = 0.85
    floor     = 0.20
    # ~200 ms of calibration, expressed in hops — matches DSPProcessor's
    # noiseTarget=35 at the same 256-sample hop and a 44.1 kHz stream.
    noise_target = max(1, round(sr * (noise_est_ms / 1000) / hop))

    window = signal.windows.hann(n, sym=False)

    x = noisy.astype(np.float64)
    padded  = np.concatenate([np.zeros(n), x, np.zeros(n)])
    out     = np.zeros(len(padded))
    in_buf  = np.zeros(n)
    out_ring = np.zeros(n)

    noise_pow    = np.full(h, 1e-10)
    noise_acc    = np.zeros(h)
    noise_frames = 0
    gain_smooth  = np.ones(h)

    n_hops = (len(padded) - n) // hop
    pos = 0
    for _ in range(n_hops):
        # Slide analysis window: drop oldest hop, append new hop.
        in_buf[:-hop] = in_buf[hop:]
        in_buf[-hop:] = padded[pos:pos + hop]
        pos += hop

        windowed = in_buf * window
        X = np.fft.rfft(windowed, n=n)[:h]
        power = np.abs(X) ** 2

        if noise_frames < noise_target:
            noise_acc += power
            noise_frames += 1
            if noise_frames == noise_target:
                noise_pow = noise_acc / noise_target
            g = np.ones(h)   # transparent during calibration, matches the app
        else:
            raw = np.maximum(1.0 - strength * noise_pow / np.maximum(power, 1e-10), floor)
            gain_smooth = smoothing * gain_smooth + (1.0 - smoothing) * raw
            g = gain_smooth

        X_full = np.zeros(n // 2 + 1, dtype=complex)
        X_full[:h] = X * g
        frame_out = np.fft.irfft(X_full, n=n)

        out_ring += frame_out
        out[pos - hop:pos] += out_ring[:hop]

        out_ring[:-hop] = out_ring[hop:]
        out_ring[-hop:] = 0

    # COLA normalization: for this Hann window at 75% overlap (hop=n/4), the
    # sum of overlapping shifted windows is exactly 2.0 (verified empirically),
    # not 1.0 — overlap-add without this correction doubles the signal's energy.
    cola_scale = 2.0
    # Group delay: overlap-add needs (n - hop) samples to reach steady-state
    # reconstruction (verified empirically via cross-correlation, matches theory
    # exactly). The leading `n` zero-pad absorbs most of this, but not all of it.
    settle_delay = n - hop
    start = n + settle_delay
    result = out[start:start + len(noisy)] / cola_scale
    return result.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — CI VOCODER
# Standard research tool: simulates what a cochlear implant user hears.
# Used in virtually all CI signal processing papers for pre-clinical validation.
#
# How it works:
#   A cochlear implant splits incoming sound into N frequency bands and encodes
#   only the slow amplitude envelope of each band — NOT the fine spectral detail.
#   The vocoder replicates this by:
#     1. Band-pass filtering input into N channels (log-spaced, like the cochlea)
#     2. Extracting the amplitude envelope of each band (rectify + low-pass)
#     3. Multiplying the envelope onto a noise carrier in the same frequency band
#     4. Summing all channels
#
# Brand-specific presets (see CI_PROFILES dict below):
#
#   Cochlear Nucleus (ACE strategy)
#     22 physical electrodes, but ACE selects only the 8 highest-energy channels
#     each analysis frame — the rest are silent. This "spectral maxima" approach
#     means effective perceptual channels ≈ 8. We model this by using 8 active
#     channels and suppressing the rest.
#     Frequency range: 188 – 8500 Hz
#
#   MED-EL SONNET (FSP strategy)
#     12 electrodes. Bottom 3 channels (below ~300 Hz) encode temporal fine
#     structure — the rapid oscillation pattern of low-frequency sounds. This is
#     the only CI strategy that partially transmits fine structure. We model this
#     by using sinusoidal carriers (not noise) in the lowest 3 channels, which
#     preserves pitch cues in the bass. The upper 9 channels remain noise-band.
#     Frequency range: 70 – 8500 Hz (wider bass than Cochlear/AB)
#
#   Advanced Bionics Naída CI (HiRes / Fidelity 120)
#     16 physical electrodes. Fidelity 120 uses current steering between adjacent
#     electrodes to create 120 virtual channels — but channel interaction limits
#     practical resolution to ~8–12 perceptual channels. We model this with 16
#     channels (generous estimate, representing a good AB user outcome).
#     Frequency range: 188 – 8000 Hz
#
#   Generic / Research (standard noise-band vocoder)
#     16 channels, 100–8000 Hz. Used in most published CI research. Does not
#     model any specific device — represents an idealized average CI.
# ─────────────────────────────────────────────────────────────────────────────

CI_PROFILES = {
    "cochlear": dict(
        label       = "Cochlear Nucleus (ACE, 8 active channels)",
        n_channels  = 22,          # physical electrodes
        n_active    = 8,           # ACE selects top-N energy channels per frame
        fmin        = 188.0,
        fmax        = 8500.0,
        env_cutoff  = 160.0,
        fine_structure_channels = 0,
    ),
    "medel": dict(
        label       = "MED-EL SONNET (FSP, 12 channels, fine structure in bass)",
        n_channels  = 12,
        n_active    = 12,          # all channels always active in FSP
        fmin        = 70.0,        # wider bass coverage
        fmax        = 8500.0,
        env_cutoff  = 160.0,
        fine_structure_channels = 3,   # bottom 3 use sinusoidal carrier
    ),
    "ab": dict(
        label       = "Advanced Bionics Naída CI (HiRes, 16 channels)",
        n_channels  = 16,
        n_active    = 16,
        fmin        = 188.0,
        fmax        = 8000.0,
        env_cutoff  = 160.0,
        fine_structure_channels = 0,
    ),
    "generic": dict(
        label       = "Generic research vocoder (16 channels, 100–8000 Hz)",
        n_channels  = 16,
        n_active    = 16,
        fmin        = 100.0,
        fmax        = 8000.0,
        env_cutoff  = 160.0,
        fine_structure_channels = 0,
    ),
}


def ci_vocoder(audio: np.ndarray, sr=SR, profile="generic") -> np.ndarray:
    """
    Brand-aware N-channel CI vocoder.

    profile : one of "cochlear", "medel", "ab", "generic"

    Key parameters per profile — see CI_PROFILES dict above for full detail.

    What each parameter does to what you hear:
      n_channels / n_active : more channels = better frequency resolution
                              fewer = harder to separate speech from noise
      fmin                  : lower = more bass (MED-EL covers bass better)
      env_cutoff            : 160 Hz = CI-like sluggish envelope
                              400 Hz = hearing-aid-like faster envelope
      fine_structure_channels: >0 means low-frequency pitch cues survive
                              (MED-EL FSP only) — bass sounds more natural
    """
    p          = CI_PROFILES[profile]
    n_channels = p["n_channels"]
    n_active   = p["n_active"]
    fmin       = p["fmin"]
    fmax       = p["fmax"]
    env_cutoff = p["env_cutoff"]
    n_fs       = p["fine_structure_channels"]   # MED-EL FSP bass channels

    rng = np.random.default_rng(42)
    nyq = sr / 2.0

    # Log-spaced channel edges — matches the cochlear tonotopic frequency map
    edges   = np.logspace(np.log10(fmin), np.log10(fmax), n_channels + 1)
    audio64 = audio.astype(np.float64)
    t       = np.arange(len(audio64)) / sr

    # Per-channel energy (used by Cochlear ACE to select active channels)
    channel_energy = []
    channel_bands  = []
    for i in range(n_channels):
        fl = edges[i]
        fh = min(edges[i + 1], nyq * 0.999)
        sos_bp = signal.butter(4, [fl / nyq, fh / nyq],
                               btype='bandpass', output='sos')
        band = signal.sosfilt(sos_bp, audio64)
        channel_bands.append(band)
        channel_energy.append(float(np.mean(band ** 2)))

    # Cochlear ACE: keep only the n_active highest-energy channels
    if n_active < n_channels:
        threshold_energy = sorted(channel_energy, reverse=True)[n_active - 1]
        active_mask = [e >= threshold_energy for e in channel_energy]
    else:
        active_mask = [True] * n_channels

    output = np.zeros(len(audio64))

    for i in range(n_channels):
        if not active_mask[i]:
            continue                    # ACE: silent channel

        fl = edges[i]
        fh = min(edges[i + 1], nyq * 0.999)
        sos_bp = signal.butter(4, [fl / nyq, fh / nyq],
                               btype='bandpass', output='sos')
        band = channel_bands[i]

        # ── Envelope extraction ───────────────────────────────────────────
        env = np.abs(band)
        sos_lp = signal.butter(2, env_cutoff / nyq, btype='low', output='sos')
        env = np.maximum(signal.sosfilt(sos_lp, env), 0)

        # ── Carrier selection ─────────────────────────────────────────────
        if i < n_fs:
            # MED-EL FSP: sinusoidal carrier at channel centre frequency
            # This preserves temporal fine structure — pitch cues survive
            fc = np.sqrt(fl * fh)       # geometric mean = perceptual centre
            carrier = np.sin(2 * np.pi * fc * t)
        else:
            # Standard noise-band carrier (envelope-only, no pitch)
            carrier = signal.sosfilt(sos_bp, rng.standard_normal(len(audio64)))
            carrier_rms = np.sqrt(np.mean(carrier ** 2)) + 1e-12
            carrier /= carrier_rms

        output += env * carrier

    return _norm(output.astype(np.float32), 0.70)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — OBJECTIVE METRICS
# ─────────────────────────────────────────────────────────────────────────────

def snr_db(clean: np.ndarray, mixture: np.ndarray) -> float:
    """Input/output SNR estimate (dB). Higher = cleaner signal."""
    n = min(len(clean), len(mixture))
    c, m = clean[:n].astype(np.float64), mixture[:n].astype(np.float64)
    noise = m - c * (np.dot(m, c) / (np.dot(c, c) + 1e-12))
    sig_p = np.mean(c ** 2)
    noi_p = np.mean(noise ** 2) + 1e-12
    return 10 * np.log10(sig_p / noi_p)


def envelope_correlation(clean: np.ndarray, processed: np.ndarray,
                          sr=SR, n_bands=16, fmin=100, fmax=8000) -> float:
    """
    Mean Pearson correlation of temporal envelopes across frequency bands.
    Measures how well the processed signal preserves the speech envelope —
    the primary intelligibility cue for CI users.
    1.0 = perfect envelope preservation, 0.0 = no correlation.
    """
    nyq = sr / 2
    edges = np.logspace(np.log10(fmin), np.log10(fmax), n_bands + 1)
    c64 = clean.astype(np.float64)
    p64 = processed.astype(np.float64)
    rs = []

    for i in range(n_bands):
        fl, fh = edges[i], min(edges[i + 1], nyq * 0.999)
        sos_bp = signal.butter(4, [fl / nyq, fh / nyq],
                               btype='bandpass', output='sos')
        sos_lp = signal.butter(2, 160 / nyq, btype='low', output='sos')

        env_c = signal.sosfilt(sos_lp, np.abs(signal.sosfilt(sos_bp, c64)))
        env_p = signal.sosfilt(sos_lp, np.abs(signal.sosfilt(sos_bp, p64)))

        if np.std(env_c) > 1e-7 and np.std(env_p) > 1e-7:
            rs.append(float(np.corrcoef(env_c, env_p)[0, 1]))

    return float(np.mean(rs)) if rs else 0.0


def try_stoi(clean, test, sr):
    try:
        from pystoi import stoi
        return stoi(clean.astype(np.float64), test.astype(np.float64), sr,
                    extended=False)
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — MAIN
# ─────────────────────────────────────────────────────────────────────────────

def _rms(x):      return np.sqrt(np.mean(x.astype(np.float64) ** 2))
def _norm(x, p):  return (x / (np.max(np.abs(x)) + 1e-12) * p).astype(np.float32)

def save(path, audio, sr=SR):
    wavfile.write(path, sr, (np.clip(audio, -1, 1) * 32767).astype(np.int16))
    print(f"  -> {os.path.basename(path)}")


def run(out_dir, use_dnn=True, audio_paths=None):
    import shutil
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)   # avoid stale files from older naming schemes/runs
    os.makedirs(out_dir, exist_ok=True)
    bar = "=" * 62

    print(f"\n{bar}\nCIStream Vocoder Test\n{bar}")

    # ── Load or generate audio ────────────────────────────────────────────────
    if audio_paths:
        print("\n[1/6] Loading audio files ...")
        _, speech_raw = wavfile.read(audio_paths[0])
        _, noise_raw  = wavfile.read(audio_paths[1])
        speech = _norm(speech_raw.astype(np.float32), 0.70)
        noise  = _norm(noise_raw.astype(np.float32), 0.75)
        if len(noise) < len(speech):
            noise = np.tile(noise, int(np.ceil(len(speech) / len(noise))))
        noise = noise[:len(speech)]
    else:
        print("\n[1/6] Generating synthetic test audio ...")
        speech = generate_speech(duration=3.3)
        noise  = generate_cafeteria_noise(duration=3.3)

    noisy = mix_at_snr(speech, noise, snr_db=0)   # 0 dB SNR = hard condition

    save(os.path.join(out_dir, "1_clean_speech.wav"), speech)
    save(os.path.join(out_dir, "2_noisy_0dBSNR.wav"), noisy)

    # ── Stage 1: Wiener filter (matches the live app's DSPProcessor logic) ───
    print("\n[2/6] Simulating CIStream DSP (Wiener noise suppression) ...")
    wiener_only = wiener_filter(noisy, strength=0.80)
    save(os.path.join(out_dir, "3_wiener_only.wav"), wiener_only)

    # ── Stage 2: DNN postfilter on top of the Wiener output ──────────────────
    wiener_dnn = None
    if use_dnn:
        print("\n[3/6] Running Conv-TasNet DNN postfilter on the Wiener output ...")
        try:
            wiener_dnn = conv_tasnet_denoise(wiener_only, sr=SR)
            save(os.path.join(out_dir, "4_wiener_dnn.wav"), wiener_dnn)
        except RuntimeError as e:
            print(f"      Skipping DNN stage: {e}")
    else:
        print("\n[3/6] Skipping DNN stage (use_dnn=False) ...")

    # ── CI vocoder — all four brand profiles ─────────────────────────────────
    print("\n[4/6] Applying CI vocoder (4 brand profiles) ...")
    print("      (each brand in its own subfolder)\n")

    for prof in ["cochlear", "medel", "ab", "generic"]:
        info = CI_PROFILES[prof]
        print(f"  [{prof.upper()}] {info['label']}")
        sub = os.path.join(out_dir, prof)
        os.makedirs(sub, exist_ok=True)
        save(os.path.join(sub, "5_vocoded_clean.wav"),       ci_vocoder(speech,      profile=prof))
        save(os.path.join(sub, "6_vocoded_noisy.wav"),       ci_vocoder(noisy,       profile=prof))
        save(os.path.join(sub, "7_vocoded_wiener_only.wav"), ci_vocoder(wiener_only, profile=prof))
        if wiener_dnn is not None:
            save(os.path.join(sub, "8_vocoded_wiener_dnn.wav"), ci_vocoder(wiener_dnn, profile=prof))

    # ── Metrics ───────────────────────────────────────────────────────────────
    print("\n[5/6] Computing metrics ...")

    conditions = [("Noisy (no processing)", noisy), ("Wiener only", wiener_only)]
    if wiener_dnn is not None:
        conditions.append(("Wiener + DNN", wiener_dnn))

    results = []
    for label, sig in conditions:
        results.append((
            label,
            snr_db(speech, sig),
            envelope_correlation(speech, sig),
            try_stoi(speech, sig, SR),
        ))

    # ── Report ────────────────────────────────────────────────────────────────
    print(f"\n{bar}")
    print("RESULTS")
    print(bar)
    have_stoi = results[0][3] is not None
    header = f"\n  {'Condition':<26} {'SNR (dB)':>10} {'Envelope corr':>14}"
    if have_stoi:
        header += f" {'STOI':>8}"
    print(header)
    print(f"  {'-'*26} {'-'*10} {'-'*14}" + (f" {'-'*8}" if have_stoi else ""))
    for label, s, ec, st in results:
        line = f"  {label:<26} {s:>10.3f} {ec:>14.3f}"
        if have_stoi and st is not None:
            line += f" {st:>8.3f}"
        print(line)

    print(f"\n{bar}")
    print("LISTENING TEST")
    print(bar)
    dnn_line = ("    8_vocoded_wiener_dnn.wav   <- Wiener filter + DNN postfilter\n"
                if wiener_dnn is not None else
                "    (DNN stage skipped — run with the ml_export venv's python to include it)\n")
    print(f"""
  Four subfolders — each simulates a different CI brand:

    cochlear/   Cochlear Nucleus — ACE strategy, 8 active channels
                Most common brand worldwide. Sounds most "robotic" because
                only the 8 highest-energy frequency bands are active at any
                moment. Low-frequency channels often silent.

    medel/      MED-EL SONNET — FSP strategy, 12 channels
                Lowest 3 channels use a sinusoidal carrier instead of noise.
                This preserves pitch information in the bass — male vs female
                voices sound more distinct. Wider frequency range (down to 70 Hz).

    ab/         Advanced Bionics Naida CI — HiRes, 16 channels
                All 16 channels always active. Most generous simulation.
                Closest to what a good AB user experiences.

    generic/    Standard research vocoder (16 channels, 100-8000 Hz)
                What the published papers use. Not brand-specific.
                Our benchmark condition.

  In each folder, listen in this order:
    5_vocoded_clean.wav          <- best case (no noise)
    6_vocoded_noisy.wav          <- no processing (noise at 0 dB SNR)
    7_vocoded_wiener_only.wav    <- Wiener filter only (current live app)
{dnn_line}
  All files sound robotic. That is correct — the vocoder keeps only
  the slow amplitude envelope of each frequency band. The question is
  whether each later file is more intelligible than the one before it.

  Key observation: the MED-EL folder will sound most natural in the
  bass. The Cochlear folder will sound most stripped-down. This
  matches real-world reports from CI users across brands.

  IMPORTANT: the Wiener+DNN condition uses the pretrained Conv-TasNet
  checkpoint (Keles 2022) applied OFFLINE to a whole file. It previews what
  a trained DNN postfilter idea could sound like — it is NOT a preview of
  the live app's real-time behaviour, since this checkpoint cannot run
  causally on a live microphone stream (see project notes on GlobLN).
""")
    print(f"  Output saved to: {out_dir}")
    print(f"{bar}\n")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--no-dnn"]
    use_dnn = "--no-dnn" not in sys.argv
    audio_paths = args if len(args) == 2 else None
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    run(out_dir, use_dnn=use_dnn, audio_paths=audio_paths)
