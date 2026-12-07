# CIStream

An iOS app that preprocesses live microphone audio for cochlear implant
(CI) users, reducing background noise before it reaches the CI speech
processor. Built in SwiftUI/SwiftData.

For the full technical history — what's been tried, what's been fixed,
what's next — see [`NOTES.md`](NOTES.md).

## Project layout

```
CIStream/                  Swift app source (SwiftUI + SwiftData)
  AudioEngine.swift        Mic capture, buffer tap, playback
  DSPProcessor.swift       Real-time Wiener noise-suppression filter
  SessionRecord.swift      Session history + SwiftData model + CSV export
  ContentView.swift        Main UI
  Scene.swift              Scene presets (quiet/meeting/cafeteria/street)
  EffortRatingView.swift   Post-session listening-effort rating UI

CIStream.xcodeproj/        Xcode project

VocoderTest/                Offline research tooling (Python, not shipped)
  vocoder_test.py            Wiener filter + DNN postfilter comparison,
                              CI vocoder simulation for 4 brands
  output/                    Generated WAV comparisons (gitignored)

tools/ml_export/            Python venv for the DNN research tooling
  venv/                      (self-gitignored)

requirements.txt            Python dependencies for VocoderTest
```

## Running the app

Open `CIStream.xcodeproj` in Xcode, select a target (simulator or a real
device — a real device is strongly preferred; the simulator's mic
passthrough is unreliable and Bluetooth CI-streamer routing can't be
tested there at all), and hit ⌘R.

First run on a physical device needs one-time setup: a signing team under
Signing & Capabilities, and trusting the developer certificate on the
device (Settings → General → VPN & Device Management).

## Live processing modes

The app switches between three modes while streaming:

- **Unprocessed**: microphone signal passed through.
- **Wiener**: the existing Wiener noise suppression (`DSPProcessor.swift`).
- **Conv-TasNet**: the trained causal Conv-TasNet (`ConvTasNetProcessor.swift`), running as the Core ML model `CIStream/ConvTasNetStream.mlpackage`. Audio is resampled to 16 kHz and processed in 256- or 512-sample (16 or 32 ms) chunks; the model state is carried between chunks.

All modes go through `OutputStage.swift`: user output gain (−12 to +12 dB) followed by a safety limiter with a −3 dBFS ceiling.

To re-export the model from a training checkpoint:

```bash
python tools/ml_export/export_coreml.py --checkpoint best.pt --chunk 256 --out CIStream/ConvTasNetStream.mlpackage
python tools/ml_export/export_coreml.py --checkpoint best.pt --chunk 512 --out CIStream/ConvTasNetStream512.mlpackage
```

The app switches between the 16 ms (256) and 32 ms (512) model and the Core ML compute units while stopped.
If processing falls behind real time, late output blocks are skipped so the delay stays bounded (at most about 150 ms queued).

(needs the `cistream` training package on the Python path, plus `torch` and `coremltools`.)

## Lab recordings and SI-SNR analysis

With **Recording** switched on, every run saves two time-aligned WAV files (mono, 16-bit, device rate):
`<take>_input.wav` (microphone) and `<take>_output.wav` (streamed output after gain and limiter),
plus a row in `recordings.csv` (scene, mode, take type, gain, Wiener settings, duration).

Per lab scene, with the phone in a fixed position:

1. **Speech only**: the scene's speech without noise (reference)
2. **Noise only**: the scene's noise without speech
3. **Speech + noise**: once per processing mode (Unprocessed, Wiener, Conv-TasNet), each followed by the effort rating

**Export all** zips the recordings, `recordings.csv` and the effort ratings (`sessions.csv`).
The files are also visible in the Files app under *On My iPhone → CIStream*.

```bash
pip install numpy scipy soundfile pystoi
python tools/lab_analysis/analyze_takes.py <unzipped export folder>
```

writes `results.csv` with input SNR, SI-SNR in/out/improvement, STOI in/out, processing delay and effort rating per take.

## Running the offline DNN/Wiener comparison tool

```bash
python3 -m venv tools/ml_export/venv
source tools/ml_export/venv/bin/activate
pip install -r requirements.txt

# With your own speech + noise recordings:
tools/ml_export/venv/bin/python3 VocoderTest/vocoder_test.py speech.wav noise.wav

# Or with generated synthetic test audio, no files needed:
tools/ml_export/venv/bin/python3 VocoderTest/vocoder_test.py

# Skip the DNN stage (Wiener filter only, faster, no torch/asteroid needed):
python3 VocoderTest/vocoder_test.py speech.wav noise.wav --no-dnn
```

Output lands in `VocoderTest/output/`: full-bandwidth WAVs plus CI-vocoded
versions per brand (Cochlear, MED-EL, Advanced Bionics, generic), so
results can be listened to directly.

## Current status

- **Live in the app**: real-time Wiener noise suppression (causal, on-device,
  no ML), plus per-session estimated SNR logging.
- **Offline research only**: a pretrained Conv-TasNet DNN postfilter,
  validated for correctness against a colleague's reference processing,
  but not yet running in the live app — it requires a full recording's
  statistics to normalize itself, which a live microphone stream can't
  provide. See [`NOTES.md`](NOTES.md) §2 for the full explanation and the
  plan to build a real-time-capable causal replacement.
