# CIStream — Technical Notes

Research and engineering log for the DSP and DNN work. This is the reference
for continuing the project and for presenting its current state.

## 1. Architecture: what is live vs. offline

**Live, on the phone, real-time (Swift, no ML):**
- `CIStream/AudioEngine.swift` — captures mic audio in 256-sample buffers
  (~5.8 ms at 44.1 kHz), passes each buffer to the processor, plays the result.
- `CIStream/DSPProcessor.swift` — a classical Wiener filter. 1024-sample FFT
  analysis window, 256-sample hop (75% overlap, Hann, COLA-compliant),
  per-bin gain `max(1 − strength × noise/signal, floor)`, floor 0.20, gain
  smoothed 85% previous frame / 15% current frame to prevent musical noise.
  Noise floor estimated once from the first ~200 ms of a session or scene
  change. Also tracks a broadband, time-domain estimated SNR per session
  (independent of the gain path — see §5).

This is the entire signal path a CI user actually hears today. No neural
network is involved; that is deliberate (see §2).

**Offline, on a Mac, research-only (Python, never touches the phone):**
- `VocoderTest/vocoder_test.py` — loads a complete pre-recorded WAV file
  (or generates synthetic test audio), runs a Wiener filter that mirrors
  the Swift implementation exactly (same window/hop/smoothing/floor, for a
  fair comparison), then optionally runs a pretrained Conv-TasNet DNN as a
  postfilter on the Wiener output. Produces vocoded (CI-simulated) output
  for four brand profiles (Cochlear, MED-EL, Advanced Bionics, generic) so
  results can be listened to and shared.
- `tools/ml_export/venv/` — isolated Python environment for the above
  (torch, asteroid, etc.). Self-excluded from git via venv's own
  `.gitignore`. Set up per `requirements.txt`.

## 2. Why the DNN cannot run live (and what to do about it)

The DNN postfilter uses the pretrained checkpoint
`cankeles/ConvTasNet_WHAMR_enhsingle_16k` (Keles, 2022), the same model
cited and used in Schulz et al. 2026 (CI SRT-benefit study, +5.7 dB).

**Training data**: 364 h of English audiobook speech (LibriVox, 921
speakers) + 30 h of real urban noise (cafes, restaurants, offices, parks),
mixed at mean SNR −2 dB, 16 kHz. Note this does not match the target
population or environments — a real argument for training a purpose-built
model rather than further adapting this checkpoint.

**Why it can't be causal**: the model uses Global Layer Normalization
(GlobLN), which normalizes over the *entire* time axis of whatever input
it receives — confirmed by reading Asteroid's `norms.py` source directly.
It was trained assuming access to a full utterance's statistics. A live
microphone stream never has "the whole recording," only "everything so
far," so feeding it 256-sample buffers one at a time produces statistically
unstable, incorrect normalization — this is architectural, not a config
option to flip.

**Three options considered** (see conversation history for the full
tradeoff discussion):
1. Train a fully causal Conv-TasNet (cLN instead of gLN) — the original
   paper's own ablation shows this costs ~4.7 dB SI-SNRi. Real project:
   data, GPU time, no existing pretrained causal checkpoint anywhere.
2. Accept buffering/latency, run the existing model on delayed chunks —
   no training needed, but eats into the CI latency budget (~200–250 ms
   tolerance per Hay-McCutcheon et al., cited in Schulz et al.).
3. **Recommended**: train a small, purpose-built *causal* postfilter
   (RNNoise-scale, tens of thousands of parameters, not millions) that
   refines the Wiener filter's already-causal output, rather than
   separating speech from noise from scratch. See §6 for the concrete plan.
   This also matches how real shipped hearing aids do it (Oticon's
   HA1→HA2: classical beamformer stays the backbone, DNN is a constrained
   postfilter on top, not a replacement — see Andersen et al. 2021).

## 3. The Wiener filter: musical noise fix and two bugs found

**The choppy/musical-noise artifact** (heard in early Wiener-only test
audio): caused by computing each frame's suppression gain independently,
letting per-bin noise estimates jitter frame to frame even over a stable
acoustic background. Fixed by matching the app's own approach — smoothing
gain across frames (85/15) and raising the floor from 0.05 to 0.20.

**Two bugs found while rewriting the offline filter to match the app**
(bugs in the *offline test script*, not the live app):
1. Missing overlap-add (COLA) normalization. For a Hann window at 75%
   overlap (hop = n/4), the sum of overlapping windows is exactly 2.0
   (verified empirically), not 1.0. Missing this doubled the signal's
   energy.
2. A 768-sample (~17 ms) timing misalignment — the expected settle-delay
   of block-based STFT/OLA processing (window length minus hop), confirmed
   via cross-correlation and matching theory exactly.

Both fixed and verified: at zero suppression strength, the filter now
reproduces its input with a mean error of 0.0005 in the steady middle of
a signal (float rounding noise) and zero cross-correlation lag.

**Open finding — loudness reduction, not yet resolved**: the *original*
Python filter had a final RMS-matching step (`out *= rms(input)/rms(output)`,
capped at 2×) that restored loudness after suppression. The rewritten
version, matching the real Swift app, does not have this step — because
`DSPProcessor.swift` never had one either. This means the live app likely
reduces overall loudness when suppression is active, not just noise
content. **Needs verification on-device** and, if confirmed, a real design
decision: whether to add an output gain-matching/AGC stage after
suppression. This matters clinically since CI processors are calibrated
to a specific input loudness range.

## 4. DNN integration correctness check

Verified against real OLSA recordings (`-2` and `-7` dB SNR files from
Dr. Tchorz's group) by comparing our own Conv-TasNet output (`dnn_only`,
run directly on the raw noisy file) against the colleague's own
already-processed reference (`_est1.wav`, presumably the same checkpoint).
Correlation after accounting for an inconsequential polarity inversion:
**0.95 at −2 dB SNR, 0.78 at −7 dB SNR** — strong evidence the integration
reproduces the model's intended behavior correctly.

Also found and fixed: calling `model(tensor)` directly bypasses a
corrective rescale that Asteroid's own `separate()` wrapper applies
(`out *= in.abs().sum() / out.abs().sum()`, flagged as a `# FIXME` in
their own source). Direct calls produced raw output ~15,000× too loud.
Fixed by using `asteroid.separate.numpy_separate()` instead of a raw
forward pass.

## 5. How "SNR improvement" is measured — two different things

**Live app (in-situ estimate)**: `DSPProcessor.trackLevel()` — broadband,
time-domain, compares current signal level against a noise floor tracked
during a ~200 ms calibration window at session/scene start. No ground
truth; an estimate of *this session's* acoustic conditions, meant for
correlating against effort ratings during real use. Logged per session in
`SessionRecord` (`estimatedSNRdB`, `noiseFloorDB`, `minSNRdB`, `maxSNRdB`).

**Offline comparison metric** (`snr_db()` in `vocoder_test.py`): requires
a *known clean reference*. Projects the processed signal onto the clean
signal (least-squares scalar fit), treats the residual as noise, computes
`10·log10(signal power / residual noise power)`. This only works when an
isolated clean recording exists — true for the synthetic test audio (we
generate the clean speech), not true for the real OLSA files (only a
pre-mixed noisy recording and a processed reference exist, no isolated
clean track). Caution: sensitive to timing misalignment — the DNN
integration bug above initially looked like a catastrophic SNR collapse
that was actually just an amplitude scaling bug, not delay, but the
metric's sensitivity to misalignment is worth knowing about generally.

## 6. Roadmap: building the small causal postfilter

Not yet started. Concrete plan:

1. **Data**: synthesize (clean speech, noisy input) pairs. Take real clean
   speech (target-language corpus, not necessarily English), mix with real
   noise recordings relevant to CI use environments, run each noisy mixture
   through the *existing causal* Wiener filter to get "Wiener output,"
   pair with the known clean speech as the training target. No new
   recordings needed beyond sourcing appropriate speech/noise corpora.
2. **Architecture**: causal 1D dilated convolutions or a small GRU,
   operating on the Wiener filter's output, predicting a per-band gain
   correction. Target parameter count: tens of thousands (RNNoise-scale),
   not millions — the task is refinement, not full separation.
3. **Training**: PyTorch, reusing the `tools/ml_export/venv` environment.
   Single-GPU scale, hours to a couple of days, not the distributed,
   hundreds-of-hours regime the original Conv-TasNet needed.
4. **Evaluation**: same metrics already built (`snr_db`, `envelope_correlation`,
   `try_stoi` in `vocoder_test.py`) comparing Wiener-only vs.
   Wiener+trained-postfilter, on held-out synthetic mixtures and the real
   OLSA files.
5. **On-device feasibility**: export to Core ML (`coremltools`, listed but
   not yet used in `requirements.txt`). A model at RNNoise's scale
   (~85k parameters) is well within what Core ML runs comfortably per
   256-sample buffer on-device — the open question is inference latency
   per buffer on actual iPhone hardware, which needs measuring once a
   model exists, not assumed. Integration point: a new causal inference
   call inside `DSPProcessor.process()`, after the existing Wiener gain
   is applied, before the inverse FFT/OLA reconstruction — or immediately
   after reconstruction, operating directly on the reconstructed waveform.
6. **Wire in**: once validated, becomes a real signal-path change in
   `DSPProcessor.swift`, with a toggle to A/B against Wiener-only in the
   live app (mirrors the with/without-DNN structure already used in the
   offline comparisons).

## 7. Open items

- [ ] Verify on-device whether suppression currently reduces perceived
      loudness (§3); decide on an AGC/gain-matching stage if so.
- [ ] Source real training data for the causal postfilter (§6.1).
- [ ] Paper #29 scoring is a separate, unrelated task (MRI/LMIC project,
      not CIStream) — see `scoringofthe48papers/` notes elsewhere.
