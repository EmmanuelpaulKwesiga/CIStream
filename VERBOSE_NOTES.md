# Verbose comment archive

Full original explanatory text that used to live inline in the source
files, moved here so the code itself stays terse. Organized by file.

## CIStream/DSPProcessor.swift

**Session-level SNR estimation section header (original):**
> Session-level SNR estimation (broadband, time-domain). Independent of
> the STFT gain path above: runs on every buffer regardless of
> suppressionStrength, so a session still yields an SNR estimate with
> suppression off (needed for with/without-processing comparison). This
> is an ESTIMATE — signal level vs. a tracked noise floor from the first
> ~200 ms — not a lab-grade ground-truth SNR (that requires separately
> known clean/noise signals).

## VocoderTest/vocoder_test.py

**Module docstring, "What it does" (original):**
> 1. Loads (or generates) speech + noise, mixes at 0 dB SNR
> 2. Applies the Wiener filter (matches the live app's DSPProcessor)
> 3. Runs the pretrained Conv-TasNet DNN as a postfilter on the Wiener output
>    (offline only — see SECTION 1b for why this can't run live yet)
> 4. Runs all conditions through a 16-channel CI vocoder, 4 brand profiles
> 5. Saves WAV files you can listen to and share
> 6. Reports objective metrics (SNR, envelope correlation, STOI) per condition

**SECTION 1b banner — DNN postfilter rationale (original):**
> This runs the actual pretrained Conv-TasNet checkpoint (Keles 2022, the
> same model used in Schulz et al. 2026's CI SRT-benefit study). It is
> deliberately NOT part of the live Swift app: this checkpoint uses Global
> Layer Norm, which needs the statistics of a whole clip to normalise
> correctly, so it cannot run causally on a live 256-sample microphone
> buffer without retraining. Offline, on a complete recorded file, that
> constraint does not apply, so this is a legitimate way to preview what a
> causal, trained version of this idea could sound like — not a preview of
> the live app's real-time behaviour.
>
> Pipeline position: this runs on the WIENER FILTER'S OUTPUT, not raw noisy
> input, matching the hybrid architecture decided for the eventual live
> design (classical filter does the primary suppression; DNN only refines
> its output).

**`conv_tasnet_denoise()` docstring (original):**
> Run audio through the pretrained Conv-TasNet enhancement model.
> Resamples sr -> 16 kHz (model's native rate) -> back to sr.
>
> Uses asteroid.separate.numpy_separate rather than calling the model
> directly: this checkpoint's raw forward-pass output is not naturally
> scaled to match its input (confirmed empirically — raw output RMS came
> back ~15000x louder than the input). Asteroid's own separate() wrapper
> applies a corrective rescale (`out *= in.abs().sum() / out.abs().sum()`,
> flagged in their source as a known FIXME) that a direct model() call
> skips. Using their wrapper avoids re-deriving that correction by hand.

**`wiener_filter()` docstring (original):**
> Spectral Wiener filter — matches the live app's DSPProcessor.swift frame
> by frame, not just in formula but in the frame geometry and (crucially)
> the recursive gain smoothing across frames.
>
> An earlier version of this function computed each frame's gain
> independently (via scipy's batched stft/istft), which is NOT what the app
> does. Without smoothing, per-bin noise estimates jitter frame to frame
> even over steady background noise, so gain flips between "pass" and
> "kill" on isolated bins — heard as musical noise / a choppy, warbly
> quality. DSPProcessor.swift avoids this by blending each frame's gain
> with the previous frame's (IIR, alpha=0.85) and using a higher floor
> (0.20, not 0.05) so bins are attenuated, not silenced. This version
> replicates both, using the same 1024-sample window / 256-sample hop (75%
> overlap, Hann, COLA-compliant) as the app.

**COLA/settle-delay inline comments (original):**
> COLA normalization: for this Hann window at 75% overlap (hop=n/4), the
> sum of overlapping shifted windows is exactly 2.0 (verified empirically),
> not 1.0 — overlap-add without this correction doubles the signal's
> energy.
>
> Group delay: overlap-add needs (n - hop) samples to reach steady-state
> reconstruction (verified empirically via cross-correlation, matches
> theory exactly). The leading `n` zero-pad absorbs most of this, but not
> all of it.

**SECTION 3 — CI VOCODER banner (original, full brand breakdown):**
> Standard research tool: simulates what a cochlear implant user hears.
> Used in virtually all CI signal processing papers for pre-clinical
> validation.
>
> How it works: a cochlear implant splits incoming sound into N frequency
> bands and encodes only the slow amplitude envelope of each band, not the
> fine spectral detail. The vocoder replicates this by band-pass filtering
> input into N channels (log-spaced, like the cochlea), extracting the
> amplitude envelope of each band (rectify + low-pass), multiplying the
> envelope onto a noise carrier in the same frequency band, and summing all
> channels.
>
> Cochlear Nucleus (ACE strategy): 22 physical electrodes, but ACE selects
> only the 8 highest-energy channels each analysis frame, the rest are
> silent. This "spectral maxima" approach means effective perceptual
> channels are about 8. Modeled by using 8 active channels and suppressing
> the rest. Frequency range 188-8500 Hz.
>
> MED-EL SONNET (FSP strategy): 12 electrodes. Bottom 3 channels (below
> ~300 Hz) encode temporal fine structure, the rapid oscillation pattern of
> low-frequency sounds. This is the only CI strategy that partially
> transmits fine structure. Modeled by using sinusoidal carriers (not
> noise) in the lowest 3 channels, which preserves pitch cues in the bass.
> The upper 9 channels remain noise-band. Frequency range 70-8500 Hz
> (wider bass than Cochlear/AB).
>
> Advanced Bionics Naída CI (HiRes / Fidelity 120): 16 physical electrodes.
> Fidelity 120 uses current steering between adjacent electrodes to create
> 120 virtual channels, but channel interaction limits practical resolution
> to about 8-12 perceptual channels. Modeled with 16 channels (generous
> estimate, representing a good AB user outcome). Frequency range
> 188-8000 Hz.
>
> Generic / Research (standard noise-band vocoder): 16 channels,
> 100-8000 Hz. Used in most published CI research. Does not model any
> specific device, represents an idealized average CI.

**`ci_vocoder()` docstring (original):**
> Brand-aware N-channel CI vocoder.
>
> What each parameter does to what you hear:
>   n_channels / n_active: more channels = better frequency resolution,
>     fewer = harder to separate speech from noise
>   fmin: lower = more bass (MED-EL covers bass better)
>   env_cutoff: 160 Hz = CI-like sluggish envelope, 400 Hz = hearing-aid-like
>     faster envelope
>   fine_structure_channels: >0 means low-frequency pitch cues survive
>     (MED-EL FSP only), bass sounds more natural

**Runtime "LISTENING TEST" printed guide (original, full text):**
> Four subfolders, each simulates a different CI brand:
>
>   cochlear/   Cochlear Nucleus, ACE strategy, 8 active channels.
>               Most common brand worldwide. Sounds most "robotic" because
>               only the 8 highest-energy frequency bands are active at any
>               moment. Low-frequency channels often silent.
>
>   medel/      MED-EL SONNET, FSP strategy, 12 channels.
>               Lowest 3 channels use a sinusoidal carrier instead of noise.
>               This preserves pitch information in the bass, male vs
>               female voices sound more distinct. Wider frequency range
>               (down to 70 Hz).
>
>   ab/         Advanced Bionics Naida CI, HiRes, 16 channels.
>               All 16 channels always active. Most generous simulation.
>               Closest to what a good AB user experiences.
>
>   generic/    Standard research vocoder (16 channels, 100-8000 Hz).
>               What the published papers use. Not brand-specific.
>               Our benchmark condition.
>
> All files sound robotic. That is correct, the vocoder keeps only the slow
> amplitude envelope of each frequency band. The question is whether each
> later file is more intelligible than the one before it.
>
> Key observation: the MED-EL folder will sound most natural in the bass.
> The Cochlear folder will sound most stripped-down. This matches
> real-world reports from CI users across brands.
>
> IMPORTANT: the Wiener+DNN condition uses the pretrained Conv-TasNet
> checkpoint (Keles 2022) applied OFFLINE to a whole file. It previews what
> a trained DNN postfilter idea could sound like, it is NOT a preview of
> the live app's real-time behaviour, since this checkpoint cannot run
> causally on a live microphone stream (see project notes on GlobLN).
