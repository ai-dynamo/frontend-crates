# Generic audio references

`generate.py` and `generate_codecs.py` write these files.
`tests/audio_reference.rs` checks complete tensors and frame masks against
them, bit for bit in f32. They are NumPy CPU captures of transformers 5.12.1 on
NumPy 1.26.4 for four configurations (8, 16, 22.05 and 24 kHz; 32, 48, 80 and
128 mel bins). They qualify only those captures, not a model family or a
PyTorch, librosa or soxr backend.

- CoreAudio also decodes `vbr-no-duration.mp3` to 89,856 samples.
- When you write `stereo.ogg` again, its Ogg stream identifiers can change.
  Its decoded samples stay the same.
