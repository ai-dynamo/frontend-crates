# Fixtures from `ai-dynamo/dynamo`

Copied byte for byte from `lib/frontend/llm/tests/data/media/` of
`ai-dynamo/dynamo` at commit `046c4ba8e555` (Apache-2.0). They are the clips
that the tests of Dynamo's frontend video decoder use
(`lib/frontend/preprocessor/src/media/decoders/video.rs`). They are kept for
what they contain, which the crate's own clips do not: a first frame that is
not at 0 s, an audio track that outlasts the video, and frames larger than
the container declares. The tests here check the crate on them against what
the engines' loader libraries report (`../loader_facts.txt`), not against
Dynamo's decoder. `generate.py` does not make them.

| File | Content | Dynamo test that used it |
| --- | --- | --- |
| `webm_nonzero_start_6.webm` | VP9, 224x224, six frames 0.5 s apart; the first is at 5 s | `test_decode_video_samples_relative_to_nonzero_stream_start` |
| `webm_audio_outlasts_video_6.webm` | VP9 as above from 0 s, with an Opus track that ends at 5.008 s | `test_decode_video_uses_video_duration_when_audio_outlasts_video` |
| `dynamic_resolution_4.mp4` | VP9 in MP4: two 16x16 frames, then two of 32x32 behind a second key frame; the container declares 16x16 | `test_sample_error_respects_strict_mode` |
