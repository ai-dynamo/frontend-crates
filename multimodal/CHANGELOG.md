# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
## [0.2.58](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.57...dynamo-multimodal-v0.2.58) - 2026-12-31

### Features

- *(multimodal)* Mark image entries that a host must not flatten ([#918](https://github.com/ai-dynamo/frontend-crates/pull/918))

## [0.2.57](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.56...dynamo-multimodal-v0.2.57) - 2026-12-30

### Bug fixes

- *(multimodal)* Size Nemotron video frames like the checkpoint ([#919](https://github.com/ai-dynamo/frontend-crates/pull/919))

### Features

- *(multimodal)* Add MiniMax-M3 image token planner ([#802](https://github.com/ai-dynamo/frontend-crates/pull/802))
- *(multimodal)* Decode more image and audio formats ([#873](https://github.com/ai-dynamo/frontend-crates/pull/873))
- *(multimodal)* Host-named placeholders and the image marker ([#857](https://github.com/ai-dynamo/frontend-crates/pull/857))
- *(multimodal)* Typed fetch errors, ranged fetch, opt-in env proxies ([#848](https://github.com/ai-dynamo/frontend-crates/pull/848))

## [0.2.56](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.55...dynamo-multimodal-v0.2.56) - 2026-12-30

### Features

- *(multimodal)* Resolve GLM-5.4 images and video ([#902](https://github.com/ai-dynamo/frontend-crates/pull/902))

## [0.2.55](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.54...dynamo-multimodal-v0.2.55) - 2026-12-28

### Features

- *(multimodal)* Add missing entries, engine fields and layout facts ([#843](https://github.com/ai-dynamo/frontend-crates/pull/843))

## [0.2.54](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.53...dynamo-multimodal-v0.2.54) - 2026-12-28

### Features

- *(multimodal)* Add a support check, engine fields and EXIF switch ([#809](https://github.com/ai-dynamo/frontend-crates/pull/809))

### Performance

- *(multimodal)* Log-mel 16 frames per pass, direct WAV PCM decode ([#893](https://github.com/ai-dynamo/frontend-crates/pull/893))
- *(multimodal)* Write preprocessor outputs into pooled buffers ([#892](https://github.com/ai-dynamo/frontend-crates/pull/892))
- *(multimodal)* Add x86 and Arm resize kernels with exact output ([#891](https://github.com/ai-dynamo/frontend-crates/pull/891))

## [0.2.53](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.52...dynamo-multimodal-v0.2.53) - 2026-12-23

### Performance

- *(multimodal)* Decode images into a reusable buffer pool ([#872](https://github.com/ai-dynamo/frontend-crates/pull/872))

## [0.2.52](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.51...dynamo-multimodal-v0.2.52) - 2026-12-21

### Features

- *(multimodal)* Resolve each modality under engine media settings ([#798](https://github.com/ai-dynamo/frontend-crates/pull/798))

### Performance

- *(multimodal)* Speed up Qwen3-ASR log-mel with bit-exact output ([#864](https://github.com/ai-dynamo/frontend-crates/pull/864))

## [0.2.51](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.50...dynamo-multimodal-v0.2.51) - 2026-12-15

### Features

- *(multimodal)* Add Gemma 4 video preprocessing ([#793](https://github.com/ai-dynamo/frontend-crates/pull/793))

## [0.2.50](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.49...dynamo-multimodal-v0.2.50) - 2026-12-11

### Features

- *(multimodal)* Select GLM video frame fit and token budget ([#792](https://github.com/ai-dynamo/frontend-crates/pull/792))

## [0.2.49](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.48...dynamo-multimodal-v0.2.49) - 2026-12-11

### Features

- *(multimodal)* Select Nemotron VL rules by field, not by engine ([#787](https://github.com/ai-dynamo/frontend-crates/pull/787))

## [0.2.48](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.47...dynamo-multimodal-v0.2.48) - 2026-12-11

### Features

- *(multimodal)* Add Step3-VL image preprocessing ([#782](https://github.com/ai-dynamo/frontend-crates/pull/782))

## [0.2.47](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.46...dynamo-multimodal-v0.2.47) - 2026-12-11

### Features

- *(multimodal)* Add HY4-VL image support ([#781](https://github.com/ai-dynamo/frontend-crates/pull/781))

## [0.2.46](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.45...dynamo-multimodal-v0.2.46) - 2026-12-10

### Features

- *(multimodal)* Add Inkling 2 support ([#776](https://github.com/ai-dynamo/frontend-crates/pull/776))

## [0.2.45](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.44...dynamo-multimodal-v0.2.45) - 2026-12-10

### Features

- *(multimodal)* Add FrameRule and plan_frames for video frames ([#786](https://github.com/ai-dynamo/frontend-crates/pull/786))

## [0.2.44](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.43...dynamo-multimodal-v0.2.44) - 2026-12-10

### Features

- *(multimodal)* Add fetch-native-tls for the system TLS library ([#783](https://github.com/ai-dynamo/frontend-crates/pull/783))

## [0.2.43](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.42...dynamo-multimodal-v0.2.43) - 2026-12-09

### Documentation

- Replace the multimodal skill with AGENTS.md rules ([#759](https://github.com/ai-dynamo/frontend-crates/pull/759))

### Features

- *(multimodal)* Lay out Qwen-VL images from metadata ([#765](https://github.com/ai-dynamo/frontend-crates/pull/765))

## [0.2.42](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.41...dynamo-multimodal-v0.2.42) - 2026-12-08

### Bug fixes

- *(multimodal)* Pick sample_indices frames as numpy linspace does ([#749](https://github.com/ai-dynamo/frontend-crates/pull/749))

## [0.2.41](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.40...dynamo-multimodal-v0.2.41) - 2026-12-08

### Refactoring

- *(multimodal)* Build each media expansion once ([#751](https://github.com/ai-dynamo/frontend-crates/pull/751))

## [0.2.40](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.39...dynamo-multimodal-v0.2.40) - 2026-12-08

### Features

- *(multimodal)* Add Gemma 4 image preprocessing (DIS-3637) ([#747](https://github.com/ai-dynamo/frontend-crates/pull/747))

## [0.2.39](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.38...dynamo-multimodal-v0.2.39) - 2026-12-08

### Features

- *(multimodal)* Add LLaVA-NeXT image preprocessing (DIS-3638) ([#707](https://github.com/ai-dynamo/frontend-crates/pull/707))

## [0.2.38](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.37...dynamo-multimodal-v0.2.38) - 2026-12-08

### Features

- *(multimodal)* Add Nemotron 3 Nano Omni image token accounting (DIS-3636) ([#712](https://github.com/ai-dynamo/frontend-crates/pull/712))

## [0.2.37](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.36...dynamo-multimodal-v0.2.37) - 2026-12-07

### Features

- *(multimodal)* Serve Muse Spark video, audio and expanded spans (DIS-3639) ([#729](https://github.com/ai-dynamo/frontend-crates/pull/729))

## [0.2.36](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.35...dynamo-multimodal-v0.2.36) - 2026-12-07

### Features

- *(multimodal)* Add Phi-3 and Phi-3.5 Vision image preprocessing ([#708](https://github.com/ai-dynamo/frontend-crates/pull/708))

## [0.2.35](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.34...dynamo-multimodal-v0.2.35) - 2026-12-07

### Features

- *(multimodal)* Add `ProcessorSpec::model_facts` ([#685](https://github.com/ai-dynamo/frontend-crates/pull/685))

## [0.2.34](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.33...dynamo-multimodal-v0.2.34) - 2026-12-07

### Features

- *(multimodal)* Check the Pillow release of each parity table ([#684](https://github.com/ai-dynamo/frontend-crates/pull/684))

## [0.2.33](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.32...dynamo-multimodal-v0.2.33) - 2026-12-07

### Bug fixes

- *(multimodal)* Read processor files in the transformers v5 order ([#709](https://github.com/ai-dynamo/frontend-crates/pull/709))

## [0.2.32](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.31...dynamo-multimodal-v0.2.32) - 2026-12-04

### Features

- *(multimodal)* Add Qwen4-35B-A3B image and video preprocessing ([#730](https://github.com/ai-dynamo/frontend-crates/pull/730))

## [0.2.31](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.30...dynamo-multimodal-v0.2.31) - 2026-12-03

### Bug fixes

- *(multimodal)* Decode WebP with libwebp to match Pillow ([#692](https://github.com/ai-dynamo/frontend-crates/pull/692))

## [0.2.30](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.29...dynamo-multimodal-v0.2.30) - 2026-12-02

### Features

- *(multimodal)* Add Llama 4 image preprocessing ([#706](https://github.com/ai-dynamo/frontend-crates/pull/706))

## [0.2.29](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.28...dynamo-multimodal-v0.2.29) - 2026-12-02

### Features

- *(multimodal)* Add LLaVA-1.5 image preprocessing ([#705](https://github.com/ai-dynamo/frontend-crates/pull/705))

## [0.2.28](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.27...dynamo-multimodal-v0.2.28) - 2026-12-02

### Features

- *(multimodal)* Add Kimi-K2.5 and Qwen3-Omni image preprocessing ([#691](https://github.com/ai-dynamo/frontend-crates/pull/691))

## [0.2.27](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.26...dynamo-multimodal-v0.2.27) - 2026-12-02

### Features

- *(multimodal)* Decode 16-bit PNG samples as Pillow does ([#686](https://github.com/ai-dynamo/frontend-crates/pull/686))

### Performance

- *(multimodal)* Reduce FFT and PCM overhead in audio preprocessing ([#695](https://github.com/ai-dynamo/frontend-crates/pull/695))

## [0.2.26](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.25...dynamo-multimodal-v0.2.26) - 2026-12-01

### Features

- *(multimodal)* Add Inkling image preprocessing ([#680](https://github.com/ai-dynamo/frontend-crates/pull/680))

## [0.2.25](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.24...dynamo-multimodal-v0.2.25) - 2026-12-01

### Features

- *(multimodal)* Explain each parity difference once, per model ([#683](https://github.com/ai-dynamo/frontend-crates/pull/683))
- *(multimodal)* Add Muse Spark Omni image preprocessing ([#681](https://github.com/ai-dynamo/frontend-crates/pull/681))

## [0.2.24](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.23...dynamo-multimodal-v0.2.24) - 2026-12-01

### Features

- *(multimodal)* Map HF image processor classes to their resize kernel ([#682](https://github.com/ai-dynamo/frontend-crates/pull/682))

## [0.2.23](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.22...dynamo-multimodal-v0.2.23) - 2026-12-01

### Features

- *(multimodal)* Add DeepSeek-V4.1 image preprocessing ([#679](https://github.com/ai-dynamo/frontend-crates/pull/679))

## [0.2.22](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.21...dynamo-multimodal-v0.2.22) - 2026-11-24

### Features

- *(multimodal)* Add bilinear resize that mirrors torch AVX2 dispatch (DIS-3550) ([#652](https://github.com/ai-dynamo/frontend-crates/pull/652))

## [0.2.21](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.20...dynamo-multimodal-v0.2.21) - 2026-11-24

### Features

- *(multimodal)* Add GLM-5.3-Flash video preprocessing (DIS-3548) ([#650](https://github.com/ai-dynamo/frontend-crates/pull/650))

## [0.2.20](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.19...dynamo-multimodal-v0.2.20) - 2026-11-24

### Features

- *(multimodal)* Add Nemotron 3.5 Super VL video preprocessing (DIS-3549) ([#651](https://github.com/ai-dynamo/frontend-crates/pull/651))

## [0.2.19](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.18...dynamo-multimodal-v0.2.19) - 2026-11-24

### Features

- *(multimodal)* Resolve Qwen3.5 and qwen4_exp video from a model dir (DIS-3547) ([#649](https://github.com/ai-dynamo/frontend-crates/pull/649))

## [0.2.18](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.17...dynamo-multimodal-v0.2.18) - 2026-11-24

### Performance

- *(multimodal)* Decode VP8/VP9 key-frame segments in parallel (DIS-3528) ([#643](https://github.com/ai-dynamo/frontend-crates/pull/643))

## [0.2.17](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.16...dynamo-multimodal-v0.2.17) - 2026-11-24

### Performance

- *(multimodal)* Reuse NVDEC decoders between videos (DIS-3529) ([#642](https://github.com/ai-dynamo/frontend-crates/pull/642))
- *(multimodal)* Convert and resize sampled video frames on the pool (DIS-3530) ([#641](https://github.com/ai-dynamo/frontend-crates/pull/641))

## [0.2.16](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.15...dynamo-multimodal-v0.2.16) - 2026-11-24

### Features

- *(multimodal)* Add an experimental Qwen3-ASR profile (DIS-3555) ([#660](https://github.com/ai-dynamo/frontend-crates/pull/660))

## [0.2.15](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.14...dynamo-multimodal-v0.2.15) - 2026-11-20

### Features

- *(multimodal)* Add generic Rust audio preprocessing primitives (DIS-3521) ([#619](https://github.com/ai-dynamo/frontend-crates/pull/619))

## [0.2.14](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.13...dynamo-multimodal-v0.2.14) - 2026-11-19

### Features

- *(multimodal)* Add swscale RGB conversion and torchcodec average_fps ([#562](https://github.com/ai-dynamo/frontend-crates/pull/562))

## [0.2.13](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.12...dynamo-multimodal-v0.2.13) - 2026-11-18

### Features

- *(multimodal)* Add Pixtral image preprocessing for Mistral Large 4 ([#587](https://github.com/ai-dynamo/frontend-crates/pull/587))

## [0.2.12](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.11...dynamo-multimodal-v0.2.12) - 2026-11-18

### Features

- *(multimodal)* Add Nemotron 3.5 Super VL image preprocessing ([#588](https://github.com/ai-dynamo/frontend-crates/pull/588))

## [0.2.11](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.10...dynamo-multimodal-v0.2.11) - 2026-11-18

### Features

- *(multimodal)* Add Qwen3-VL video to the Qwen-VL processor ([#563](https://github.com/ai-dynamo/frontend-crates/pull/563))

## [0.2.10](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.9...dynamo-multimodal-v0.2.10) - 2026-11-17

### Features

- *(multimodal)* Add Kimi K3 image preprocessing ([#589](https://github.com/ai-dynamo/frontend-crates/pull/589))

## [0.2.9](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.8...dynamo-multimodal-v0.2.9) - 2026-11-17

### Features

- *(multimodal)* One parity table per model with an HF baseline ([#594](https://github.com/ai-dynamo/frontend-crates/pull/594))

## [0.2.8](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.7...dynamo-multimodal-v0.2.8) - 2026-11-17

### Features

- *(multimodal)* Add RGBA decode and a decode parity table ([#593](https://github.com/ai-dynamo/frontend-crates/pull/593))

## [0.2.7](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.6...dynamo-multimodal-v0.2.7) - 2026-11-13

### Features

- *(multimodal)* Add PyTorch's float32 antialias bilinear resize ([#561](https://github.com/ai-dynamo/frontend-crates/pull/561))

## [0.2.6](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.5...dynamo-multimodal-v0.2.6) - 2026-11-06

### Performance

- *(multimodal)* Decode GLM alpha images once ([#569](https://github.com/ai-dynamo/frontend-crates/pull/569))

## [0.2.5](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.4...dynamo-multimodal-v0.2.5) - 2026-11-06

### Features

- *(multimodal)* Add GLM-5.3-Flash image preprocessing ([#564](https://github.com/ai-dynamo/frontend-crates/pull/564))

## [0.2.4](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.3...dynamo-multimodal-v0.2.4) - 2026-10-27

### Bug fixes

- Preserve numeric tool arguments across parsers ([#339](https://github.com/ai-dynamo/frontend-crates/pull/339))

## [0.2.3](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.2...dynamo-multimodal-v0.2.3) - 2026-10-22

### Bug fixes

- *(multimodal)* Clearer NVDEC errors and docs; test the libvpx fallback rule ([#443](https://github.com/ai-dynamo/frontend-crates/pull/443))

## [0.2.2](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.1...dynamo-multimodal-v0.2.2) - 2026-10-20

### Features

- *(multimodal)* Add GLM-5.3-Flash image token planning ([#412](https://github.com/ai-dynamo/frontend-crates/pull/412))

## [0.2.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.2.0...dynamo-multimodal-v0.2.1) - 2026-10-15

### Bug fixes

- *(multimodal)* Reject overflowing Qwen image spec dimensions ([#400](https://github.com/ai-dynamo/frontend-crates/pull/400))

## [0.2.0](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.1.1...dynamo-multimodal-v0.2.0) - 2026-10-14

### Features

- *(multimodal)* Decode video on NVIDIA GPUs through NVDEC ([#378](https://github.com/ai-dynamo/frontend-crates/pull/378))

## [0.1.1](https://github.com/ai-dynamo/frontend-crates/compare/dynamo-multimodal-v0.1.0...dynamo-multimodal-v0.1.1) - 2026-10-13

### Features

- *(multimodal)* Expose opt-in EXIF-transposed image APIs ([#401](https://github.com/ai-dynamo/frontend-crates/pull/401))
- *(multimodal)* Register DSV4.1 metadata-only prompt planning ([#402](https://github.com/ai-dynamo/frontend-crates/pull/402))
- *(multimodal)* Add MediaFetcher, a protected http(s)/data: media fetcher ([#374](https://github.com/ai-dynamo/frontend-crates/pull/374))
- *(multimodal)* Add per-request video sampling and pixel-budget options ([#369](https://github.com/ai-dynamo/frontend-crates/pull/369))
- *(multimodal)* Add DSV4.1 image geometry planner ([#372](https://github.com/ai-dynamo/frontend-crates/pull/372))
- *(multimodal)* Add VideoFrames and JPEG encoding of sampled frames ([#373](https://github.com/ai-dynamo/frontend-crates/pull/373))
