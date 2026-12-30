"""Multimodal feature variants and the fixture inputs each test reads."""

load("@rules_rust//cargo:defs.bzl", "cargo_toml_env_vars")
load("@rules_rust//rust:defs.bzl", "rust_binary")
load(":libtest.bzl", "configured_rust_test")
load(":native_tls.bzl", "native_tls_graph_test")
load(":rust.bzl", "workspace_crate")

_FIXTURES = "multimodal/tests/fixtures/"
_LIBVPX = [
    "@multimodal_libvpx//:libvpx.so.9",
    "@multimodal_libvpx//:libvpx.so.9.0.0",
]
_CARGO_ENV = [":multimodal_cargo_env"]

# Cargo's test profile keeps debug assertions and overflow checks; -Copt-level
# alone turns them off.
_OPTIMIZED_TEST_FLAGS = ["-Copt-level=2", "-Cdebug-assertions=yes", "-Coverflow-checks=yes"]

def _fixtures(*patterns):
    return native.glob([_FIXTURES + pattern for pattern in patterns], allow_empty = False)

def _fetch_deps(reqwest):
    return ["@crates//:base64", "@multimodal_feature_deps//:ipnet", "@crates//:tokio", "@crates//:url", reqwest]

def multimodal_tests():
    cargo_toml_env_vars(
        name = "multimodal_cargo_env",
        src = "multimodal/Cargo.toml",
        workspace = "Cargo.toml",
    )
    parity_images = _fixtures("mm_parity/images/**")
    compile_data = {
        "audio_pipeline": _fixtures("audio/log_mel.json", "audio/stereo.*", "audio/vbr-no-duration.mp3"),
        "audio_reference": _fixtures("audio/log_mel.json"),
        "deepseek_v41_geometry": _fixtures("deepseek_v41/geometry.json"),
        "exif_planning": _fixtures("decode/pillow_exif_lossless.rgb", "decode/pillow_raw_exif_*.png"),
        "glm5_next_geometry": _fixtures("glm5_next/geometry.json"),
        "jpeg_decode_alloc": _fixtures("mm_parity/images/gray_90x70.jpg", "mm_parity/images/large_800x600.jpg"),
        "media_file_types": _fixtures("file_types/hf.json"),
        "pixtral_planning": _fixtures("pixtral/geometry.json"),
        "pool_alloc": _fixtures("mm_parity/images/lossy_90x70.webp"),
        "unit_test": _fixtures("decode/**", "hy_v4_vl/config.json", "hy_v4_vl/processor_config.json", "transforms/*.f32le", "video/engine_loader_frames.txt", "video/glm_walk_frames.txt"),
        "video_engine_loader": _fixtures("video_decode/loader_facts.txt"),
        "video_golden": _fixtures("video/qwen3_vl_frames.txt", "video/even_frames_pre_resize.txt", "video/round_f32_frames.txt"),
        "webp_threads": _fixtures("mm_parity/images/lossy_90x70.webp"),
    }
    test_data = {
        "gemma4_video_golden": _fixtures("gemma4_video/**"),
        "glm5_next_pixels": _fixtures("mm_parity/glm-5.3-flash.json") + parity_images,
        "glm5_next_video_golden": _fixtures("glm5_next_video/**"),
        "hy_v4_vl_video_golden": _fixtures("hy_v4_vl_video/**"),
        "inkling2_planning": _fixtures("inkling2/checkpoint.json", "mm_parity/inkling-2-mini.json"),
        "inkling_planning": _fixtures("inkling/checkpoint.json", "mm_parity/inkling-small.json"),
        "kimi_k3_golden": _fixtures("kimi_k3/*.json", "mm_parity/kimi-k3.json") + parity_images,
        "media_file_types": _fixtures("file_types/**"),
        "media_settings": _fixtures("qwen3_vl_video/models/qwen3_5/*.json"),
        "mm_parity": _fixtures("mm_parity/*.json") + parity_images,
        "model_dir_resolution": _fixtures("kimi_k3/family.json", "pixtral/geometry.json", "muse_spark/cases.json", "inkling/checkpoint.json", "inkling2/checkpoint.json", "hy_v4_vl/*.json"),
        "muse_spark_golden": _fixtures("muse_spark/*.json") + parity_images,
        "nemotron_omni_video": _fixtures("nemotron_vl_video/vllm_nano_omni*.json"),
        "nemotron_vl_planning": _fixtures("nemotron_vl/*.json"),
        "nemotron_vl_video_golden": _fixtures("nemotron_vl_video/**"),
        "pixtral_planning": _fixtures("mm_parity/mistral-large-4.json"),
        "pool_exact_output": _fixtures("glm5_next_video/odd_fill/case.json"),
        "qwen3_vl_video_golden": _fixtures("qwen3_vl_video/**"),
        "qwen_vl_golden": _fixtures("mm_parity/qwen2-vl.json") + parity_images,
        "registry_entry": _fixtures(
            "gemma4_video/checkpoints.json",
            "glm5_next_video/short_clip/case.json",
            "hy_v4_vl_video/checkpoints.json",
            "mm_parity/*.json",
            "muse_spark/audio.json",
            "muse_spark/cases.json",
            "nemotron_vl_video/sglang_target_1024_wide/case.json",
            "qwen3_vl_video/models/qwen3_5/*.json",
        ) + parity_images,
        "spec_serialize": _fixtures("**/*.json"),
        "unit_test": _fixtures(
            "decode/**",
            "mm_parity/decode.json",
            "mm_parity/decode_channels.json",
            "mm_parity/decode_channels/**",
            "mm_parity/decode_channels_crate.json",
            "mm_parity/decode_crate.json",
            "glm5_next_video/fps30_3s/case.json",
            "qwen3_vl_video/models/qwen3_5/*.json",
        ) + parity_images,
        "video_golden": _fixtures("video/smart_resize.json"),
    }
    # Keep one Bazel shard per replay group in tests/mm_parity.rs.
    parity_shards = {"mm_parity": 4}
    workspace_crate(
        path = "multimodal",
        crate_name = "dynamo_multimodal",
        crate_features = ["parallel"],
        rustc_flags = _OPTIMIZED_TEST_FLAGS,
        cargo_env_files = _CARGO_ENV,
        include_package_fixtures = False,
        test_compile_data = compile_data,
        test_data_by_test = test_data,
        test_shards = parity_shards,
    )
    runtime_env = {"LD_LIBRARY_PATH": "../" + Label(_LIBVPX[0]).workspace_name}
    video_data = _fixtures("video_decode/**") + _LIBVPX
    workspace_crate(
        path = "multimodal",
        crate_name = "dynamo_multimodal",
        suffix = "_all_features",
        crate_features = ["parallel", "audio", "audio-decode", "video-decode", "fetch", "fetch-native-tls"],
        deps = _fetch_deps("@reqwest_both_tls//:reqwest") + [
            "@multimodal_feature_deps//:matroska-demuxer",
            "@multimodal_feature_deps//:realfft",
            "@multimodal_feature_deps//:rubato",
            "@multimodal_feature_deps//:rustfft",
            "@multimodal_feature_deps//:symphonia",
        ],
        rustc_flags = _OPTIMIZED_TEST_FLAGS,
        cargo_env_files = _CARGO_ENV,
        include_package_fixtures = False,
        test_compile_data = compile_data,
        test_data_by_test = test_data | {
            "armed_pool": video_data,
            "unit_test": test_data["unit_test"] + video_data,
            "video_cpu_only": video_data,
            "video_engine_loader": video_data,
        },
        test_env_by_test = {"armed_pool": runtime_env, "unit_test": runtime_env, "video_cpu_only": runtime_env, "video_engine_loader": runtime_env},
        test_shards = parity_shards,
        doc_test = False,
    )
    for suffix, feature, reqwest in [
        ("_rustls", "fetch", "@crates//:reqwest"),
        ("_native_tls", "fetch-native-tls", "@reqwest_native_tls//:reqwest"),
    ]:
        workspace_crate(
            path = "multimodal",
            crate_name = "dynamo_multimodal",
            suffix = suffix,
            crate_features = ["parallel", feature],
            deps = _fetch_deps(reqwest),
            cargo_env_files = _CARGO_ENV,
            include_package_fixtures = False,
            test_compile_data = compile_data,
            test_data_by_test = test_data,
            tests = [],
            unit_args = ["fetch::"],
            doc_test = False,
        )
    native_tls_graph_test(name = "multimodal_native_tls_graph_test", crate = ":multimodal_native_tls")
    # Ignore the GPU-only video_decode::* cases, as the Cargo lane does.
    configured_rust_test(
        name = "multimodal_ignored_test",
        binary = ":multimodal_all_features_kimi_k3_golden",
        args = ["--ignored"],
        per_crate_rustc_flags = [],
    )
    rust_binary(
        name = "multimodal_audio_preprocess",
        crate_root = "multimodal/examples/audio_preprocess.rs",
        srcs = ["multimodal/examples/audio_preprocess.rs"],
        edition = "2024",
        deps = [":multimodal_all_features", "@crates//:serde", "@crates//:serde_json"],
    )
