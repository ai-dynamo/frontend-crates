"""Run a Rust test binary with a target-local configuration or Bazel shards."""

load("@rules_rust//rust:defs.bzl", "rust_clippy_aspect")

_RUSTC_FLAGS = str(Label("@rules_rust//rust/settings:per_crate_rustc_flag"))

def _rustc_flags_transition_impl(settings, attr):
    return {_RUSTC_FLAGS: settings[_RUSTC_FLAGS] + attr.per_crate_rustc_flags}

_rustc_flags_transition = transition(
    implementation = _rustc_flags_transition_impl,
    inputs = [_RUSTC_FLAGS],
    outputs = [_RUSTC_FLAGS],
)

def _configured_libtest_impl(ctx):
    binary = ctx.attr.binary[0]
    info = binary[DefaultInfo]
    output = ctx.actions.declare_file(ctx.label.name)
    test_binary = info.files_to_run.executable
    runfiles = info.default_runfiles
    if ctx.attr.shard_count > 1:
        ctx.actions.expand_template(
            template = ctx.file._shard_launcher,
            output = output,
            substitutions = {"%{binary}": test_binary.short_path},
            is_executable = True,
        )
        runfiles = runfiles.merge(ctx.runfiles(files = [test_binary]))
    else:
        ctx.actions.symlink(output = output, target_file = test_binary, is_executable = True)
    return [
        DefaultInfo(executable = output, runfiles = runfiles),
        binary[RunEnvironmentInfo],
        OutputGroupInfo(clippy_checks = binary[OutputGroupInfo].clippy_checks),
    ]

configured_rust_test = rule(
    implementation = _configured_libtest_impl,
    test = True,
    attrs = {
        "binary": attr.label(
            aspects = [rust_clippy_aspect],
            cfg = _rustc_flags_transition,
            mandatory = True,
        ),
        "per_crate_rustc_flags": attr.string_list(mandatory = True),
        "_shard_launcher": attr.label(allow_single_file = True, default = Label(":libtest.sh")),
        "_allowlist_function_transition": attr.label(
            default = "@bazel_tools//tools/allowlists/function_transition_allowlist",
        ),
    },
)
