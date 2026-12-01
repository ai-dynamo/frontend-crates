"""One owner for workspace Rust targets; Cargo manifests remain the dependency authority."""

load("@crates//:crates.bzl", "aliases", "all_crate_deps")
load("@rules_rust//cargo:defs.bzl", "cargo_toml_env_vars")
load("@rules_rust//rust:defs.bzl", "rust_binary", "rust_doc_test", "rust_library", "rust_test")

def workspace_crate(
        path,
        crate_name,
        deps = [],
        dev_deps = [],
        main_only = False,
        test_compile_data = {},
        test_binaries = {},
        rustc_flags = [],
        unit_size = "medium",
        suffix = "",
        crate_features = [],
        test_sizes = {},
        tests = None,
        unit_test = True,
        doc_test = True,
        test_args = [],
        test_env = {},
        test_data = [],
        compile_data = [],
        binaries = {},
        test_deps_exclude = {}):
    """Build one Cargo package at `path` as `//:<path with _><suffix>` plus its tests.

    Binaries and tests follow Cargo auto-discovery: `src/bin/*.rs` and `tests/*.rs`.
    A call with `suffix` builds a variant: only the listed `tests` (None means
    all), run with `test_args`, `test_env`, and `test_data`. A variant with
    `crate_features` compiles its own library; otherwise it reuses the default one.
    Binaries belong to the default variant only: `src/bin/*.rs`, plus `binaries`
    for `[[bin]]` entries with an explicit path (name -> path under the package).
    `compile_data` lists files the library embeds with include_str!.

    All packages share the root BUILD file, so `path` replaces the Bazel package
    for source globs, Cargo dependency lookup, and CARGO_MANIFEST_DIR.
    """
    base = path.replace("/", "_")
    name = base + suffix
    env_files = [":" + name + "_cargo_env"]
    environment = {"CARGO_MANIFEST_DIR": path}
    manifests = [path + "/Cargo.toml", "Cargo.toml"]
    cargo_toml_env_vars(name = name + "_cargo_env", src = path + "/Cargo.toml", workspace = "Cargo.toml")

    def crate_deps(**kwargs):
        return all_crate_deps(package_name = path, **kwargs)

    def crate_aliases(**kwargs):
        return aliases(package_name = path, **kwargs)

    normal = deps + crate_deps(normal = True)
    macros = crate_deps(proc_macro = True)
    test_deps = dev_deps + crate_deps(normal_dev = True)
    test_macros = crate_deps(proc_macro_dev = True)
    test_aliases = crate_aliases(normal_dev = True, proc_macro_dev = True)

    def deps_for_test(test):
        excluded = test_deps_exclude.get(test, [])
        return [dep for dep in test_deps if dep not in excluded]

    def aliases_for_test(test):
        excluded = test_deps_exclude.get(test, [])
        return {alias: dep for alias, dep in test_aliases.items() if dep not in excluded}

    fixtures = native.glob([path + "/tests/fixtures/**", path + "/tests/data/**"], allow_empty = True)
    support = native.glob([path + "/tests/support/**", path + "/tests/common/**"], allow_empty = True)

    library = ":" + (name if crate_features or not suffix else base)
    if library == ":" + name:
        _library(main_only)(
            name = name,
            crate_name = crate_name,
            crate_root = path + ("/src/main.rs" if main_only else "/src/lib.rs"),
            srcs = native.glob([path + "/src/**/*.rs"], exclude = [path + "/src/bin/**"]),
            edition = "2024",
            crate_features = crate_features,
            rustc_flags = rustc_flags,
            aliases = crate_aliases(),
            deps = normal,
            proc_macro_deps = macros,
            rustc_env = environment,
            rustc_env_files = env_files,
            compile_data = manifests + compile_data,
        )
    if unit_test:
        rust_test(
            name = name + "_unit_test",
            size = unit_size,
            crate = library,
            crate_features = crate_features,
            rustc_flags = rustc_flags,
            deps = deps_for_test("unit_test"),
            proc_macro_deps = test_macros,
            aliases = aliases_for_test("unit_test"),
            compile_data = manifests + fixtures + support + compile_data,
            data = fixtures,
            rustc_env = environment,
            rustc_env_files = env_files,
        )
    if not suffix:
        discovered = {
            source.removeprefix(path + "/src/bin/").removesuffix(".rs"): source
            for source in native.glob([path + "/src/bin/*.rs"], allow_empty = True)
        }
        for binary, source in (discovered | {name: path + "/" + file for name, file in binaries.items()}).items():
            binary_deps = [":" + name] + normal
            binary_test_name = binary + "_unit_test"
            rust_binary(
                name = binary,
                crate_root = source,
                srcs = [source],
                edition = "2024",
                deps = binary_deps,
                proc_macro_deps = macros,
                aliases = crate_aliases(),
                rustc_env = environment,
                rustc_env_files = env_files,
            )
            rust_test(
                name = binary_test_name,
                crate_name = binary.replace("-", "_"),
                crate_root = source,
                srcs = [source],
                edition = "2024",
                deps = binary_deps + test_deps,
                proc_macro_deps = macros + test_macros,
                aliases = crate_aliases() | test_aliases,
                compile_data = manifests + fixtures + support + compile_data,
                data = fixtures,
                rustc_env = environment,
                rustc_env_files = env_files,
            )
    if doc_test and not main_only:
        rust_doc_test(
            name = name + "_doc_test",
            crate = library,
            deps = deps_for_test("doc_test"),
            proc_macro_deps = test_macros,
        )
    for source in native.glob([path + "/tests/*.rs"], allow_empty = True):
        test = source.removeprefix(path + "/tests/").removesuffix(".rs")
        if tests != None and test not in tests:
            continue
        children = test_binaries.get(test, [])
        rust_test(
            name = name + "_" + test,
            size = test_sizes.get(test, "medium"),
            crate_name = test,
            crate_root = source,
            srcs = [source] + native.glob([path + "/tests/common/**/*.rs", path + "/tests/support/**/*.rs"], allow_empty = True),
            edition = "2024",
            crate_features = crate_features,
            deps = [library] + normal + deps_for_test(test),
            proc_macro_deps = macros + test_macros,
            aliases = aliases_for_test(test),
            compile_data = manifests + fixtures + support + test_compile_data.get(test, []),
            data = fixtures + test_data + [":" + child for child in children],
            args = test_args,
            env = test_env,
            rustc_env = environment | {"CARGO_BIN_EXE_" + child: "$(rootpath :" + child + ")" for child in children},
            rustc_env_files = env_files,
        )

def _library(main_only):
    return rust_binary if main_only else rust_library

def _toolchain_tool_impl(ctx):
    toolchain = ctx.toolchains["@rules_rust//rust:toolchain_type"]
    tool = {"cargo": toolchain.cargo, "rustc": toolchain.rustc}[ctx.attr.tool]
    return [DefaultInfo(files = depset([tool]), runfiles = ctx.runfiles(transitive_files = toolchain.rustc_lib))]

# Exposes the registered toolchain's cargo or rustc, so Cargo-only checks use
# the same pinned Rust as every Bazel build.
toolchain_tool = rule(
    implementation = _toolchain_tool_impl,
    attrs = {"tool": attr.string(values = ["cargo", "rustc"], mandatory = True)},
    toolchains = ["@rules_rust//rust:toolchain_type"],
)
