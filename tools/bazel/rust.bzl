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
        binaries = {},
        explicit_tests = {},
        rustc_flags = [],
        unit_size = "medium",
        feature_tests = {}):
    """Build one Cargo package at `path` as `//:<path with _>` plus its binaries and tests.

    Binaries and tests follow Cargo auto-discovery: `src/bin/*.rs`, `tests/*.rs`,
    and `tests/<dir>/main.rs`. `explicit_tests` maps each `[[test]]` name in the
    package's Cargo.toml to its path; a pytest keeps the two lists equal.
    `feature_tests` maps an integration test to Cargo features; each entry adds
    `<name>_<test>_features`, built against a library compiled with those features.

    All packages share the root BUILD file, so `path` replaces the Bazel package
    for source globs, Cargo dependency lookup, and CARGO_MANIFEST_DIR.
    """
    name = path.replace("/", "_")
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
    fixtures = native.glob([path + "/tests/fixtures/**", path + "/tests/data/**"], allow_empty = True)
    support = native.glob([path + "/tests/support/**", path + "/tests/shared/**", path + "/tests/common/**"], allow_empty = True)

    (rust_binary if main_only else rust_library)(
        name = name,
        crate_name = crate_name,
        crate_root = path + ("/src/main.rs" if main_only else "/src/lib.rs"),
        srcs = native.glob([path + "/src/**/*.rs"], exclude = [path + "/src/bin/**"]),
        edition = "2024",
        rustc_flags = rustc_flags,
        aliases = crate_aliases(),
        deps = normal,
        proc_macro_deps = macros,
        rustc_env = environment,
        rustc_env_files = env_files,
        compile_data = manifests,
    )
    rust_test(
        name = name + "_unit_test",
        size = unit_size,
        crate = ":" + name,
        rustc_flags = rustc_flags,
        deps = test_deps,
        proc_macro_deps = test_macros,
        aliases = test_aliases,
        compile_data = manifests + fixtures + support,
        data = fixtures,
        rustc_env = environment,
        rustc_env_files = env_files,
    )
    discovered = {
        source.removeprefix(path + "/src/bin/").removesuffix(".rs"): source
        for source in native.glob([path + "/src/bin/*.rs"], allow_empty = True)
    }
    for binary, source in (discovered | {name: path + "/" + file for name, file in binaries.items()}).items():
        rust_binary(
            name = binary,
            crate_root = source,
            srcs = [source],
            edition = "2024",
            deps = [":" + name] + normal,
            proc_macro_deps = macros,
            aliases = crate_aliases(),
            rustc_env = environment,
            rustc_env_files = env_files,
        )
    if not main_only:
        rust_doc_test(
            name = name + "_doc_test",
            crate = ":" + name,
            deps = test_deps,
            proc_macro_deps = test_macros,
        )
    for features in {tuple(f): None for f in feature_tests.values()}:
        rust_library(
            name = _variant(name, features),
            crate_name = crate_name,
            crate_root = path + "/src/lib.rs",
            srcs = native.glob([path + "/src/**/*.rs"], exclude = [path + "/src/bin/**"]),
            edition = "2024",
            crate_features = list(features),
            rustc_flags = rustc_flags,
            aliases = crate_aliases(),
            deps = normal,
            proc_macro_deps = macros,
            rustc_env = environment,
            rustc_env_files = env_files,
            compile_data = manifests,
        )
    shared = native.glob([path + "/tests/common/**/*.rs", path + "/tests/support/**/*.rs", path + "/tests/shared/**/*.rs"], allow_empty = True)
    roots = {}
    for source in native.glob([path + "/tests/*.rs"], allow_empty = True):
        roots[source.removeprefix(path + "/tests/").removesuffix(".rs")] = (source, [])
    for source in native.glob([path + "/tests/*/main.rs"], allow_empty = True):
        directory = source.removesuffix("/main.rs")
        roots[directory.removeprefix(path + "/tests/")] = (source, native.glob([directory + "/**/*.rs"]))
    for test, relative in explicit_tests.items():
        source = path + "/" + relative
        directory = source.rpartition("/")[0]
        roots[test] = (source, native.glob([directory + "/**/*.rs"]))
    for test, (source, local) in roots.items():
        children = test_binaries.get(test, [])
        variants = [("", ":" + name, [])]
        if test in feature_tests:
            features = tuple(feature_tests[test])
            variants.append(("_features", ":" + _variant(name, features), list(features)))
        for suffix, library, features in variants:
            rust_test(
                name = name + "_" + test + suffix,
                crate_name = test,
                crate_root = source,
                srcs = depset([source] + local + shared).to_list(),
                edition = "2024",
                crate_features = features,
                deps = [library] + normal + test_deps,
                proc_macro_deps = macros + test_macros,
                aliases = test_aliases,
                compile_data = manifests + fixtures + support + test_compile_data.get(test, []),
                data = fixtures + [":" + child for child in children],
                rustc_env = environment | {"CARGO_BIN_EXE_" + child: "$(rootpath :" + child + ")" for child in children},
                rustc_env_files = env_files,
            )

def _variant(name, features):
    return name + "_" + "_".join([f.replace("-", "_") for f in features])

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
