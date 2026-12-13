"""One owner for workspace Rust targets; Cargo manifests remain the dependency authority."""

load("@crates//:crates.bzl", "aliases", "all_crate_deps")
load("@rules_rust//rust:defs.bzl", "rust_binary", "rust_doc_test", "rust_library", "rust_test")
load(":libtest.bzl", "configured_rust_test")

def _workspace_test(name, per_crate_rustc_flags, shard_count, **kwargs):
    if not per_crate_rustc_flags and shard_count <= 1:
        rust_test(name = name, **kwargs)
        return
    binary = name + "_binary"
    rust_test(name = binary, tags = ["manual"], **kwargs)
    configured_rust_test(
        name = name,
        binary = ":" + binary,
        size = kwargs["size"],
        shard_count = shard_count,
        args = kwargs.get("args", []),
        per_crate_rustc_flags = per_crate_rustc_flags,
    )

def workspace_crate(
        path,
        crate_name,
        deps = [],
        dev_deps = [],
        main_only = False,
        test_compile_data = {},
        test_binaries = {},
        explicit_tests = {},
        rustc_flags = [],
        per_crate_rustc_flags = [],
        unit_size = "medium",
        suffix = "",
        crate_features = [],
        test_sizes = {},
        test_shards = {},
        tests = None,
        unit_test = True,
        doc_test = True,
        test_args = [],
        test_env = {},
        test_env_by_test = {},
        test_data = [],
        test_data_by_test = {},
        compile_data = [],
        cargo_env_files = [],
        include_package_fixtures = True,
        unit_args = [],
        binaries = {},
        test_deps_exclude = {}):
    """Build one Cargo package at `path` as `//:<path with _><suffix>` plus its tests.

    Binaries and tests follow Cargo auto-discovery: `src/bin/*.rs`, `tests/*.rs`,
    and `tests/<dir>/main.rs`. `explicit_tests` maps each `[[test]]` name in the
    package's Cargo.toml to its path; a pytest keeps the two lists equal.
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
    environment = {"CARGO_MANIFEST_DIR": path}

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

    fixtures = native.glob([path + "/tests/fixtures/**", path + "/tests/data/**"], allow_empty = True) if include_package_fixtures else []
    support = native.glob([path + "/tests/support/**", path + "/tests/shared/**", path + "/tests/common/**"], allow_empty = True)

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
            rustc_env_files = cargo_env_files,
            compile_data = compile_data,
        )
    if unit_test:
        _workspace_test(
            name = name + "_unit_test",
            per_crate_rustc_flags = per_crate_rustc_flags,
            size = unit_size,
            shard_count = test_shards.get("unit_test", 1),
            crate = library,
            crate_features = crate_features,
            rustc_flags = rustc_flags,
            deps = deps_for_test("unit_test"),
            proc_macro_deps = test_macros,
            aliases = aliases_for_test("unit_test"),
            compile_data = fixtures + support + compile_data + test_compile_data.get("unit_test", []),
            data = fixtures + test_data_by_test.get("unit_test", []),
            args = unit_args,
            env = test_env_by_test.get("unit_test", {}),
            rustc_env = environment,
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
                compile_data = fixtures + support + compile_data,
                data = fixtures + test_data_by_test.get(binary_test_name, []),
                env = test_env_by_test.get(binary_test_name, {}),
                rustc_env = environment,
            )
    if doc_test and not main_only:
        rust_doc_test(
            name = name + "_doc_test",
            crate = library,
            deps = normal + deps_for_test("doc_test"),
            proc_macro_deps = test_macros,
            # Doctest subprocesses need workspace rlibs from the runfiles root
            # to resolve transitive workspace-crate metadata.
            rustdoc_flags = ["-Ldependency=."],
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
        if tests != None and test not in tests:
            continue
        children = test_binaries.get(test, [])
        _workspace_test(
            name = name + "_" + test,
            per_crate_rustc_flags = per_crate_rustc_flags,
            size = test_sizes.get(test, "medium"),
            shard_count = test_shards.get(test, 1),
            crate_name = test,
            crate_root = source,
            srcs = depset([source] + local + shared).to_list(),
            edition = "2024",
            crate_features = crate_features,
            deps = [library] + normal + deps_for_test(test),
            proc_macro_deps = macros + test_macros,
            aliases = aliases_for_test(test),
            compile_data = fixtures + support + test_compile_data.get(test, []),
            data = fixtures + test_data + test_data_by_test.get(test, []) + [":" + child for child in children],
            args = test_args,
            env = test_env | test_env_by_test.get(test, {}),
            rustc_env = environment | {"CARGO_BIN_EXE_" + child: "$(rootpath :" + child + ")" for child in children},
            rustc_env_files = cargo_env_files,
        )

def _library(main_only):
    return rust_binary if main_only else rust_library
