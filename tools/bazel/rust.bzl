"""One owner for workspace Rust targets; Cargo manifests remain the dependency authority."""

load("@crates//:crates.bzl", "aliases", "all_crate_deps")
load("@rules_rust//rust:defs.bzl", "rust_binary", "rust_doc_test", "rust_library", "rust_test")
load(":libtest.bzl", "configured_rust_test")

def _workspace_test(name, per_crate_rustc_flags, shard_count, **kwargs):
    if not per_crate_rustc_flags and shard_count <= 1 and not kwargs.get("args"):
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
        bazel_path = None,
        deps = [],
        dev_deps = [],
        main_only = False,
        test_compile_data = {},
        test_binaries = {},
        test_binary_env = {},
        explicit_tests = {},
        rustc_flags = [],
        per_crate_rustc_flags = [],
        unit_size = "medium",
        suffix = "",
        crate_features = [],
        separate_library = False,
        test_sizes = {},
        test_shards = {},
        tests = None,
        test_exclude = [],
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
        crate_deps_exclude = [],
        test_deps_exclude = {},
        library_visibility = None):
    """Build one Cargo package at `path` as `//:<path with _><suffix>` plus its tests.

    Binaries and tests follow Cargo auto-discovery: `src/bin/*.rs`, `tests/*.rs`,
    and `tests/<dir>/main.rs`. `explicit_tests` maps each `[[test]]` name in the
    package's Cargo.toml to its path; a pytest keeps the two lists equal.
    A call with `suffix` builds a variant: only the listed `tests` (None means
    all), except `test_exclude`, run with `test_args`, `test_env`, and `test_data`.
    A variant with `crate_features` or `separate_library` compiles its own
    library; otherwise it reuses the default one.
    Binaries belong to the default variant only: `src/bin/*.rs`, plus `binaries`
    for `[[bin]]` entries with an explicit path (name -> path under the package).
    `test_binary_env` maps Cargo binary names to Bazel targets for integration tests.
    `compile_data` lists files the library embeds with include_str!.

    `path` identifies the Cargo workspace path and dependency metadata. `bazel_path`
    identifies source paths relative to the BUILD package; it defaults to `path`.
    """
    base = path.replace("/", "_")
    source_path = path if bazel_path == None else bazel_path
    source_prefix = source_path + "/" if source_path else ""
    library_visibility_args = {}
    if library_visibility != None:
        library_visibility_args["visibility"] = library_visibility
    name = base + suffix
    environment = {"CARGO_MANIFEST_DIR": path}

    def crate_deps(**kwargs):
        return all_crate_deps(package_name = path, **kwargs)

    def crate_aliases(**kwargs):
        return aliases(package_name = path, **kwargs)

    excluded_crate_deps = {str(dep): True for dep in crate_deps_exclude}
    all_normal_deps = deps + crate_deps(normal = True)
    normal = [dep for dep in all_normal_deps if str(dep) not in excluded_crate_deps]
    normal_aliases = {
        alias: dep
        for alias, dep in crate_aliases().items()
        if str(dep) not in excluded_crate_deps
    }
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

    fixtures = native.glob([source_prefix + "tests/fixtures/**", source_prefix + "tests/data/**"], allow_empty = True) if include_package_fixtures else []
    support = native.glob([source_prefix + "tests/support/**", source_prefix + "tests/common/**"], allow_empty = True)

    library = ":" + (name if crate_features or separate_library or not suffix else base)
    if library == ":" + name:
        _library(main_only)(
            name = name,
            crate_name = crate_name,
            crate_root = source_prefix + ("src/main.rs" if main_only else "src/lib.rs"),
            srcs = native.glob([source_prefix + "src/**/*.rs"], exclude = [source_prefix + "src/bin/**"]),
            edition = "2024",
            crate_features = crate_features,
            rustc_flags = rustc_flags,
            aliases = normal_aliases,
            deps = normal,
            proc_macro_deps = macros,
            rustc_env = environment,
            rustc_env_files = cargo_env_files,
            compile_data = compile_data,
            **library_visibility_args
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
            source.removeprefix(source_prefix + "src/bin/").removesuffix(".rs"): source
            for source in native.glob([source_prefix + "src/bin/*.rs"], allow_empty = True)
        }
        for binary, source in (discovered | {name: source_prefix + file for name, file in binaries.items()}).items():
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
    shared = native.glob([source_prefix + "tests/common/**/*.rs", source_prefix + "tests/support/**/*.rs"], allow_empty = True)
    roots = {}
    for source in native.glob([source_prefix + "tests/*.rs"], allow_empty = True):
        roots[source.removeprefix(source_prefix + "tests/").removesuffix(".rs")] = (source, [])
    standalone = [source_prefix + source for source in explicit_tests.values()]
    for source in native.glob([source_prefix + "tests/*/main.rs"], allow_empty = True):
        directory = source.removesuffix("/main.rs")
        roots[directory.removeprefix(source_prefix + "tests/")] = (
            source,
            native.glob([directory + "/**/*.rs"], exclude = standalone),
        )
    for test, relative in explicit_tests.items():
        roots[test] = (source_prefix + relative, [])
    for test, (source, local) in roots.items():
        if test in test_exclude:
            continue
        if tests != None and test not in tests:
            continue
        children = test_binaries.get(test, [])
        binary_env_aliases = test_binary_env.get(test, {})
        binary_env = {"CARGO_BIN_EXE_" + child: "$(rootpath :" + child + ")" for child in children}
        binary_env.update({
            "CARGO_BIN_EXE_" + binary: "$(rootpath :" + target + ")"
            for binary, target in binary_env_aliases.items()
        })
        child_targets = [":" + child for child in children]
        binary_targets = [":" + target for target in binary_env_aliases.values()]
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
            data = fixtures + test_data + test_data_by_test.get(test, []) + child_targets + binary_targets,
            args = test_args,
            env = test_env | test_env_by_test.get(test, {}),
            rustc_env = environment | binary_env,
            rustc_env_files = cargo_env_files,
        )

def _library(main_only):
    return rust_binary if main_only else rust_library
