load("@rules_python//python:defs.bzl", "py_test")

_PYTEST_DEPS = [
    "@pypi//execnet:pkg",
    "@pypi//pygments:pkg",
    "@pypi//pytest:pkg",
    "@pypi//pytest_xdist:pkg",
    "@pypi//pyyaml:pkg",
]

def conformance_pytest_targets(family_inputs):
    fixture_targets = []
    py_test(
        name = "fixture_cross_family",
        srcs = ["utils/tests/bazel_pytest.py"],
        main = "utils/tests/bazel_pytest.py",
        args = ["--include-history", "--cross-family-only"],
        data = [
            ":pytest_sources",
            ":common_fixtures",
            ":history_fixtures",
            ":cross_family_inputs",
            "//:conformance_test_inputs",
            "//:ci_job_inputs",
            "//:conformance_job_inputs",
            "//tools/bazel:scope_inputs",
        ],
        shard_count = 8,
        deps = _PYTEST_DEPS,
        size = "large",
    )
    fixture_targets.append(":fixture_cross_family")

    families = sorted(family_inputs.keys())
    for family in families:
        native.filegroup(
            name = family + "_inputs",
            srcs = family_inputs[family],
        )
        py_test(
            name = "fixture_" + family,
            srcs = ["utils/tests/bazel_pytest.py"],
            main = "utils/tests/bazel_pytest.py",
            args = ["--include-history", "--family=" + family],
            data = [
                ":pytest_sources",
                ":common_fixtures",
                ":history_fixtures",
                ":" + family + "_inputs",
                "//:conformance_test_inputs",
            ],
            deps = _PYTEST_DEPS,
            size = "large",
        )
        fixture_targets.append(":fixture_" + family)

    py_test(
        name = "bazel_fixture_inventory",
        srcs = ["utils/tests/bazel_pytest.py"],
        main = "utils/tests/bazel_pytest.py",
        args = ["--emit-fixture-inventory"],
        data = [
            ":pytest_sources",
            ":common_fixtures",
            ":history_fixtures",
            ":cross_family_inputs",
            "//:conformance_test_inputs",
        ] + fixture_targets,
        deps = _PYTEST_DEPS,
        size = "large",
    )
