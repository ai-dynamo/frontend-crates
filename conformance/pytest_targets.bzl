load("@rules_python//python:defs.bzl", "py_test")

_PYTEST_DESELECT = [
    # These checks need a checkout .git database or build/download the published
    # v1 parser. The existing non-hermetic conformance lane still runs them.
    "--deselect=conformance/utils/tests/test_capture_preservation.py::test_preserved_history_matches_committed_baseline",
    "--deselect=conformance/utils/tests/test_replay_latest.py::test_latest_v1_replay_matches_committed_yaml",
    "--deselect=conformance/utils/tests/test_ci_plan.py::test_git_facts_cli_output_reuses_release_fingerprint",
    "--deselect=conformance/utils/tests/test_ci_plan.py::test_fixture_tests_are_owned_by_bazel_or_ci_remainder",
]

def conformance_pytest_targets(family_inputs):
    py_test(
        name = "fixture_cross_family",
        srcs = ["utils/tests/bazel_pytest.py"],
        main = "utils/tests/bazel_pytest.py",
        args = ["--include-history", "--cross-family-only"] + _PYTEST_DESELECT,
        data = [":pytest_sources", ":common_fixtures", ":history_fixtures", ":cross_family_inputs"],
        shard_count = 8,
        deps = [
            "@pypi//execnet:pkg",
            "@pypi//pygments:pkg",
            "@pypi//pytest:pkg",
            "@pypi//pytest_xdist:pkg",
            "@pypi//pyyaml:pkg",
        ],
        size = "large",
    )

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
            args = ["--include-history", "--family=" + family] + _PYTEST_DESELECT,
            data = [":pytest_sources", ":common_fixtures", ":" + family + "_inputs"],
            deps = [
                "@pypi//execnet:pkg",
                "@pypi//pygments:pkg",
                "@pypi//pytest:pkg",
                "@pypi//pytest_xdist:pkg",
                "@pypi//pyyaml:pkg",
            ],
            size = "large",
        )
