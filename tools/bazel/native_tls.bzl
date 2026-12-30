"""Check the normal dependency graph of the native-TLS multimodal library."""

load("@rules_rust//rust:defs.bzl", "rust_common")

def _native_tls_graph_test_impl(ctx):
    crates = ctx.attr.crate[rust_common.dep_info].transitive_crates.to_list()
    names = {crate.name: True for crate in crates}
    if "native_tls" not in names:
        fail("multimodal unexpectedly has no native-tls dependency")
    unexpected = [name for name in ["ring", "rustls"] if name in names]
    if unexpected:
        fail("native-TLS multimodal links " + ", ".join(unexpected))
    output = ctx.actions.declare_file(ctx.label.name)
    ctx.actions.write(output, "#!/bin/sh\nexit 0\n", is_executable = True)
    return [DefaultInfo(executable = output)]

native_tls_graph_test = rule(
    implementation = _native_tls_graph_test_impl,
    test = True,
    attrs = {"crate": attr.label(mandatory = True, providers = [rust_common.dep_info])},
)
