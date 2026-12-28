"""Expose the runtime library files from a checksum-pinned Debian package."""

def _debian_library_impl(ctx):
    ctx.download_and_extract(ctx.attr.urls, sha256 = ctx.attr.sha256, type = "deb")
    ctx.extract("data.tar.zst", stripPrefix = "usr/lib/x86_64-linux-gnu")
    ctx.file("BUILD.bazel", "exports_files(%r)\n" % ctx.attr.files)

debian_library = repository_rule(
    implementation = _debian_library_impl,
    attrs = {
        "files": attr.string_list(mandatory = True),
        "sha256": attr.string(mandatory = True),
        "urls": attr.string_list(mandatory = True),
    },
)
