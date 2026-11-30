# pyright: strict
"""Tests for the Pearlarr CLI's root command.

They cover `--version`, `-h`, a bare command group's help, and the root callback's swap to the OS trust store for TLS.
Each test runs the real CLI through `CliRunner`.
"""

import ssl

import truststore
from typer.testing import CliRunner

from pearlarr.cli import pearlarr_cli


class TestVersionAndHelp:
    """`--version`, `-h`, and a bare subcommand group all succeed instead of erroring.

    The flag prints the package version, `-h` aliases `--help`, and the bare group falls back to its help text.
    """

    def test_version_flag_prints_the_package_version(self) -> None:
        result = CliRunner().invoke(pearlarr_cli, ["--version"])
        assert result.exit_code == 0
        assert result.output.startswith("pearlarr ")

    def test_short_help_alias_works(self) -> None:
        result = CliRunner().invoke(pearlarr_cli, ["-h"])
        assert result.exit_code == 0
        assert "Usage" in result.output

    def test_bare_group_shows_its_help(self) -> None:
        # no_args_is_help: a bare `pearlarr run` teaches instead of erroring opaquely.
        result = CliRunner().invoke(pearlarr_cli, ["run"])
        assert "scheduled" in result.output
        assert "single" in result.output


def test_commands_verify_tls_against_the_os_trust_store() -> None:
    """The root callback swaps `ssl.SSLContext` for truststore's OS-backed one, before any HTTP client builds a context."""

    truststore.extract_from_ssl()  # an earlier command in this process already swapped it in
    try:
        assert CliRunner().invoke(pearlarr_cli, ["paths"]).exit_code == 0
        assert ssl.SSLContext is truststore.SSLContext
    finally:
        truststore.extract_from_ssl()
