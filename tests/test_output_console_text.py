# pyright: strict
"""Direct tests for the console text formatters: `compact_duration` and `group_highlight`."""

import pytest
from rich.text import Span, Text

from pearlarr.output.console_text import compact_duration, group_highlight


class TestCompactDuration:
    """`compact_duration` covers every magnitude and floors negatives to "0s"."""

    def test_covers_every_magnitude(self) -> None:
        assert compact_duration(4000) == "1h06m"
        assert compact_duration(130) == "2m"
        assert compact_duration(40) == "40s"
        assert compact_duration(-5) == "0s"


class TestGroupHighlight:
    """`group_highlight` colors a torrent name's leading release group, and puts the group first when it doesn't lead."""

    @pytest.mark.parametrize(
        ("name", "group", "plain", "group_span"),
        [
            pytest.param(
                "[GroupA] Frieren S01 1080p.mkv",
                "GroupA",
                "[GroupA] Frieren S01 1080p.mkv",
                Span(1, 7, "cyan"),
                id="leads-in-brackets",
            ),
            pytest.param(
                "Dry.Show.S01.1080p-GroupB",
                "GroupB",
                "[GroupB] Dry.Show.S01.1080p-GroupB",
                Span(1, 7, "cyan"),
                id="at-the-end",
            ),
            # A torrent neither qBittorrent nor its tracker named: the group alone, with a trailing space.
            pytest.param(None, "PrivGrp", "[PrivGrp] ", Span(1, 8, "cyan"), id="no-name"),
        ],
    )
    def test_the_group_leads_in_its_own_color(self, name: str | None, group: str, plain: str, group_span: Span) -> None:
        value = group_highlight(name, group, group_style="cyan", base_style="green")

        assert isinstance(value, Text)
        assert (value.plain, value.spans, value.style) == (plain, [group_span], "green")
