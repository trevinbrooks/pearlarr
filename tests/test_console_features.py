# pyright: strict
"""What a console can do, as the live regions and the wait lines read it.

`detect_features` reads a console: whether a live region can be drawn on it, whether it takes color, whether it can
draw the glyphs, and its size. `DetectedFeatures` keeps one reading for a run, shared by the boot and wait regions. The
progress bar and the spinner are drawn straight from a reading.
"""

import io
from dataclasses import dataclass

import pytest
from rich.console import Console

from pearlarr.console_features import ConsoleFeatures, DetectedFeatures, block_bar, detect_features, spinner_name

from .fakes import AsciiStringIO


def _console(
    *, terminal: bool = True, width: int = 100, stream: io.StringIO | None = None, legacy_windows: bool = False
) -> Console:
    return Console(
        file=stream if stream is not None else io.StringIO(),
        force_terminal=terminal,
        legacy_windows=legacy_windows,
        width=width,
        height=30,
    )


def _features(*, can_unicode: bool) -> ConsoleFeatures:
    return ConsoleFeatures(can_redraw=True, can_color=True, can_unicode=can_unicode, width=100, height=30)


@dataclass(frozen=True, slots=True)
class _Situation:
    """Where the console writes: a terminal or not, the terminal's kind and width, and what the stream can encode."""

    terminal: bool = True
    term: str = "xterm-256color"
    width: int = 100
    ascii_only: bool = False
    legacy_windows: bool = False


class TestWhatAConsoleCanDo:
    """`detect_features` by where the console writes."""

    @pytest.mark.parametrize(
        ("situation", "features"),
        [
            pytest.param(
                _Situation(),
                ConsoleFeatures(can_redraw=True, can_color=True, can_unicode=True, width=100, height=30),
                id="a-terminal",
            ),
            pytest.param(
                _Situation(terminal=False),
                ConsoleFeatures(can_redraw=False, can_color=False, can_unicode=True, width=100, height=30),
                id="a-pipe-or-a-file",
            ),
            pytest.param(
                _Situation(term="dumb"),
                ConsoleFeatures(can_redraw=False, can_color=False, can_unicode=True, width=100, height=30),
                id="a-dumb-terminal",
            ),
            pytest.param(
                _Situation(width=40),
                ConsoleFeatures(can_redraw=True, can_color=True, can_unicode=True, width=40, height=30),
                id="a-terminal-40-columns-wide",
            ),
            pytest.param(
                _Situation(width=39),
                ConsoleFeatures(can_redraw=False, can_color=True, can_unicode=True, width=39, height=30),
                id="a-terminal-too-narrow-for-a-live-region",
            ),
            pytest.param(
                _Situation(ascii_only=True),
                ConsoleFeatures(can_redraw=True, can_color=True, can_unicode=False, width=100, height=30),
                id="a-terminal-that-cannot-encode-the-glyphs",
            ),
            pytest.param(
                # A Windows console with no escape-code support. rich keeps its last column free.
                _Situation(legacy_windows=True),
                ConsoleFeatures(can_redraw=True, can_color=True, can_unicode=False, width=99, height=30),
                id="a-legacy-windows-console",
            ),
        ],
    )
    def test_a_console_is_read_for_what_it_can_draw(
        self, monkeypatch: pytest.MonkeyPatch, situation: _Situation, features: ConsoleFeatures
    ) -> None:
        # rich reads the terminal's kind from TERM.
        monkeypatch.setenv("TERM", situation.term)
        stream = AsciiStringIO() if situation.ascii_only else io.StringIO()
        console = _console(
            terminal=situation.terminal,
            width=situation.width,
            stream=stream,
            legacy_windows=situation.legacy_windows,
        )

        assert detect_features(console) == features

    def test_no_console_at_all_can_draw_nothing(self) -> None:
        # Plain and json logs have no rich console.
        assert detect_features(None) == ConsoleFeatures(
            can_redraw=False, can_color=False, can_unicode=False, width=80, height=24
        )


class TestOneReadingForARun:
    """The boot and wait regions share one reading, so a resize mid-run can't send one to lines and leave one live."""

    def test_a_console_resized_mid_run_keeps_its_first_reading(self) -> None:
        readings = DetectedFeatures()
        console = _console(width=100)
        wide = readings.for_console(console)

        console.width = 20

        assert readings.for_console(console) == wide

    def test_the_next_runs_start_reads_the_console_again(self) -> None:
        readings = DetectedFeatures()
        console = _console(width=100)
        readings.for_console(console)
        console.width = 20

        # Each region resets the shared reading at the start of a run.
        readings.reset()
        readings.reset()

        assert readings.for_console(console).width == 20

    def test_another_console_gets_a_reading_of_its_own(self) -> None:
        readings = DetectedFeatures()
        readings.for_console(_console(width=100))

        assert readings.for_console(_console(width=20)).width == 20

    def test_a_lookup_with_no_console_leaves_the_consoles_reading_as_it_was(self) -> None:
        readings = DetectedFeatures()
        console = _console(width=100)
        wide = readings.for_console(console)
        console.width = 20

        assert readings.for_console(None) == detect_features(None)
        assert readings.for_console(console) == wide


class TestWhatIsDrawnFromAReading:
    """The progress bar and the spinner, on a console that draws the glyphs and on one that can't."""

    @pytest.mark.parametrize(
        ("fraction", "can_unicode", "bar"),
        [
            # 12 cells: 28% is 3.36 of them, 30% is 3.6.
            pytest.param(0.28, True, "███░░░░░░░░░", id="blocks"),
            pytest.param(0.30, True, "████░░░░░░░░", id="blocks-past-half-a-cell"),
            pytest.param(0.28, False, "###---------", id="ascii"),
        ],
    )
    def test_a_progress_bar_fills_to_the_nearest_cell_in_cyan(
        self, fraction: float, can_unicode: bool, bar: str
    ) -> None:
        drawn = block_bar(fraction, 12, _features(can_unicode=can_unicode))

        # Two rich texts with the same letters are equal whatever their styles, so the style is compared apart.
        assert (drawn.plain, drawn.style) == (bar, "cyan")

    @pytest.mark.parametrize(
        ("can_unicode", "spinner"),
        [pytest.param(True, "dots", id="unicode"), pytest.param(False, "line", id="ascii")],
    )
    def test_the_spinner_is_one_the_console_can_draw(self, can_unicode: bool, spinner: str) -> None:
        assert spinner_name(_features(can_unicode=can_unicode)) == spinner
