import numpy as np
import pytest

from ai_guardian.screen import AppMonitor, Blocklist, ScreenAnalyser
from ai_guardian.synthetic import _desktop


def test_typing_is_not_a_switch_but_a_new_layout_is():
    screen = ScreenAnalyser()
    assert screen.update(_desktop(1, 0, 0)) == {"screen_change": 0.0, "screen_switch": 0.0}
    typing = screen.update(_desktop(1, 0, 9))
    assert typing["screen_switch"] == 0 and typing["screen_change"] < 0.1
    white, black = np.full((90, 160, 3), 240, np.uint8), np.full((90, 160, 3), 20, np.uint8)
    screen.update(white)
    assert screen.update(black)["screen_switch"] == 1


def test_default_blocklist_matching():
    blocklist = Blocklist.load()
    assert blocklist.match_process("AnyDesk.exe") == "anydesk"
    assert blocklist.match_process("obscure-tool") is None  # no substring matches
    assert blocklist.match_title("ChatGPT - Firefox") == "chatgpt"
    assert blocklist.match_title("Discordance theory.pdf") is None


def test_custom_blocklist_validation(tmp_path):
    path = tmp_path / "b.yml"
    path.write_text("processes: [Calc]\n")
    assert Blocklist.load(path) == Blocklist(("calc",), ())
    path.write_text("processes: calc\n")
    with pytest.raises(ValueError):
        Blocklist.load(path)


def test_monitor_reports_changes_once_and_only_blocked_names():
    state = {"processes": {"python"}, "window": "Exam"}
    monitor = AppMonitor(
        Blocklist(("discord",), ("chatgpt",)),
        lambda: state["processes"], lambda: state["window"],
    )
    assert monitor.poll() == []
    state.update(processes={"python", "Discord.exe"}, window="ChatGPT - private title")
    events = monitor.poll()
    assert [e["type"] for e in events] == ["window_change", "blocked_app", "blocked_app"]
    assert "private title" not in str(events)
    assert monitor.poll() == []
    state.update(processes={"python"}, window="Exam")
    assert [e["type"] for e in monitor.poll()] == ["window_change", "app_clear"]


def test_real_process_listing():
    pytest.importorskip("psutil")
    from ai_guardian.screen.monitor import running_processes

    assert running_processes()
