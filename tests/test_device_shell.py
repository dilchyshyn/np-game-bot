"""Persistent shell for taps and swipes, tested on a local `sh` (no phone)."""
import pytest

from bot.device import DeviceError, Shell


def test_commands_are_waited_for_and_return_their_exit_code():
    sh = Shell(["sh"])
    assert sh.run("true") == 0
    assert sh.run("false") == 1
    assert sh.run("echo hello; true") == 0                 # other output is skipped
    sh.close()


def test_a_dead_shell_is_reopened_before_the_next_command():
    sh = Shell(["sh"])
    assert sh.run("true") == 0
    sh.p.kill()
    sh.p.wait()
    assert sh.run("true") == 0
    sh.close()


def test_no_reply_is_an_error_not_a_repeat():
    sh = Shell(["sh"])
    with pytest.raises(DeviceError):
        sh.run("sleep 2", timeout=0.3)
    sh.close()


def test_shell_ending_mid_command_is_an_error():
    sh = Shell(["sh"])
    with pytest.raises(DeviceError):
        sh.run("exit 3")


def test_swipes_start_away_from_the_back_gesture_edges():
    from bot.device import safe_swipe_points
    W, P = 1220, 116
    # horizontal swap with the outer left cell: start on the inner cell
    a, b = safe_swipe_points((95, 1500), (211, 1500), W, P)
    assert a == (211, 1500) and b == (95, 1500)
    # vertical swap in the outer right column: both points shifted inwards, direction kept
    a, b = safe_swipe_points((1127, 1500), (1127, 1616), W, P)
    assert a[0] == b[0] < 1127 - 30 and a[1] == 1500 and b[1] == 1616
    # in the middle nothing changes; a tap stays a tap
    assert safe_swipe_points((600, 1500), (716, 1500), W, P) == ((600, 1500), (716, 1500))
    assert safe_swipe_points((95, 1500), (95, 1500), W, P) == ((95, 1500), (95, 1500))
