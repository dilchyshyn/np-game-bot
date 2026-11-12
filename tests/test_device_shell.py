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
