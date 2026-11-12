from bot.main import wait_confirm


def test_confirm_file_means_go_and_is_consumed(tmp_path):
    go = tmp_path / "go"
    go.write_text("")
    assert wait_confirm(go, lambda: False) == "go"
    assert not go.exists()


def test_confirm_file_with_q_quits(tmp_path):
    go = tmp_path / "go"
    go.write_text("q\n")
    assert wait_confirm(go, lambda: False) == "quit"


def test_board_changing_twice_is_a_player_move(tmp_path):
    assert wait_confirm(tmp_path / "go", lambda: True) == "player"
