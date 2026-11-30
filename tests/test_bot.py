"""Bot search behaviour: iterative deepening, time limits, and position safety."""

import math
import threading
import time

from Engine.chess_bot import MATE_SCORE, Bot
from Engine.chess_engine import Move
from tests.support import all_legal_moves, find_move, load_position, mirror

MIDGAME_FEN = (
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 1"
)
MATE_IN_ONE_FEN = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"
STALEMATE_FEN = "k7/8/1QK5/8/8/8/8/8 b - - 0 1"
KNIGHT_SHUFFLE = [
    ((7, 6), (5, 5)),  # Nf3
    ((0, 6), (2, 5)),  # Nf6
    ((5, 5), (7, 6)),  # Ng1
    ((2, 5), (0, 6)),  # Ng8
]
HORIZON_FEN = "6k1/ppp2ppp/3q4/8/4N3/8/PPPP1PPP/6K1 w - - 0 1"


def test_bot_returns_legal_move_and_restores_position():
    engine = load_position(MIDGAME_FEN)
    clone = engine.clone()
    board_before = [row[:] for row in clone.board_state.board]
    turn_before = clone.white_to_move
    rights_before = clone.castling_right
    phase_before = clone.phase_value

    move = Bot(depth=4, time_limit=0.05).choose_move(clone)

    assert move in all_legal_moves(engine)
    assert clone.board_state.board == board_before
    assert clone.white_to_move is turn_before
    assert clone.castling_right == rights_before
    assert clone.phase_value == phase_before
    assert clone.logs.undo_stack == []
    # The live engine is never touched.
    assert engine.board_state.board == board_before


def test_bot_without_time_limit_finds_mate_in_one():
    engine = load_position(MATE_IN_ONE_FEN)
    board_before = [row[:] for row in engine.board_state.board]

    move = Bot(depth=2).choose_move(engine.clone())

    assert (move.start_sq, move.end_sq) == ((7, 0), (0, 0))  # Ra8#
    assert engine.board_state.board == board_before


def test_bot_returns_none_when_there_are_no_legal_moves():
    engine = load_position(STALEMATE_FEN)

    assert Bot(depth=2).choose_move(engine.clone()) is None


def test_time_limit_is_respected():
    engine = load_position(MIDGAME_FEN)
    board_before = [row[:] for row in engine.board_state.board]

    start = time.monotonic()
    move = Bot(depth=8, time_limit=0.2).choose_move(engine.clone())
    elapsed = time.monotonic() - start

    assert move in all_legal_moves(engine)
    assert elapsed < 3.0
    assert engine.board_state.board == board_before


def test_bot_returns_a_legal_move_when_the_deadline_is_already_gone():
    engine = load_position()
    move = Bot(depth=5, time_limit=0).choose_move(engine.clone())

    assert move in all_legal_moves(engine)


def test_lightweight_mode_applies_and_reverts_without_history_records():
    engine = load_position(MIDGAME_FEN)
    board_before = [row[:] for row in engine.board_state.board]
    rights_before = (
        engine.castling_right.white_king_side_rights,
        engine.castling_right.white_queen_side_rights,
        engine.castling_right.black_king_side_rights,
        engine.castling_right.black_queen_side_rights,
    )
    clock_before = engine.logs.moves_since_last_capture
    phase_before = engine.phase_value
    key_before = engine.position_key()
    move = all_legal_moves(engine)[0]

    engine.set_search_mode(True)
    engine.confirm_move(move)

    assert engine.logs.undo_stack == []
    assert engine.logs.position_history == [key_before]
    assert engine.logs.last_move == move
    assert engine.board_state.board != board_before

    engine.undo_move()

    assert engine.board_state.board == board_before
    assert engine.white_to_move is True
    assert (
        engine.castling_right.white_king_side_rights,
        engine.castling_right.white_queen_side_rights,
        engine.castling_right.black_king_side_rights,
        engine.castling_right.black_queen_side_rights,
    ) == rights_before
    assert engine.logs.moves_since_last_capture == clock_before
    assert engine.logs.last_move is None
    assert engine.phase_value == phase_before
    assert engine.logs.undo_stack == []

    engine.set_search_mode(False)


def test_bot_search_leaves_the_clone_history_untouched():
    engine = load_position(MIDGAME_FEN)
    clone = engine.clone()
    history_before = list(clone.logs.position_history)
    counts_before = clone.logs.position_counts.copy()

    move = Bot(depth=2).choose_move(clone)

    assert move in all_legal_moves(engine)
    assert clone.logs.undo_stack == []
    assert clone.logs.position_history == history_before
    assert clone.logs.position_counts == counts_before
    assert clone.search_mode is False


def test_bot_honours_an_external_stop_event():
    stop_event = threading.Event()
    stop_event.set()
    engine = load_position(MIDGAME_FEN)
    clone = engine.clone()

    move = Bot(depth=8, stop_event=stop_event).choose_move(clone)

    assert move in all_legal_moves(engine)
    assert clone.logs.undo_stack == []
    assert clone.search_mode is False


def test_bot_detects_insufficient_material_and_fifty_move_draws():
    bot = Bot(depth=2)

    bare_kings = load_position("4k3/8/8/8/8/8/8/4K3 w - - 0 1")
    bare_kings.set_search_mode(True)
    bot.engine = bare_kings
    assert bot._is_search_draw() is True

    long_game = load_position("4k3/8/8/8/8/8/8/R3K3 w - - 0 1")
    long_game.logs.moves_since_last_capture = 100
    long_game.set_search_mode(True)
    bot.engine = long_game
    assert bot._is_search_draw() is True


def test_bot_scores_a_threefold_search_node_as_a_draw():
    engine = load_position()
    clone = engine.clone()
    clone.set_search_mode(True)

    for _ in range(2):
        for start, end in KNIGHT_SHUFFLE:
            clone.confirm_move(find_move(clone, start, end))

    bot = Bot(depth=2)
    bot.engine = clone

    assert clone.search_repetition_count() == 3
    assert bot._is_search_draw() is True
    assert bot._minimax(1, -math.inf, math.inf) == 0

    for _ in range(len(clone._search_stack)):
        clone.undo_move()
    clone.set_search_mode(False)


def test_quiescence_sees_the_recapture_after_a_queen_capture():
    engine = load_position(HORIZON_FEN)
    clone = engine.clone()
    clone.set_search_mode(True)

    capture = find_move(clone, (4, 4), (2, 3))  # Nxd6
    assert capture.piece_captured == "bQ"
    clone.confirm_move(capture)
    board_after_capture = [row[:] for row in clone.board_state.board]

    bot = Bot(depth=2)
    bot.engine = clone

    static_score = bot._evaluate_board()
    quiet_score = bot._quiescence(-math.inf, math.inf)

    # Static evaluation counts the queen; quiescence also sees cxd6.
    assert quiet_score < static_score - 200
    assert clone.board_state.board == board_after_capture

    clone.undo_move()
    clone.set_search_mode(False)


def test_quiescence_honours_an_external_stop_event():
    stop_event = threading.Event()
    stop_event.set()
    engine = load_position(HORIZON_FEN)
    clone = engine.clone()
    clone.set_search_mode(True)
    clone.confirm_move(find_move(clone, (4, 4), (2, 3)))

    bot = Bot(depth=2, stop_event=stop_event)
    bot.engine = clone

    assert bot._quiescence(-math.inf, math.inf) == bot._evaluate_board()

    clone.undo_move()
    clone.set_search_mode(False)


def _mated_position():
    engine = load_position(MATE_IN_ONE_FEN)
    engine.confirm_move(find_move(engine, (7, 0), (0, 0)))  # Ra8#
    assert engine.has_any_legal_moves() is False
    return engine


def test_mate_scores_shorten_with_ply_and_flip_with_the_winner():
    terminal = _mated_position()
    assert terminal.white_to_move is False

    bot = Bot(depth=2)
    bot.engine = terminal

    assert bot._minimax(1, -math.inf, math.inf, ply=1) == MATE_SCORE - 1
    assert bot._minimax(1, -math.inf, math.inf, ply=3) == MATE_SCORE - 3

    mirrored = mirror(terminal)
    assert mirrored.white_to_move is True
    bot.engine = mirrored

    assert bot._minimax(1, -math.inf, math.inf, ply=1) == -(MATE_SCORE - 1)


def test_move_ordering_prefers_the_more_valuable_capture():
    bot = Bot(depth=2)
    pawn_capture = Move(
        start_sq=(6, 4), piece_moved="wp", end_sq=(5, 3), piece_captured="bP"
    )
    queen_capture = Move(
        start_sq=(7, 0), piece_moved="wR", end_sq=(4, 0), piece_captured="bQ"
    )

    assert bot._order_moves([pawn_capture, queen_capture])[0] is queen_capture


def test_killer_moves_are_preferred_at_the_same_ply_only():
    bot = Bot(depth=4)
    killer = Move(start_sq=(7, 6), piece_moved="wN", end_sq=(5, 5))
    other = Move(start_sq=(7, 1), piece_moved="wN", end_sq=(5, 2))

    bot._record_cutoff(killer, ply=2)

    assert bot._order_moves([other, killer], ply=2)[0] is killer
    assert bot._move_key(killer) not in bot._killers.get(1, [])


def test_history_heuristic_prefers_frequently_successful_quiet_moves():
    bot = Bot(depth=4)
    repeated = Move(start_sq=(7, 6), piece_moved="wN", end_sq=(5, 5))
    other = Move(start_sq=(7, 1), piece_moved="wN", end_sq=(5, 2))

    for ply in (1, 2, 3):
        bot._record_cutoff(repeated, ply)

    assert bot._history[bot._move_key(repeated)] > 0
    assert bot._order_moves([other, repeated], ply=4)[0] is repeated


def test_choose_move_resets_ordering_state_between_searches():
    bot = Bot(depth=2, time_limit=0)
    bot._record_cutoff(
        Move(start_sq=(7, 6), piece_moved="wN", end_sq=(5, 5)), ply=1
    )

    bot.choose_move(load_position().clone())

    assert bot._killers == {}
    assert bot._history == {}
