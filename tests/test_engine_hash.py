"""Incremental Zobrist hashing and search-only repetition history."""

from Engine.chess_engine import Move
from tests.support import find_move, load_position

KNIGHT_SHUFFLE = [
    ((7, 6), (5, 5)),  # Nf3
    ((0, 6), (2, 5)),  # Nf6
    ((5, 5), (7, 6)),  # Ng1
    ((2, 5), (0, 6)),  # Ng8
]


def _play(engine, moves):
    for start, end in moves:
        engine.confirm_move(find_move(engine, start, end))


def test_incremental_hash_matches_full_rebuild_after_each_move():
    engine = load_position()

    assert engine.position_hash() == engine.rebuild_zobrist()

    for start, end in [
        ((6, 4), (4, 4)),  # e4
        ((1, 4), (3, 4)),  # e5
        ((7, 6), (5, 5)),  # Nf3
        ((0, 6), (2, 5)),  # Nf6
    ]:
        engine.confirm_move(find_move(engine, start, end))
        expected = engine.rebuild_zobrist()
        assert engine.position_hash() == expected


def test_same_position_from_different_move_orders_has_same_hash():
    first = load_position()
    second = load_position()

    _play(first, [
        ((7, 6), (5, 5)),  # Nf3
        ((0, 6), (2, 5)),  # Nf6
        ((7, 1), (5, 2)),  # Nc3
        ((0, 1), (2, 2)),  # Nc6
    ])
    _play(second, [
        ((7, 1), (5, 2)),  # Nc3
        ((0, 1), (2, 2)),  # Nc6
        ((7, 6), (5, 5)),  # Nf3
        ((0, 6), (2, 5)),  # Nf6
    ])

    assert first.position_key() == second.position_key()
    assert first.position_hash() == second.position_hash()


def test_hash_distinguishes_side_castling_and_legal_en_passant():
    white = load_position("4k3/8/8/8/8/8/8/4K3 w - - 0 1")
    black = load_position("4k3/8/8/8/8/8/8/4K3 b - - 0 1")
    assert white.position_hash() != black.position_hash()

    with_rights = load_position("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    without_rights = load_position("r3k2r/8/8/8/8/8/8/R3K2R w - - 0 1")
    assert with_rights.position_hash() != without_rights.position_hash()

    last_move = Move(start_sq=(6, 4), end_sq=(4, 4), piece_moved="wp")
    fen = "4k3/8/8/8/3pP3/8/8/4K3 b - - 0 1"
    with_ep = load_position(fen, last_move=last_move)
    without_ep = load_position(fen)

    assert with_ep._legal_en_passant_target() == (5, 4)
    assert with_ep.position_hash() != without_ep.position_hash()


def test_undo_and_redo_restore_the_incremental_hash():
    engine = load_position("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    _play(engine, [
        ((7, 7), (7, 6)),  # Rh1-g1, loses white king-side rights
        ((0, 7), (0, 6)),  # Rh8-g8, loses black king-side rights
        ((7, 6), (7, 7)),  # Rg1-h1
        ((0, 6), (0, 7)),  # Rg8-h8
    ])
    expected = engine.position_hash()

    engine.undo_move()
    assert engine.position_hash() != expected

    engine.redo_move()
    assert engine.position_hash() == expected


def test_search_repetition_uses_private_hash_history():
    engine = load_position()
    clone = engine.clone()
    normal_history = list(clone.logs.position_history)
    root_hash = clone.position_hash()

    clone.set_search_mode(True)
    for _ in range(2):
        _play(clone, KNIGHT_SHUFFLE)

    assert clone.search_repetition_count() == 3
    assert clone._search_history[-1] == root_hash
    assert clone.logs.position_history == normal_history

    clone.undo_move()
    assert clone.search_repetition_count() == 2

    for _ in range(len(clone._search_stack)):
        clone.undo_move()
    clone.set_search_mode(False)
    assert clone._search_history == []
    assert clone._search_counts == {}
