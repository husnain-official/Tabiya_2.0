from Engine.chess_engine import Engine,Move, MG_PIECE_VALUES
import math,random,threading,time

MATE_SCORE = 100000

class Bot:
    def __init__(
        self,
        depth:int = 3,
        time_limit: float | None = None,
        stop_event: threading.Event | None = None,
        max_quiescence_depth: int = 6,
    ):
        self.engine = Engine()
        self.depth:int = depth
        self.time_limit = time_limit          # None = search every requested depth
        self.max_quiescence_depth = max_quiescence_depth
        self._deadline: float | None = None
        self._aborted = False
        self._killers: dict[int, list[tuple | None]] = {}
        self._history: dict[tuple, int] = {}
        self._stop_event = (
            stop_event if stop_event is not None else threading.Event()
        )

    def choose_move(
        self,
        engine:Engine,
        stop_event: threading.Event | None = None,
    ) -> Move | None:
        """
        @brief The entry point for the manager to get the bot's move.
        @details Iterative deepening from depth 1 up to ``self.depth``. When a time
                 limit or stop event fires, the current depth is abandoned and the
                 best move from the last completed depth is returned. ``engine`` is
                 expected to be a private clone owned by the caller; search moves
                 use the engine's lightweight mode and leave it exactly as found.
        """
        if stop_event is not None:
            self._stop_event = stop_event
        self.engine = engine
        self._aborted = False
        self._killers = {}
        self._history = {}
        self._deadline = (
            time.monotonic() + self.time_limit
            if self.time_limit is not None
            else None
        )

        self.engine.set_search_mode(True)
        try:
            # A legal fallback guarantees a move even if cancellation is immediate.
            valid_moves = self._get_all_legal_moves()
            if not valid_moves:
                return None
            fallback = random.choice(valid_moves)

            # Never replace a completed result with a partial one.
            best_move = None
            for depth in range(1, self.depth + 1):
                if self._should_abort():
                    break
                move = self._search_root(depth)
                if self._aborted or move is None:
                    break
                best_move = move
                if self._should_abort():
                    break

            return best_move if best_move is not None else fallback
        finally:
            self.engine.set_search_mode(False)

    def stop(self) -> None:
        """Cancel the active search at the next safe point."""
        self._aborted = True
        self._stop_event.set()

    def _search_root(self, depth: int) -> Move | None:
        """
        @brief Runs one full-width alpha-beta search at the given depth.
        @return The best root move, or None when the position has no legal moves.
        """
        valid_moves = self._get_all_legal_moves()
        if not valid_moves:
            return None
        random.shuffle(valid_moves)     # Shuffle moves so, moves wont be repeated in same states of diff games.
        valid_moves = self._order_moves(valid_moves, ply=0)

        maximizing = self.engine.white_to_move
        best_move = None
        best_score = -math.inf if maximizing else math.inf
        alpha = -math.inf
        beta = math.inf

        for move in valid_moves:
            if self._should_abort():
                break
            # The engine makes its move.
            self.engine.confirm_move(move)
            # 1 move already made, -> depth - 1
            score = self._minimax(depth - 1, alpha, beta, ply=1)
            # Return board to starting position
            self.engine.undo_move()
            if self._aborted:
                break
            # Update the best_score
            if maximizing:
                if score > best_score:  # Maximizer
                    best_score = score
                    best_move = move
                alpha = max(alpha, best_score)
            else:
                if score < best_score:  # Minimizer
                    best_score = score
                    best_move = move
                beta = min(beta, best_score)

        return best_move

    def _time_up(self) -> bool:
        expired = self._deadline is not None and time.monotonic() >= self._deadline
        if expired:
            self._aborted = True
        return expired

    def _should_abort(self) -> bool:
        """True when either the time budget or an explicit stop event fired."""
        if self._stop_event.is_set():
            self._aborted = True
            return True
        return self._time_up()

    def _is_search_draw(self) -> bool:
        """Draw conditions that score as zero, excluding mate/stalemate."""
        if self.engine.logs.moves_since_last_capture >= 100:
            return True
        if self.engine.is_insufficient_material():
            return True
        return self.engine.search_repetition_count() >= 3

    # ---- Helpers ----
    def _get_all_legal_moves(self) -> list[Move]:
        """
        @brief Helper function to fetch all legal moves for the active colour.
        """
        return self.engine.all_legal_moves()

    @staticmethod
    def _move_key(move: Move) -> tuple:
        """Hashable identity for ordering heuristics; Move itself is mutable."""
        return (
            move.piece_moved,
            move.start_sq,
            move.end_sq,
            move.piece_captured,
            move.promoted_to,
            move.is_enpassant,
            move.castle_side,
        )

    def _order_moves(self, moves: list[Move], ply: int = 0) -> list[Move]:
        """Rank captures, promotions, killers, and history-scored quiet moves."""
        killers = self._killers.get(ply, [])

        def score(move: Move) -> int:
            value = 0
            if move.piece_captured:
                victim = MG_PIECE_VALUES.get(move.piece_captured[1], 0)
                attacker = MG_PIECE_VALUES.get(move.piece_moved[1], 0)
                value += 1_000_000 + victim * 10 - attacker
            if move.promoted_to:
                value += 900_000 + self._capture_gain(move)
            if not move.piece_captured and not move.promoted_to:
                key = self._move_key(move)
                if key in killers:
                    value += 500_000
                value += min(self._history.get(key, 0), 100_000)
            return value

        return sorted(moves, key=score, reverse=True)

    def _is_quiet(self, move: Move) -> bool:
        return not move.piece_captured and not move.promoted_to

    def _record_cutoff(self, move: Move, ply: int) -> None:
        """Remember a quiet cutoff move for this ply and the history heuristic."""
        if not self._is_quiet(move):
            return
        key = self._move_key(move)
        killers = self._killers.setdefault(ply, [None, None])
        if key not in killers:
            killers.pop()
            killers.insert(0, key)
        self._history[key] = min(
            self._history.get(key, 0) + max(1, self.depth - ply) ** 2,
            100_000,
        )

    def _evaluate_board(self) -> float:
        """
        @brief Static evaluation. Positive scores favor White, negative favor Black.
        """
        return self.engine.evaluate()

    def _capture_gain(self, move: Move) -> int:
        """Material gained by a capture/promotion, used for delta pruning."""
        gain = 0
        if move.piece_captured:
            gain += MG_PIECE_VALUES.get(move.piece_captured[1], 0)
        if move.promoted_to:
            gain += (
                MG_PIECE_VALUES.get(move.promoted_to[1], 0)
                - MG_PIECE_VALUES.get(move.piece_moved[1], 0)
            )
        return gain

    def _quiescence(self, alpha: float, beta: float, qdepth: int = 0) -> float:
        """
        @brief Extend the horizon with captures and promotions only.

        @details Uses the static evaluation as a standing pat, prunes branches
                 that cannot improve it within the current window, and reuses
                 the lightweight search make/unmake path. Draw and cancellation
                 checks stay active at every node.
        """
        if self._should_abort():
            return self._evaluate_board()
        if self._is_search_draw():
            return 0

        stand_pat = self._evaluate_board()
        if qdepth >= self.max_quiescence_depth:
            return stand_pat

        maximizing = self.engine.white_to_move
        if maximizing:
            if stand_pat >= beta:
                return stand_pat
            alpha = max(alpha, stand_pat)
        else:
            if stand_pat <= alpha:
                return stand_pat
            beta = min(beta, stand_pat)

        captures = [
            move
            for move in self._get_all_legal_moves()
            if move.piece_captured or move.promoted_to
        ]
        captures = self._order_moves(captures, ply=qdepth)
        best = stand_pat

        for move in captures:
            if self._should_abort():
                break
            gain = self._capture_gain(move)
            if maximizing and stand_pat + gain + 200 < alpha:
                continue
            if not maximizing and stand_pat - gain - 200 > beta:
                continue

            self.engine.confirm_move(move)
            score = self._quiescence(alpha, beta, qdepth + 1)
            self.engine.undo_move()
            if self._aborted:
                break

            if maximizing:
                best = max(best, score)
                alpha = max(alpha, best)
                if alpha >= beta:
                    break
            else:
                best = min(best, score)
                beta = min(beta, best)
                if beta <= alpha:
                    break
        return best

    def _minimax(self, depth:int, alpha:int, beta:int, ply:int = 0):
        """
        @brief The recursive brain of the bot.

        @param ply Number of moves already made from the root, used to prefer
                   shorter mates over longer ones.
        """
        # Base_Case-00  |   Time or cancellation expired; unwind without using this branch.
        if self._should_abort():
            return self._evaluate_board()

        # Base_Case-01  |   We reached the bottom of our search tree, so resolve
        #                   any pending captures before trusting the evaluation.
        if depth == 0:
            return self._quiescence(alpha, beta)

        valid_moves = self._get_all_legal_moves()
        valid_moves = self._order_moves(valid_moves, ply=ply)

        # Base_Case-02  |   Is the game over ? Checkmate takes priority over draws.
        if not valid_moves:
            kings_position = self.engine.current_kings_position()
            if self.engine.rules.king_in_check(self.engine.white_to_move, kings_position):
                # Checkmate: prefer shorter wins and delay longer losses.
                mate_score = MATE_SCORE - ply
                return -mate_score if self.engine.white_to_move else mate_score
            # Stalemate
            return 0

        # Base_Case-03  |   Insufficient material, repetition, or the 50-move rule.
        if self._is_search_draw():
            return 0

        # Recursive_Case |  Explore moves with depth - 1
        if self.engine.white_to_move:
            max_eval = - math.inf
            for move in valid_moves:
                self.engine.confirm_move(move)
                evaluation = self._minimax(depth-1, alpha, beta, ply + 1)
                self.engine.undo_move()
                if self._aborted:
                    return max_eval
                max_eval = max(max_eval, evaluation)
                alpha = max (alpha,evaluation)
                # Pruning condition: Beta Cutoff
                if beta <= alpha:
                    self._record_cutoff(move, ply)
                    break
            return max_eval
        else:
            min_eval = math.inf
            for move in valid_moves:
                self.engine.confirm_move(move)
                evaluation = self._minimax(depth-1, alpha, beta, ply + 1)
                self.engine.undo_move()
                if self._aborted:
                    return min_eval
                min_eval = min(min_eval,evaluation)
                beta = min(beta, evaluation)
                # Pruning condition: Alpha Cutoff
                if beta <= alpha:
                    self._record_cutoff(move, ply)
                    break
            return min_eval
       
        