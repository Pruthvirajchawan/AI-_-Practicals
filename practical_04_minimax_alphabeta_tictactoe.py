"""
Practical 4: Game-Playing Agent using Minimax and Alpha-Beta Pruning
Course: Artificial Intelligence (01AI0511)

Implements:
1. Tic-Tac-Toe game state, legal moves, and terminal evaluation.
2. Minimax algorithm with depth-adjusted utility (prefers faster wins).
3. Alpha-Beta Pruning optimization.
4. Search efficiency benchmark (nodes evaluated) & automated AI vs AI game.
   Run with `--play` for interactive Human vs AI play.
"""

from __future__ import annotations

import argparse
from typing import List, Optional, Tuple


Board = List[str]  # 9 cells: "X", "O", or " "

WIN_LINES = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),  # Rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),  # Columns
    (0, 4, 8), (2, 4, 6),             # Diagonals
]


def check_winner(board: Board) -> Optional[str]:
    for a, b, c in WIN_LINES:
        if board[a] != " " and board[a] == board[b] == board[c]:
            return board[a]
    return None


def available_moves(board: Board) -> List[int]:
    return [i for i, cell in enumerate(board) if cell == " "]


def is_terminal(board: Board) -> bool:
    return check_winner(board) is not None or not available_moves(board)


def evaluate(board: Board, depth: int, ai_player: str, human_player: str) -> int:
    winner = check_winner(board)
    if winner == ai_player:
        return 10 - depth
    if winner == human_player:
        return depth - 10
    return 0


class SearchStats:
    def __init__(self) -> None:
        self.nodes_evaluated = 0


def minimax(
    board: Board,
    depth: int,
    is_maximizing: bool,
    ai_player: str,
    human_player: str,
    stats: SearchStats,
) -> Tuple[int, Optional[int]]:
    """Standard Minimax search returning (best_score, best_move)."""
    stats.nodes_evaluated += 1
    if is_terminal(board):
        return evaluate(board, depth, ai_player, human_player), None

    best_move: Optional[int] = None
    if is_maximizing:
        best_score = -10**9
        for move in available_moves(board):
            board[move] = ai_player
            score, _ = minimax(board, depth + 1, False, ai_player, human_player, stats)
            board[move] = " "
            if score > best_score:
                best_score = score
                best_move = move
        return best_score, best_move

    best_score = 10**9
    for move in available_moves(board):
        board[move] = human_player
        score, _ = minimax(board, depth + 1, True, ai_player, human_player, stats)
        board[move] = " "
        if score < best_score:
            best_score = score
            best_move = move
    return best_score, best_move


def alphabeta(
    board: Board,
    depth: int,
    alpha: int,
    beta: int,
    is_maximizing: bool,
    ai_player: str,
    human_player: str,
    stats: SearchStats,
) -> Tuple[int, Optional[int]]:
    """Minimax with Alpha-Beta Pruning returning (best_score, best_move)."""
    stats.nodes_evaluated += 1
    if is_terminal(board):
        return evaluate(board, depth, ai_player, human_player), None

    best_move: Optional[int] = None
    if is_maximizing:
        best_score = -10**9
        for move in available_moves(board):
            board[move] = ai_player
            score, _ = alphabeta(
                board, depth + 1, alpha, beta, False, ai_player, human_player, stats
            )
            board[move] = " "
            if score > best_score:
                best_score = score
                best_move = move
            alpha = max(alpha, best_score)
            if beta <= alpha:
                break
        return best_score, best_move

    best_score = 10**9
    for move in available_moves(board):
        board[move] = human_player
        score, _ = alphabeta(
            board, depth + 1, alpha, beta, True, ai_player, human_player, stats
        )
        board[move] = " "
        if score < best_score:
            best_score = score
            best_move = move
        beta = min(beta, best_score)
        if beta <= alpha:
            break
    return best_score, best_move


def render_board(board: Board) -> str:
    rows = []
    for r in range(0, 9, 3):
        rows.append(" | ".join(board[r : r + 3]))
    return "\n---------\n".join(rows)


def benchmark_pruning() -> None:
    print("=== Minimax vs Alpha-Beta Pruning Benchmark ===")
    test_boards = {
        "Empty Board": [" "] * 9,
        "Mid-Game Board": ["X", "O", "X", " ", "O", " ", " ", " ", " "],
    }

    for name, board in test_boards.items():
        mm_stats = SearchStats()
        mm_score, mm_move = minimax(board[:], 0, True, "X", "O", mm_stats)

        ab_stats = SearchStats()
        ab_score, ab_move = alphabeta(board[:], 0, -10**9, 10**9, True, "X", "O", ab_stats)

        reduction = (1 - ab_stats.nodes_evaluated / mm_stats.nodes_evaluated) * 100
        print(f"\n[{name}]")
        print(f"  Minimax   -> Move: {mm_move}, Score: {mm_score}, Nodes: {mm_stats.nodes_evaluated}")
        print(f"  AlphaBeta -> Move: {ab_move}, Score: {ab_score}, Nodes: {ab_stats.nodes_evaluated}")
        print(f"  Node Reduction: {reduction:.1f}%")


def simulate_ai_match() -> None:
    print("\n=== Automated Optimal AI (X) vs AI (O) Match ===")
    board: Board = [" "] * 9
    turn = "X"
    while not is_terminal(board):
        stats = SearchStats()
        if turn == "X":
            _, move = alphabeta(board, 0, -10**9, 10**9, True, "X", "O", stats)
        else:
            _, move = alphabeta(board, 0, -10**9, 10**9, True, "O", "X", stats)
        assert move is not None
        board[move] = turn
        turn = "O" if turn == "X" else "X"

    print(render_board(board))
    winner = check_winner(board)
    print(f"Result: {'Draw (Optimal Play)' if winner is None else f'{winner} wins'}")


def play_interactive() -> None:
    board: Board = [" "] * 9
    print("Tic-Tac-Toe: You are O, AI is X. Positions are 0-8.")
    while not is_terminal(board):
        stats = SearchStats()
        _, ai_move = alphabeta(board, 0, -10**9, 10**9, True, "X", "O", stats)
        if ai_move is not None:
            board[ai_move] = "X"
            print(f"\nAI plays {ai_move} (evaluated {stats.nodes_evaluated} nodes):")
            print(render_board(board))
        if is_terminal(board):
            break

        while True:
            raw = input("Your move (0-8): ").strip()
            if raw.isdigit() and int(raw) in available_moves(board):
                board[int(raw)] = "O"
                break
            print("Invalid move. Try again.")

    winner = check_winner(board)
    print(f"\nGame Over: {'Draw!' if winner is None else f'{winner} wins!'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimax & Alpha-Beta Tic-Tac-Toe")
    parser.add_argument("--play", action="store_true", help="Play interactively against AI")
    args = parser.parse_args()

    benchmark_pruning()
    simulate_ai_match()
    if args.play:
        play_interactive()


if __name__ == "__main__":
    main()

