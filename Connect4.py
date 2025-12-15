import random
import math
import numpy as np
from copy import deepcopy

class Connect4:
    def __init__(self):
        self.rows = 6
        self.cols = 7
        self.board = [[0 for _ in range(self.cols)] for _ in range(self.rows)]
        self.heights = [0] * self.cols

    def print_board(self):
        print("\n 0 1 2 3 4 5 6")
        for r in range(self.rows - 1, -1, -1):
            print("|", end="")
            for c in range(self.cols):
                if self.board[r][c] == 0:
                    print(" .", end="")
                elif self.board[r][c] == 1:
                    print(" O", end="")
                else:
                    print(" X", end="")
            print(" |")
        print("-" * 17)

    def drop(self, col, player):
        if self.heights[col] >= self.rows:
            return False
        row = self.heights[col]
        self.board[row][col] = player
        self.heights[col] += 1
        return True

    def check_win(self, player):
        for r in range(self.rows):
            for c in range(self.cols - 3):
                if all(self.board[r][c + i] == player for i in range(4)):
                    return True
        for c in range(self.cols):
            for r in range(self.rows - 3):
                if all(self.board[r + i][c] == player for i in range(4)):
                    return True
        for r in range(self.rows - 3):
            for c in range(self.cols - 3):
                if all(self.board[r + i][c + i] == player for i in range(4)):
                    return True
        for r in range(self.rows - 3):
            for c in range(3, self.cols):
                if all(self.board[r + i][c - i] == player for i in range(4)):
                    return True
        return False

    def legal_moves(self):
        return [c for c in range(self.cols) if self.heights[c] < self.rows]

    def is_terminal(self):
        return len(self.legal_moves()) == 0 or self.check_win(1) or self.check_win(2)

    def evaluate(self, player):
        opponent = 3 - player
        score = 0
        for r in range(self.rows):
            for c in range(self.cols - 3):
                window = [self.board[r][c + i] for i in range(4)]
                score += self._evaluate_window(window, player, opponent)
        for c in range(self.cols):
            for r in range(self.rows - 3):
                window = [self.board[r + i][c] for i in range(4)]
                score += self._evaluate_window(window, player, opponent)
        for r in range(self.rows - 3):
            for c in range(self.cols - 3):
                window = [self.board[r + i][c + i] for i in range(4)]
                score += self._evaluate_window(window, player, opponent)
        for r in range(self.rows - 3):
            for c in range(3, self.cols):
                window = [self.board[r + i][c - i] for i in range(4)]
                score += self._evaluate_window(window, player, opponent)
        return score

    def _evaluate_window(self, window, player, opponent):
        player_count = window.count(player)
        opp_count = window.count(opponent)
        empty_count = window.count(0)
        if player_count == 4: return 1000000
        if opp_count == 4: return -1000000
        if empty_count == 0: return 0
        if player_count == 3 and opp_count == 0: return 100
        if player_count == 2 and opp_count == 0: return 10
        if opp_count == 3 and player_count == 0: return -100
        if opp_count == 2 and player_count == 0: return -10
        return 0

class Node:
    def __init__(self, move=None, parent=None, prior=0.0):
        self.move = move
        self.parent = parent
        self.children = []
        self.wins = 0.0
        self.visits = 0
        self.untried_moves = []
        self.prior = prior

    def add_child(self, move, prior):
        child = Node(move=move, parent=self, prior=prior)
        self.children.append(child)
        return child

    def uct_value(self, parent_visits, C, use_puct):
        if self.visits == 0:
            if use_puct:
                return C * self.prior * math.sqrt(parent_visits) / 1.0
            else:
                return float('inf')
        q = self.wins / self.visits
        if use_puct:
            u = C * self.prior * math.sqrt(parent_visits) / (1 + self.visits)
        else:
            u = C * math.sqrt(math.log(parent_visits) / self.visits)
        return q + u

class MCTS:
    def __init__(self, game, exploration_constant=1.41, use_heuristic=False, use_puct=False):
        self.original_game = deepcopy(game)
        self.game = deepcopy(game)
        self.root = Node()
        self.C = exploration_constant
        self.use_heuristic = use_heuristic
        self.use_puct = use_puct
        self.root.untried_moves = sorted(game.legal_moves())
        self.root_player = 1 if sum(game.heights) % 2 == 0 else 2
        self.dirichlet_noise = None
        self.move_to_index = {move: idx for idx, move in enumerate(self.root.untried_moves)}
        self.num_actions = len(self.root.untried_moves)
        if self.use_puct and self.num_actions > 0:
            alpha = 0.3
            self.dirichlet_noise = np.random.dirichlet([alpha] * self.num_actions)

    def select_best_child(self, node):
        return max(node.children, key=lambda c: c.uct_value(node.visits, self.C, self.use_puct))

    def selection_and_expansion(self):
        current = self.root
        while not current.untried_moves and current.children:
            current = self.select_best_child(current)
            self.game.drop(current.move, self.current_player())
        if current.untried_moves:
            move = random.choice(current.untried_moves)
            current.untried_moves.remove(move)
            num_legal = len(current.untried_moves) + len(current.children) + 1
            prior = 1.0 / num_legal
            if self.use_puct and current is self.root and self.dirichlet_noise is not None:
                i = self.move_to_index[move]
                noise = self.dirichlet_noise[i]
                prior = 0.75 * prior + 0.25 * noise
            self.game.drop(move, self.current_player())
            child = current.add_child(move, prior)
            child.untried_moves = sorted(self.game.legal_moves())
            return child
        return current

    def current_player(self):
        return 1 if sum(self.game.heights) % 2 == 0 else 2

    def rollout(self):
        sim_game = deepcopy(self.game)
        player = self.current_player()
        if sim_game.is_terminal():
            if sim_game.check_win(player):
                return 0.0
            elif sim_game.check_win(3 - player):
                return 1.0 if (3 - player) == self.root_player else 0.0
            return 0.5
        if self.use_heuristic:
            score = sim_game.evaluate(self.root_player)
            return 1 / (1 + math.exp(-score / 100.0))
        while not sim_game.is_terminal():
            move = random.choice(sim_game.legal_moves())
            sim_game.drop(move, player)
            if sim_game.check_win(player):
                return 1.0 if player == self.root_player else 0.0
            player = 3 - player
        return 0.5

    def backpropagation(self, node, value):
        current = node
        while current is not None:
            current.visits += 1
            current.wins += value
            value = 1.0 - value
            current = current.parent

    def think(self, iterations=2500):
        for _ in range(iterations):
            self.game = deepcopy(self.original_game)
            node = self.selection_and_expansion()
            value = self.rollout()
            self.backpropagation(node, value)
        if not self.root.children:
            return random.choice(self.original_game.legal_moves())
        best_child = max(self.root.children, key=lambda c: c.visits)
        return best_child.move

def play_mcts_vs_random(games, iterations, use_heuristic=False, use_puct=False):
    mcts_wins = random_wins = draws = 0
    for g in range(1, games + 1):
        game = Connect4()
        print(f"\n=== GAME {g} ===")
        game.print_board()
        while not game.is_terminal():
            mcts = MCTS(game, use_heuristic=use_heuristic, use_puct=use_puct)
            move = mcts.think(iterations=iterations)
            game.drop(move, 1)
            print(f"MCTS (O) plays column {move}")
            game.print_board()
            if game.check_win(1):
                print("MCTS WINS!")
                mcts_wins += 1
                break
            if game.is_terminal():
                print("Draw!")
                draws += 1
                break
            r_move = random.choice(game.legal_moves())
            game.drop(r_move, 2)
            print(f"Random (X) plays column {r_move}")
            game.print_board()
            if game.check_win(2):
                print("Random wins!")
                random_wins += 1
                break
    print("\nFINAL RESULTS")
    print(f"MCTS wins : {mcts_wins} | Random wins: {random_wins} | Draws: {draws}")
    print(f"Win rate : {mcts_wins/games*100:.1f}%")

if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    games = int(input("Enter the number of games to play: "))
    iterations = int(input("Enter the number of iterations per move: "))
    play_mcts_vs_random(games=games, iterations=iterations, use_heuristic=True, use_puct=True)