import argparse
import os
import random
from collections import namedtuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pickle 
try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False

#Connect 4
class Connect4:
    ROWS = 6
    COLS = 7
    WIN = 4

    def __init__(self):
        self.board = np.zeros((self.ROWS, self.COLS), dtype=np.int8)
        self.current = 1
        self.done = False
        self.winner = 0

    def clone(self):
        c = Connect4()
        c.board = self.board.copy()
        c.current = self.current
        c.done = self.done
        c.winner = self.winner
        return c

    def reset(self):
        self.board.fill(0)
        self.current = 1
        self.done = False
        self.winner = 0
        return self._obs()

    def legal_moves(self):
        return [c for c in range(self.COLS) if self.board[0, c] == 0]

    def step(self, action):
        if self.done:
            raise ValueError("Hra skončila!")
        if action not in self.legal_moves():
            self.done = True
            self.winner = -self.current
            return self._obs(), -1.0, True, {}
        
        reward = 0.0
        r = self._drop_row(action)
        self.board[r, action] = self.current

        if self._is_winning_move(r, action):
            self.done = True
            self.winner = self.current
            reward = 1.0
        elif not self.legal_moves():
            self.done = True
            self.winner = 0
            reward = 0.0
        else:
            self.current *= -1
        return self._obs(), reward, self.done, {}

    def _drop_row(self, col):
        for r in range(self.ROWS - 1, -1, -1):
            if self.board[r, col] == 0:
                return r
        raise ValueError("Stĺpec je plný!")

    def _obs(self):
        me = (self.board == self.current).astype(np.float32)
        opp = (self.board == -self.current).astype(np.float32)
        return np.stack([me, opp], axis=0)

    def _has_n_in_row(self, row, col, n):
        p = self.board[row, col]
        if p == 0:
            return False
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
        for dr, dc in directions:
            count = 1
            for sign in [-1, 1]:
                r, c = row + sign * dr, col + sign * dc
                while 0 <= r < self.ROWS and 0 <= c < self.COLS and self.board[r, c] == p:
                    count += 1
                    r += sign * dr
                    c += sign * dc
            if count >= n:
                return True
        return False

    def _is_winning_move(self, row, col):
        return self._has_n_in_row(row, col, self.WIN)

    def print_board(self):
        print("\n  0 1 2 3 4 5 6")
        print("  " + "-" * 13)
        for row in self.board:
            print("| " + " ".join(['X' if x == 1 else 'O' if x == -1 else '.' for x in row]) + " |")
        print("  " + "-" * 13)

#Agenti
class RandomAgent:
    def select(self, env: Connect4):
        return random.choice(env.legal_moves())

class OneStepAgent:
    def select(self, env: Connect4):
        moves = env.legal_moves()
        for a in moves:
            c = env.clone()
            _, r, d, _ = c.step(a)
            if d and r > 0:
                return a
        for a in moves:
            c = env.clone()
            c.current *= -1
            _, r, d, _ = c.step(a)
            if d and r > 0:
                return a
        return random.choice(moves)

class SmartAgent:
    def select(self, env: Connect4):
        moves = env.legal_moves()
        for a in moves:
            c = env.clone()
            _, r, d, _ = c.step(a)
            if d and r > 0:
                return a
        for a in moves:
            c = env.clone()
            c.current *= -1
            _, r, d, _ = c.step(a)
            if d and r > 0:
                return a
        center = [a for a in moves if a in [2, 3, 4]]
        return random.choice(center) if center else random.choice(moves)

#PER
Transition = namedtuple('Transition', ('state', 'action', 'next_state', 'reward', 'done'))

class SumTree:
    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)
        self.data = np.zeros(capacity, dtype=object)
        self.write = 0
        self.n_entries = 0

    def _propagate(self, idx, change):
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def _retrieve(self, idx, s):
        left = 2 * idx + 1
        right = left + 1
        if left >= len(self.tree):
            return idx
        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])

    def total(self):
        return self.tree[0]

    def add(self, p, data):
        idx = self.write + self.capacity - 1
        self.data[self.write] = data
        self.update(idx, p)
        self.write = (self.write + 1) % self.capacity
        if self.n_entries < self.capacity:
            self.n_entries += 1

    def update(self, idx, p):
        change = p - self.tree[idx]
        self.tree[idx] = p
        self._propagate(idx, change)

    def get(self, s):
        idx = self._retrieve(0, s)
        dataIdx = idx - self.capacity + 1
        return (idx, self.tree[idx], self.data[dataIdx])

class PER:
    def __init__(self, capacity=100000, alpha=0.6, beta=0.4, beta_increment=0.001):
        self.tree = SumTree(capacity)
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.epsilon = 0.01
        self.abs_err_upper = 1.0

    def push(self, *args):
        max_p = np.max(self.tree.tree[-self.tree.capacity:])
        if max_p == 0:
            max_p = self.abs_err_upper
        self.tree.add(max_p, Transition(*args))

    def sample(self, batch_size):
        batch = []
        idxs = []
        segment = self.tree.total() / batch_size
        priorities = []

        self.beta = min(1., self.beta + self.beta_increment)

        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            s = random.uniform(a, b)
            idx, p, data = self.tree.get(s)
            priorities.append(p)
            batch.append(data)
            idxs.append(idx)

        sampling_probabilities = np.array(priorities) / self.tree.total()
        is_weights = np.power(self.tree.n_entries * sampling_probabilities, -self.beta)
        is_weights /= is_weights.max()

        return Transition(*zip(*batch)), idxs, is_weights

    def update_priorities(self, idxs, errors):
        for idx, error in zip(idxs, errors):
            p = (abs(error) + self.epsilon) ** self.alpha
            self.tree.update(idx, p)

    def __len__(self):
        return self.tree.n_entries

#DQN
class QNET(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(2, 128, 4, padding=1)
        self.conv2 = nn.Conv2d(128, 256, 3, padding=1)
        self.conv3 = nn.Conv2d(256, 256, 3, padding=1)
        
        self.bn1 = nn.BatchNorm2d(128)
        self.bn2 = nn.BatchNorm2d(256)
        self.bn3 = nn.BatchNorm2d(256)
        
        feat_size = 256 * 5 * 6
        
        self.value_stream = nn.Sequential(
            nn.Linear(feat_size, 512), 
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256), 
            nn.ReLU(),
            nn.Linear(256, 1)
        )
        self.adv_stream = nn.Sequential(
            nn.Linear(feat_size, 512), 
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256), 
            nn.ReLU(),
            nn.Linear(256, 7)
        )
    
    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = x.view(x.size(0), -1)
        v = self.value_stream(x)
        a = self.adv_stream(x)
        return v + (a - a.mean(dim=1, keepdim=True))

def get_legal_mask_from_state(state):
    if state.dim() == 3:
        state = state.unsqueeze(0)
    top_row = state[:, :, 0, :] 
    top_occupied = top_row.sum(dim=1) > 0
    return ~top_occupied

def masked_greedy(q, mask):
    mask_val = torch.where(mask, torch.zeros_like(q), torch.full_like(q, -1e9))
    return q + mask_val

def select_action(net, state, eps, device):
    mask = get_legal_mask_from_state(torch.from_numpy(state))
    if random.random() < eps:
        return int(torch.where(mask)[0][random.randint(0, mask.sum()-1)].item())
    with torch.no_grad():
        q = net(torch.from_numpy(state).unsqueeze(0).to(device))
        masked = masked_greedy(q, mask.unsqueeze(0).to(device))
        return int(torch.argmax(masked[0]).item())

def augment(state, action, next_state, reward, done):
    s_flip = np.flip(state, axis=2).copy()
    ns_flip = np.flip(next_state, axis=2).copy()
    a_flip = 6 - action
    return (state, action, next_state, reward, done), (s_flip, a_flip, ns_flip, reward, done)

@torch.no_grad()
def policy_move(net, env, device):
    state = env._obs()
    q = net(torch.from_numpy(state).unsqueeze(0).to(device))
    mask = get_legal_mask_from_state(torch.from_numpy(state)).unsqueeze(0).to(device)
    masked = masked_greedy(q, mask)
    a = int(torch.argmax(masked[0]).item())
    return a if a in env.legal_moves() else random.choice(env.legal_moves())

#Hra
@torch.no_grad()
def play_game(policy_net, device, opponent_type='onestep', eps=0.1, opponent_net=None):
    env = Connect4()
    state = env.reset()
    transitions = []

    if opponent_type == 'self' and opponent_net is not None:
        opponent = None
    elif opponent_type == 'random':
        opponent = RandomAgent()
    elif opponent_type == 'smart':
        opponent = SmartAgent()
    else:
        opponent = OneStepAgent()

    while not env.done:
        current_player = env.current
        
        if current_player == 1:
            a = select_action(policy_net, state, eps, device)
            next_state, reward, done, _ = env.step(a)
            transitions.append((state, a, next_state, reward, done))
        else:
            if opponent_type == 'self' and opponent_net is not None:
                a = select_action(opponent_net, state, 0.1, device)
            else:
                a = opponent.select(env)
            next_state, reward, done, _ = env.step(a)

        state = next_state

    if transitions:
        for i in range(len(transitions)):
            s, a, ns, r, d = transitions[i]
            if d:
                if env.winner == 1:
                    final_reward = 1.0
                elif env.winner == -1:
                    final_reward = -1.0
                else:
                    final_reward = 0.0
                transitions[i] = (s, a, ns, final_reward, d)
            else:
                transitions[i] = (s, a, ns, r, d)

    return transitions

def play_vs_human_terminal(model_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = QNET().to(device)
    net.load_state_dict(torch.load(model_path, map_location=device))
    net.eval()

    print("\n=== CONNECT 4 vs AI ===")
    while True:
        env = Connect4()
        env.reset()
        human_starts = random.choice([True, False])
        print("Začínaš!" if human_starts else "Začína AI!")
        env.print_board()

        while not env.done:
            if (env.current == 1 and human_starts) or (env.current == -1 and not human_starts):
                while True:
                    try:
                        col = int(input("Tvoj ťah (0-6): "))
                        if col in env.legal_moves():
                            env.step(col)
                            break
                    except:
                        print("Neplatný ťah!")
            else:
                a = policy_move(net, env, device)
                print(f"AI zahralo: {a}")
                env.step(a)
            env.print_board()

        print("Vyhral si!" if (env.winner == 1 and human_starts) or (env.winner == -1 and not human_starts) else "Prehral si!" if env.winner != 0 else "Remíza!")
        if input("Chceš hrať znova? (y/n): ").lower() != 'y':
            break

def play_vs_human_pygame(model_path):
    if not PYGAME_AVAILABLE:
        raise RuntimeError("Pygame is required to use the graphical interface.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = QNET().to(device)
    net.load_state_dict(torch.load(model_path, map_location=device))
    net.eval()

    pygame.init()

    COLS = Connect4.COLS
    ROWS = Connect4.ROWS

    # Initial window size; user can resize / maximize, we will rescale content.
    SCREEN_WIDTH = 900
    SCREEN_HEIGHT = 800

    # Logical layout values (will be recomputed on resize).
    CELL_SIZE = 100
    BOARD_WIDTH = COLS * CELL_SIZE
    BOARD_HEIGHT = ROWS * CELL_SIZE
    TITLE_AREA_HEIGHT = 150
    RADIUS = CELL_SIZE // 2 - 8

    # Colors tuned to look close to the reference image
    BG_BLUE = (30, 90, 150)          # main background
    BOARD_BLUE = (8, 55, 110)        # board rectangle
    HOLE_COLOR = BG_BLUE             # "empty" circles look like holes

    TEXT_WHITE = (255, 255, 255)
    TITLE_RED = (255, 70, 70)
    TITLE_YELLOW = (255, 215, 0)

    DISC_RED = (220, 0, 0)           # classic solid red
    DISC_YELLOW = (255, 215, 0)      # classic solid yellow
    DISC_SHADOW = (0, 0, 0)

    HOVER_ALPHA = 60
    GREEN_HL = (80, 200, 120, 80)    # transparent green column highlight

    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.RESIZABLE)
    pygame.display.set_caption("Connect Four vs AI")

    title_font = pygame.font.SysFont("arial", 64, bold=True)
    info_font = pygame.font.SysFont("arial", 24)
    button_font = pygame.font.SysFont("arial", 26)
    clock = pygame.time.Clock()

    board_origin_x = 0
    board_origin_y = 0

    def update_layout():
        nonlocal CELL_SIZE, BOARD_WIDTH, BOARD_HEIGHT, TITLE_AREA_HEIGHT, RADIUS
        nonlocal board_origin_x, board_origin_y

        # Reserve some margins and compute the max board size that fits.
        margin_x = int(SCREEN_WIDTH * 0.05)
        margin_y = int(SCREEN_HEIGHT * 0.08)

        max_board_width = SCREEN_WIDTH - 2 * margin_x
        max_board_height = SCREEN_HEIGHT - 2 * margin_y

        # One extra row above the board for the hovering disc / title.
        cell_from_width = max_board_width / COLS
        cell_from_height = max_board_height / (ROWS + 1)
        CELL_SIZE = int(max(40, min(cell_from_width, cell_from_height)))

        BOARD_WIDTH = CELL_SIZE * COLS
        BOARD_HEIGHT = CELL_SIZE * ROWS
        TITLE_AREA_HEIGHT = CELL_SIZE
        RADIUS = CELL_SIZE // 2 - 8

        total_height = TITLE_AREA_HEIGHT + BOARD_HEIGHT
        board_origin_x = (SCREEN_WIDTH - BOARD_WIDTH) // 2
        board_origin_y = (SCREEN_HEIGHT - total_height) // 2 + TITLE_AREA_HEIGHT

    update_layout()

    def draw_title():
        """Draw the CONNECT FOUR title similar to the reference image."""
        # Background for entire screen
        screen.fill(BG_BLUE)

        text_con = title_font.render("CON", True, TITLE_RED)
        text_nect = title_font.render("NECT", True, TEXT_WHITE)
        text_four = title_font.render("FOUR", True, TITLE_YELLOW)

        spacing = 12
        total_width = (
            text_con.get_width()
            + text_nect.get_width()
            + spacing
            + text_four.get_width()
        )
        x = (SCREEN_WIDTH - total_width) // 2
        # Place the title a bit higher above the hover-disc area so they don't overlap.
        base_y = board_origin_y - TITLE_AREA_HEIGHT + (TITLE_AREA_HEIGHT - text_con.get_height()) // 2
        y = max(10, base_y - 65)

        screen.blit(text_con, (x, y))
        x += text_con.get_width()
        screen.blit(text_nect, (x, y))
        x += text_nect.get_width() + spacing
        screen.blit(text_four, (x, y))

    def draw_board(env, hover_col=None, hover_color=None):
        """Draw the board, discs and optional hovering disc / column highlight."""
        draw_title()

        # Board rectangle
        board_rect = pygame.Rect(
            board_origin_x,
            board_origin_y,
            BOARD_WIDTH,
            BOARD_HEIGHT,
        )
        pygame.draw.rect(screen, BOARD_BLUE, board_rect, border_radius=16)

        # Optional column highlight (slightly green) for the currently selected column.
        if hover_col is not None:
            col_surf = pygame.Surface((CELL_SIZE, BOARD_HEIGHT), pygame.SRCALPHA)
            col_surf.fill(GREEN_HL)
            screen.blit(col_surf, (board_origin_x + hover_col * CELL_SIZE, board_origin_y))

        # Board holes
        for c in range(COLS):
            for r in range(ROWS):
                cx = board_origin_x + c * CELL_SIZE + CELL_SIZE // 2
                cy = board_origin_y + r * CELL_SIZE + CELL_SIZE // 2
                pygame.draw.circle(screen, HOLE_COLOR, (cx, cy), RADIUS)

        # Discs (board is stored with row 0 at the top, so we draw from top down)
        for c in range(COLS):
            for r in range(ROWS):
                piece = env.board[r, c]
                if piece == 0:
                    continue
                color = DISC_RED if piece == 1 else DISC_YELLOW
                cx = board_origin_x + c * CELL_SIZE + CELL_SIZE // 2
                cy = board_origin_y + r * CELL_SIZE + CELL_SIZE // 2

                # Small shadow to make discs pop a bit
                pygame.draw.circle(screen, DISC_SHADOW, (cx, cy + 3), RADIUS)
                pygame.draw.circle(screen, color, (cx, cy), RADIUS - 1)

        # Optional hovering disc above the board for the human player
        if hover_col is not None and hover_color is not None:
            cx = board_origin_x + hover_col * CELL_SIZE + CELL_SIZE // 2
            cy = board_origin_y - CELL_SIZE // 2
            hover_surf = pygame.Surface((CELL_SIZE, CELL_SIZE), pygame.SRCALPHA)
            pygame.draw.circle(
                hover_surf,
                (*hover_color, HOVER_ALPHA),
                (CELL_SIZE // 2, CELL_SIZE // 2),
                RADIUS,
            )
            screen.blit(hover_surf, (cx - CELL_SIZE // 2, cy - CELL_SIZE // 2))

        pygame.display.update()

    def animate_drop(env, col, color):
        """Animate a disc falling down the given column before the logical move."""
        # Find the target row where the piece will land.
        target_row = None
        for r in range(ROWS - 1, -1, -1):
            if env.board[r, col] == 0:
                target_row = r
                break
        if target_row is None:
            return

        start_y = board_origin_y - CELL_SIZE // 2
        end_y = board_origin_y + target_row * CELL_SIZE + CELL_SIZE // 2
        x = board_origin_x + col * CELL_SIZE + CELL_SIZE // 2

        y = start_y
        drop_speed = max(4, CELL_SIZE // 5)
        while y < end_y:
            draw_board(env)  # draw current board state without the new disc
            pygame.draw.circle(screen, color, (x, int(y)), RADIUS - 1)
            pygame.display.update()
            y += drop_speed
            pygame.time.wait(15)

    def is_human_turn(env, human_player):
        return env.current == human_player

    def ai_move(env):
        pygame.time.wait(200)
        col = policy_move(net, env, device)
        color = DISC_RED if env.current == 1 else DISC_YELLOW
        animate_drop(env, col, color)
        env.step(col)

    def overlay_end_menu(result_text):
        """Display an overlay with result and buttons 'Hrať znova' and 'Koniec'."""
        overlay = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 150))
        screen.blit(overlay, (0, 0))

        title = title_font.render(result_text, True, TEXT_WHITE)
        title_rect = title.get_rect(center=(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 90))
        screen.blit(title, title_rect)

        btn_width = 260
        btn_height = 60
        spacing = 30
        play_rect = pygame.Rect(
            SCREEN_WIDTH // 2 - btn_width // 2,
            SCREEN_HEIGHT // 2 - btn_height // 2,
            btn_width,
            btn_height,
        )
        quit_rect = pygame.Rect(
            SCREEN_WIDTH // 2 - btn_width // 2,
            play_rect.bottom + spacing,
            btn_width,
            btn_height,
        )

        pygame.draw.rect(screen, (120, 220, 160), play_rect, border_radius=10)
        pygame.draw.rect(screen, (200, 80, 80), quit_rect, border_radius=10)

        play_label = button_font.render("Hrať znova", True, (0, 0, 0))
        quit_label = button_font.render("Koniec", True, (0, 0, 0))
        screen.blit(play_label, play_label.get_rect(center=play_rect.center))
        screen.blit(quit_label, quit_label.get_rect(center=quit_rect.center))

        pygame.display.update()
        return play_rect, quit_rect

    running = True

    while running:
        env = Connect4()
        env.reset()

        # Randomly decide if the human is player 1 (red) or player -1 (yellow)
        human_player = random.choice([1, -1])
        human_color = DISC_RED if human_player == 1 else DISC_YELLOW
        # True = čakáme na ťah AI, False = čakáme na ťah človeka
        waiting_for_ai = not is_human_turn(env, human_player)

        game_over = False
        hover_col = None

        while not game_over and running:
            clock.tick(60)

            # Ľudský ťah je povolený len ak je na ťahu človek a práve nečakáme na AI
            human_turn = is_human_turn(env, human_player) and not env.done and not waiting_for_ai

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.VIDEORESIZE:
                    SCREEN_WIDTH, SCREEN_HEIGHT = event.w, event.h
                    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.RESIZABLE)
                    update_layout()
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    running = False
                elif event.type == pygame.MOUSEMOTION and not env.done and human_turn:
                    mx, _ = event.pos
                    rel_x = mx - board_origin_x
                    if 0 <= rel_x < BOARD_WIDTH:
                        hover_col = int(rel_x // CELL_SIZE)
                    else:
                        hover_col = None
                elif (
                    event.type == pygame.MOUSEBUTTONDOWN
                    and event.button == 1
                    and human_turn
                ):
                    mx, _ = event.pos
                    rel_x = mx - board_origin_x
                    if 0 <= rel_x < BOARD_WIDTH:
                        col = int(rel_x // CELL_SIZE)
                        if col in env.legal_moves():
                            # Animate the piece dropping visually, then apply the move.
                            animate_drop(env, col, human_color)
                            env.step(col)
                            hover_col = None
                            # Po jednom ľudskom ťahu prestaneme brať ďalšie kliky,
                            # kým neodohrá AI. Zároveň vyčistíme prípadné spam kliky.
                            waiting_for_ai = True
                            pygame.event.clear(pygame.MOUSEBUTTONDOWN)

            # AI move (only once per AI turn)
            if waiting_for_ai and not env.done and not is_human_turn(env, human_player):
                ai_move(env)
                waiting_for_ai = False

            draw_board(env, hover_col if human_turn else None, human_color)

            if env.done:
                if env.winner == 0:
                    result = "Remíza"
                elif env.winner == human_player:
                    result = "Vyhral si!"
                else:
                    result = "AI ťa porazilo"

                draw_board(env)  # final board state without hover
                play_rect, quit_rect = overlay_end_menu(result)

                in_menu = True
                while in_menu and running:
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            running = False
                            in_menu = False
                        elif event.type == pygame.VIDEORESIZE:
                            SCREEN_WIDTH, SCREEN_HEIGHT = event.w, event.h
                            screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.RESIZABLE)
                            update_layout()
                            draw_board(env)
                            play_rect, quit_rect = overlay_end_menu(result)
                        elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                            running = False
                            in_menu = False
                        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                            if play_rect.collidepoint(event.pos):
                                in_menu = False
                            elif quit_rect.collidepoint(event.pos):
                                running = False
                                in_menu = False

                game_over = True

    pygame.quit()

#Train
def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    policy_net = QNET().to(device)
    target_net = QNET().to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    opponent_net = QNET().to(device)
    opponent_net.load_state_dict(policy_net.state_dict())
    opponent_net.eval()

    optimizer = torch.optim.Adam(policy_net.parameters(), lr=args.lr)
    buffer = PER(args.replay, alpha=0.6, beta=0.4)

    best_rate = -1.0
    global_steps = 0

    checkpoint_path = args.save.replace('.pt', '_checkpoint.pt')
    buffer_path = checkpoint_path + '.buffer' 
    start_episode = 1
    
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
        target_net.load_state_dict(checkpoint['target_net_state_dict'])
        opponent_net.load_state_dict(checkpoint.get('opponent_net_state_dict', checkpoint['policy_net_state_dict']))
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        best_rate = checkpoint['best_rate']
        global_steps = checkpoint['global_steps']
        start_episode = checkpoint['episode'] + 1
        print(f"Štart z ep {start_episode}, najlepší wr: {best_rate:.3f}")

        if os.path.exists(buffer_path):
            with open(buffer_path, 'rb') as f:
                buf_data = pickle.load(f)
            buffer.tree.tree = buf_data['tree_tree']
            buffer.tree.data = buf_data['tree_data']
            buffer.tree.write = buf_data['tree_write']
            buffer.tree.n_entries = buf_data['tree_n_entries']
            buffer.alpha = buf_data['alpha']
            buffer.beta = buf_data['beta']
            buffer.beta_increment = buf_data['beta_increment']
            buffer.epsilon = buf_data['epsilon']
            buffer.abs_err_upper = buf_data['abs_err_upper']
            print(f"Replay buff načítany {len(buffer)}=jeho veľkosť")

    total_episodes = args.episodes
    
    # Definícia fáz tréningu
    random_phase_end = int(total_episodes * 0.1)
    onestep_phase_end = int(total_episodes * 0.5)
    selfplay_phase_end = total_episodes
    
    # Frekvencia aktualizácie opponent_net v self-play
    opponent_update_freq = 500
    
    print(f"\n=== TRAINING PLAN ===")
    print(f"Epizódy 1-{random_phase_end}: Random opponent (10%)")
    print(f"Epizódy {random_phase_end+1}-{onestep_phase_end}: OneStep opponent (40%)")
    print(f"Epizódy {onestep_phase_end+1}-{selfplay_phase_end}: Self-Play (50%)")
    print(f"Self-Play opponent update každých {opponent_update_freq} epizód")
    print("="*25 + "\n")

    for episode in range(start_episode, start_episode + args.episodes):
        # Určenie typu protivníka podľa fázy
        if episode <= random_phase_end:
            opponent_type = 'random'
            phase = "RANDOM FÁZA"
        elif episode <= onestep_phase_end:
            opponent_type = 'onestep'
            phase = "ONESTEP FÁZA"
        else:
            opponent_type = 'self'
            phase = "SELF-PLAY FÁZA"
            
        eps = max(args.eps_end, args.eps_start - ((episode - 1) / total_episodes) * (args.eps_start - args.eps_end))

        # Aktualizácia opponent_net v self-play fáze
        if opponent_type == 'self' and episode % opponent_update_freq == 0:
            opponent_net.load_state_dict(policy_net.state_dict())
            print(f"[Ep {episode}] Opponent net aktualizovaný")

        traj = play_game(policy_net, device, opponent_type, eps, opponent_net)

        for s, a, ns, r, d in traj:
            orig, flip = augment(s, a, ns, r, d)
            buffer.push(*orig)
            buffer.push(*flip)

        updates = 0
        while len(buffer) >= args.batch and updates < args.updates_per_episode:
            batch, idxs, is_weights = buffer.sample(args.batch)
            
            s_batch = torch.from_numpy(np.stack(batch.state)).to(device)
            a_batch = torch.tensor(batch.action, dtype=torch.long, device=device)
            ns_batch = torch.from_numpy(np.stack(batch.next_state)).to(device)
            r_batch = torch.tensor(batch.reward, dtype=torch.float32, device=device)
            d_batch = torch.tensor(batch.done, dtype=torch.float32, device=device)
            is_weights_batch = torch.tensor(is_weights, dtype=torch.float32, device=device)

            q = policy_net(s_batch)
            q_sa = q.gather(1, a_batch.unsqueeze(1)).squeeze(1)

            with torch.no_grad():
                next_q_policy = policy_net(ns_batch)
                mask_next = get_legal_mask_from_state(ns_batch).to(device)
                next_q_policy_masked = masked_greedy(next_q_policy, mask_next)
                best_actions = next_q_policy_masked.max(1)[1]

                q_next_target = target_net(ns_batch)
                q_next_target_masked = masked_greedy(q_next_target, mask_next)
                max_q = q_next_target_masked.gather(1, best_actions.unsqueeze(1)).squeeze(1)

                target = r_batch + (1 - d_batch) * args.gamma * (-max_q)

            td_errors = (q_sa - target).detach().cpu().numpy()
            buffer.update_priorities(idxs, td_errors)

            loss = (is_weights_batch * F.smooth_l1_loss(q_sa, target, reduction='none')).mean()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 1.0)
            optimizer.step()

            global_steps += 1
            updates += 1

            if global_steps % args.sync == 0:
                target_net.load_state_dict(policy_net.state_dict())

        if episode % args.eval_every == 0:
            rate_random = evaluate(policy_net, 'random', args.eval_games, device)
            rate_onestep = evaluate(policy_net, 'onestep', args.eval_games, device)
            
            print(f"Ep {episode:5d} | {phase:17s} | Random: {rate_random:.3f} | OneStep: {rate_onestep:.3f} | Buf: {len(buffer)}")

            if rate_onestep > best_rate:
                torch.save({
                    'policy_net_state_dict': policy_net.state_dict(),
                    'target_net_state_dict': target_net.state_dict(),
                    'opponent_net_state_dict': opponent_net.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_rate': rate_onestep,
                    'global_steps': global_steps,
                    'episode': episode
                }, checkpoint_path)

                with open(buffer_path, 'wb') as f:
                    pickle.dump({
                        'tree_tree': buffer.tree.tree,
                        'tree_data': buffer.tree.data,
                        'tree_write': buffer.tree.write,
                        'tree_n_entries': buffer.tree.n_entries,
                        'alpha': buffer.alpha,
                        'beta': buffer.beta,
                        'beta_increment': buffer.beta_increment,
                        'epsilon': buffer.epsilon,
                        'abs_err_upper': buffer.abs_err_upper
                    }, f)

                torch.save(policy_net.state_dict(), args.save)
                best_rate = rate_onestep
                print(f"Nový max: {best_rate:.3f}")

    print("\n=== FINAL EVA ===")
    print(f"vs Random:  {evaluate(policy_net, 'random', 100, device):.3f}")
    print(f"vs OneStep: {evaluate(policy_net, 'onestep', 100, device):.3f}")
    print(f"vs Smart:   {evaluate(policy_net, 'smart', 50, device):.3f}")

#Eval
@torch.no_grad()
def evaluate(net, opponent='onestep', games=100, device="Cuda"):
    if device is None:
        device = next(net.parameters()).device
    net.eval()
    opp = RandomAgent() if opponent == 'random' else OneStepAgent() if opponent == 'onestep' else SmartAgent()
    wins = 0
    for _ in range(games):
        env = Connect4()
        env.reset()
        while not env.done:
            a = policy_move(net, env, device) if env.current == 1 else opp.select(env)
            env.step(a)
        if env.winner == 1:
            wins += 1
    net.train()
    return wins / games

#Menu
def interactive_interface():
    default_args = argparse.Namespace(
        episodes=5000,
        updates_per_episode=32,
        batch=64,
        gamma=0.99,
        lr=3e-4,
        replay=150000,
        sync=500,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay=15000,
        eval_every=500,
        eval_games=100,
        save='connect4_optimized.pt'
    )

    while True:
        print("\n" + "="*50)
        print("CONNECT 4 - Self-Play DQN")
        print("="*50)
        print("1. Train (Full 30k ep - 10% Random, 40% OneStep, 50% Self-Play)")
        print("2. Train (Quick 10k ep)")
        print("3. Evaluate")
        print("4. Play vs AI")
        print("5. Exit")
        print("="*50)
        
        ch = input("Choice: ")
        
        if ch == '1':
            print("\nFull training with Self-Play")
            full_args = argparse.Namespace(**vars(default_args))
            full_args.episodes = 30000
            train(full_args)
        elif ch == '2':
            print("\nQuick training with Self-Play")
            quick_args = argparse.Namespace(**vars(default_args))
            quick_args.episodes = 10000
            train(quick_args)
        elif ch == '3':
            path = input("Model path [connect4_optimized.pt]: ") or 'connect4_optimized.pt'
            if os.path.exists(path):
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                net = QNET().to(device)
                net.load_state_dict(torch.load(path, map_location=device))
                print("\n=== EVALUATION ===")
                print(f"vs Random:  {evaluate(net, 'random', 100, device):.3f}")
                print(f"vs OneStep: {evaluate(net, 'onestep', 100, device):.3f}")
                print(f"vs Smart:   {evaluate(net, 'smart', 50, device):.3f}")
            else:
                print("Model sa nenašiel")
        elif ch == '4':
            path = input("Model path [connect4_optimized.pt]: ") or 'connect4_optimized.pt'
            if os.path.exists(path):
                if PYGAME_AVAILABLE:
                    print("Spúšťam pygame verziu...")
                    play_vs_human_pygame(path)
                else:
                    print("Pygame nie je nainštalovaný, spúšťam terminál verziu...")
                    play_vs_human_terminal(path)
            else:
                print("Model sa nenašiel")
        elif ch == '5':
            break

if __name__ == '__main__':
    interactive_interface()