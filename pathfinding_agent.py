import pygame
import random
import math
import heapq
import time
import sys

# ─── Constants ───────────────────────────────────────────────────────────────
WIDTH, HEIGHT = 900, 700
PANEL_WIDTH = 220
GRID_AREA_WIDTH = WIDTH - PANEL_WIDTH

COLORS = {
    'bg':         (15, 15, 25),
    'grid_line':  (40, 40, 60),
    'empty':      (25, 25, 40),
    'wall':       (80, 80, 100),
    'start':      (0, 220, 100),
    'goal':       (220, 50, 80),
    'frontier':   (240, 200, 0),   # Yellow
    'visited':    (60, 100, 200),  # Blue
    'path':       (0, 230, 130),   # Green
    'agent':      (255, 140, 0),   # Orange
    'panel_bg':   (20, 20, 35),
    'btn':        (50, 50, 80),
    'btn_hover':  (70, 70, 110),
    'btn_active': (0, 150, 255),
    'text':       (220, 220, 240),
    'text_dim':   (120, 120, 150),
    'accent':     (0, 180, 255),
}

FPS = 60

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Dynamic Pathfinding Agent — AI Assignment")
clock = pygame.time.Clock()

font_title = pygame.font.SysFont("consolas", 16, bold=True)
font_label = pygame.font.SysFont("consolas", 13)
font_small = pygame.font.SysFont("consolas", 11)


# ─── Grid ────────────────────────────────────────────────────────────────────
class Grid:
    def __init__(self, rows, cols):
        self.rows = rows
        self.cols = cols
        self.cell_w = GRID_AREA_WIDTH // cols
        self.cell_h = HEIGHT // rows
        self.walls = set()
        self.start = (0, 0)
        self.goal = (rows - 1, cols - 1)

    def random_maze(self, density=0.30):
        self.walls.clear()
        total = self.rows * self.cols
        count = int(total * density)
        candidates = [(r, c) for r in range(self.rows) for c in range(self.cols)
                      if (r, c) != self.start and (r, c) != self.goal]
        chosen = random.sample(candidates, min(count, len(candidates)))
        self.walls = set(chosen)

    def toggle_wall(self, r, c):
        if (r, c) == self.start or (r, c) == self.goal:
            return
        if (r, c) in self.walls:
            self.walls.discard((r, c))
        else:
            self.walls.add((r, c))

    def pixel_to_cell(self, px, py):
        c = px // self.cell_w
        r = py // self.cell_h
        if 0 <= r < self.rows and 0 <= c < self.cols:
            return r, c
        return None

    def cell_rect(self, r, c):
        return pygame.Rect(c * self.cell_w, r * self.cell_h, self.cell_w - 1, self.cell_h - 1)

    def neighbors(self, r, c):
        dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        result = []
        for dr, dc in dirs:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols and (nr, nc) not in self.walls:
                result.append((nr, nc))
        return result

    def draw(self, surface, visited=set(), frontier=set(), path=[], agent_pos=None):
        for r in range(self.rows):
            for c in range(self.cols):
                rect = self.cell_rect(r, c)
                node = (r, c)
                if node in self.walls:
                    color = COLORS['wall']
                elif node == self.start:
                    color = COLORS['start']
                elif node == self.goal:
                    color = COLORS['goal']
                elif node in path:
                    color = COLORS['path']
                elif node in frontier:
                    color = COLORS['frontier']   # Yellow — checked BEFORE visited
                elif node in visited:
                    color = COLORS['visited']    # Blue
                else:
                    color = COLORS['empty']
                pygame.draw.rect(surface, color, rect)

        if agent_pos:
            r, c = agent_pos
            rect = self.cell_rect(r, c)
            cx, cy = rect.centerx, rect.centery
            rad = min(self.cell_w, self.cell_h) // 3
            pygame.draw.circle(surface, COLORS['agent'], (cx, cy), rad)


# ─── Heuristics ──────────────────────────────────────────────────────────────
def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def euclidean(a, b):
    return math.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)


# ─── Search Algorithms — step-by-step frontier + visited snapshots ────────────
def gbfs(grid, start, goal, heuristic_fn):
    """Greedy Best-First Search
    Returns: (path, steps)  where steps = [(visited_frozenset, frontier_frozenset), ...]
    """
    open_heap = []
    heapq.heappush(open_heap, (heuristic_fn(start, goal), start))
    came_from = {start: None}
    visited_set = set()
    frontier_set = {start}
    steps = []

    while open_heap:
        _, current = heapq.heappop(open_heap)
        if current in visited_set:
            continue
        frontier_set.discard(current)
        visited_set.add(current)
        steps.append((frozenset(visited_set), frozenset(frontier_set)))

        if current == goal:
            return reconstruct_path(came_from, goal), steps

        for nb in grid.neighbors(*current):
            if nb not in came_from:
                came_from[nb] = current
                heapq.heappush(open_heap, (heuristic_fn(nb, goal), nb))
                frontier_set.add(nb)

    return [], steps


def astar(grid, start, goal, heuristic_fn):
    """A* Search
    Returns: (path, steps)  where steps = [(visited_frozenset, frontier_frozenset), ...]
    """
    open_heap = []
    heapq.heappush(open_heap, (0, start))
    came_from = {start: None}
    g_score = {start: 0}
    visited_set = set()
    frontier_set = {start}
    steps = []

    while open_heap:
        f, current = heapq.heappop(open_heap)
        if current in visited_set:
            continue
        frontier_set.discard(current)
        visited_set.add(current)
        steps.append((frozenset(visited_set), frozenset(frontier_set)))

        if current == goal:
            return reconstruct_path(came_from, goal), steps

        for nb in grid.neighbors(*current):
            tentative_g = g_score[current] + 1
            if nb not in g_score or tentative_g < g_score[nb]:
                g_score[nb] = tentative_g
                f_score = tentative_g + heuristic_fn(nb, goal)
                came_from[nb] = current
                heapq.heappush(open_heap, (f_score, nb))
                frontier_set.add(nb)

    return [], steps


def reconstruct_path(came_from, goal):
    path = []
    node = goal
    while node is not None:
        path.append(node)
        node = came_from.get(node)
    path.reverse()
    return path


# ─── Button ──────────────────────────────────────────────────────────────────
class Button:
    def __init__(self, x, y, w, h, label, toggle=False):
        self.rect = pygame.Rect(x, y, w, h)
        self.label = label
        self.toggle = toggle
        self.active = False
        self.hovered = False

    def draw(self, surface):
        if self.active:
            color = COLORS['btn_active']
        elif self.hovered:
            color = COLORS['btn_hover']
        else:
            color = COLORS['btn']
        pygame.draw.rect(surface, color, self.rect, border_radius=6)
        pygame.draw.rect(surface, COLORS['accent'], self.rect, 1, border_radius=6)
        txt = font_label.render(self.label, True, COLORS['text'])
        surface.blit(txt, txt.get_rect(center=self.rect.center))

    def check_hover(self, pos):
        self.hovered = self.rect.collidepoint(pos)

    def is_clicked(self, pos):
        return self.rect.collidepoint(pos)


# ─── Slider ──────────────────────────────────────────────────────────────────
class Slider:
    def __init__(self, x, y, w, label, min_val, max_val, default):
        self.x, self.y, self.w = x, y, w
        self.label = label
        self.min_val = min_val
        self.max_val = max_val
        self.value = default
        self.dragging = False

    @property
    def handle_x(self):
        ratio = (self.value - self.min_val) / (self.max_val - self.min_val)
        return int(self.x + ratio * self.w)

    def draw(self, surface):
        txt = font_label.render(f"{self.label}: {self.value}", True, COLORS['text'])
        surface.blit(txt, (self.x, self.y - 18))
        pygame.draw.line(surface, COLORS['grid_line'], (self.x, self.y + 6), (self.x + self.w, self.y + 6), 3)
        pygame.draw.circle(surface, COLORS['accent'], (self.handle_x, self.y + 6), 8)

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN:
            hx, hy = self.handle_x, self.y + 6
            if math.dist((hx, hy), event.pos) <= 10:
                self.dragging = True
        elif event.type == pygame.MOUSEBUTTONUP:
            self.dragging = False
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            ratio = (event.pos[0] - self.x) / self.w
            ratio = max(0.0, min(1.0, ratio))
            self.value = int(self.min_val + ratio * (self.max_val - self.min_val))


# ─── App ─────────────────────────────────────────────────────────────────────
class App:
    def __init__(self):
        self.rows = 20
        self.cols = 25
        self.grid = Grid(self.rows, self.cols)
        self.grid.random_maze(0.30)

        self.algorithm = "A*"
        self.heuristic  = "Manhattan"

        # Animation state
        self.steps = []       # list of (visited_frozenset, frontier_frozenset)
        self.anim_step = 0
        self.anim_done = False
        self.animating = False

        self.path = []
        self.agent_pos = None
        self.agent_index = 0
        self.moving = False
        self.move_timer = 0

        self.dynamic_mode = False
        self.spawn_prob = 0.02

        self.metrics = {"nodes": 0, "cost": 0, "time_ms": 0}
        self.status = "Ready — Press Run!"

        PX = GRID_AREA_WIDTH + 10
        BW = PANEL_WIDTH - 20
        self.btns = {
            "run":       Button(PX, 50,  BW, 34, "▶  Run Search"),
            "clear":     Button(PX, 95,  BW, 34, "Clear Path"),
            "maze":      Button(PX, 140, BW, 34, "New Maze"),
            "alg_astar": Button(PX, 210, BW//2-3, 30, "A*",    toggle=True),
            "alg_gbfs":  Button(PX+BW//2+3, 210, BW//2-3, 30, "GBFS",  toggle=True),
            "heu_man":   Button(PX, 255, BW//2-3, 30, "Manh.", toggle=True),
            "heu_euc":   Button(PX+BW//2+3, 255, BW//2-3, 30, "Eucl.", toggle=True),
            "dynamic":   Button(PX, 310, BW, 34, "Dynamic OFF", toggle=True),
            "set_start": Button(PX, 370, BW, 30, "Set Start"),
            "set_goal":  Button(PX, 405, BW, 30, "Set Goal"),
        }
        self.btns["alg_astar"].active = True
        self.btns["heu_man"].active   = True
        self.setting_start = False
        self.setting_goal  = False

        self.sl_rows    = Slider(PX, 490, BW-10, "Rows",     5, 40, self.rows)
        self.sl_cols    = Slider(PX, 540, BW-10, "Cols",     5, 50, self.cols)
        self.sl_density = Slider(PX, 590, BW-10, "Density%", 5, 70, 30)
        self.sl_speed   = Slider(PX, 640, BW-10, "Speed",    1, 20, 5)

    def heuristic_fn(self):
        return manhattan if self.heuristic == "Manhattan" else euclidean

    def run_search(self):
        t0 = time.time()
        if self.algorithm == "A*":
            path, steps = astar(self.grid, self.grid.start, self.grid.goal, self.heuristic_fn())
        else:
            path, steps = gbfs(self.grid, self.grid.start, self.grid.goal, self.heuristic_fn())
        elapsed = (time.time() - t0) * 1000

        self.path = path
        self.steps = steps
        self.anim_step = 0
        self.anim_done = False
        self.animating = True
        self.moving = False
        self.agent_pos = self.grid.start
        self.agent_index = 0

        self.metrics = {
            "nodes":   len(steps),
            "cost":    len(path) - 1 if path else 0,
            "time_ms": round(elapsed, 2)
        }
        self.status = "Visualizing..." if path else "No path found!"

    def replan(self):
        if not self.agent_pos:
            return
        if self.algorithm == "A*":
            path, _ = astar(self.grid, self.agent_pos, self.grid.goal, self.heuristic_fn())
        else:
            path, _ = gbfs(self.grid, self.agent_pos, self.grid.goal, self.heuristic_fn())
        self.path = path
        self.agent_index = 0
        self.status = "Re-planned!" if path else "No path found!"

    def spawn_dynamic_obstacle(self):
        if not self.path:
            return
        r = random.randint(0, self.grid.rows - 1)
        c = random.randint(0, self.grid.cols - 1)
        node = (r, c)
        if node in (self.grid.start, self.grid.goal, self.agent_pos):
            return
        if node not in self.grid.walls:
            self.grid.walls.add(node)
            if node in self.path:
                self.replan()

    def handle_events(self):
        mouse_pos = pygame.mouse.get_pos()
        for btn in self.btns.values():
            btn.check_hover(mouse_pos)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()

            for sl in [self.sl_rows, self.sl_cols, self.sl_density, self.sl_speed]:
                sl.handle_event(event)

            if event.type == pygame.MOUSEBUTTONDOWN:
                pos = event.pos
                if pos[0] < GRID_AREA_WIDTH:
                    cell = self.grid.pixel_to_cell(pos[0], pos[1])
                    if cell:
                        if self.setting_start:
                            self.grid.start = cell
                            self.setting_start = False
                            self.status = "Start set!"
                        elif self.setting_goal:
                            self.grid.goal = cell
                            self.setting_goal = False
                            self.status = "Goal set!"
                        else:
                            self.grid.toggle_wall(*cell)
                else:
                    B = self.btns
                    if B["run"].is_clicked(pos):
                        self.run_search()
                    elif B["clear"].is_clicked(pos):
                        self.steps = []; self.path = []
                        self.anim_step = 0; self.anim_done = False
                        self.animating = False; self.moving = False
                        self.agent_pos = None; self.status = "Cleared"
                    elif B["maze"].is_clicked(pos):
                        self.rows = self.sl_rows.value
                        self.cols = self.sl_cols.value
                        self.grid = Grid(self.rows, self.cols)
                        self.grid.random_maze(self.sl_density.value / 100)
                        self.steps = []; self.path = []
                        self.anim_step = 0; self.anim_done = False
                        self.animating = False; self.moving = False
                        self.agent_pos = None; self.status = "New maze!"
                    elif B["alg_astar"].is_clicked(pos):
                        self.algorithm = "A*"
                        B["alg_astar"].active = True; B["alg_gbfs"].active = False
                    elif B["alg_gbfs"].is_clicked(pos):
                        self.algorithm = "GBFS"
                        B["alg_gbfs"].active = True; B["alg_astar"].active = False
                    elif B["heu_man"].is_clicked(pos):
                        self.heuristic = "Manhattan"
                        B["heu_man"].active = True; B["heu_euc"].active = False
                    elif B["heu_euc"].is_clicked(pos):
                        self.heuristic = "Euclidean"
                        B["heu_euc"].active = True; B["heu_man"].active = False
                    elif B["dynamic"].is_clicked(pos):
                        self.dynamic_mode = not self.dynamic_mode
                        B["dynamic"].label  = "Dynamic ON"  if self.dynamic_mode else "Dynamic OFF"
                        B["dynamic"].active = self.dynamic_mode
                    elif B["set_start"].is_clicked(pos):
                        self.setting_start = True; self.setting_goal = False
                        self.status = "Click grid → Start"
                    elif B["set_goal"].is_clicked(pos):
                        self.setting_goal = True; self.setting_start = False
                        self.status = "Click grid → Goal"

        # Hold mouse to draw walls
        if pygame.mouse.get_pressed()[0]:
            pos = pygame.mouse.get_pos()
            if pos[0] < GRID_AREA_WIDTH and not self.setting_start and not self.setting_goal:
                cell = self.grid.pixel_to_cell(pos[0], pos[1])
                if cell and cell != self.grid.start and cell != self.grid.goal:
                    self.grid.walls.add(cell)

    def update(self):
        speed = self.sl_speed.value

        # Animate search steps (visited + frontier)
        if self.animating and not self.anim_done:
            for _ in range(speed):
                if self.anim_step < len(self.steps):
                    self.anim_step += 1
                else:
                    self.anim_done = True
                    self.moving = bool(self.path)
                    self.status = "Moving agent..." if self.path else "No path found!"
                    break

        # Move agent along path
        if self.moving and self.path:
            self.move_timer += 1
            if self.move_timer >= max(1, FPS // (speed * 3)):
                self.move_timer = 0
                if self.agent_index < len(self.path):
                    self.agent_pos = self.path[self.agent_index]
                    self.agent_index += 1
                    if self.dynamic_mode and random.random() < self.spawn_prob:
                        self.spawn_dynamic_obstacle()
                    if self.agent_pos == self.grid.goal:
                        self.moving = False
                        self.status = "Goal reached! ✓"

    def draw_panel(self):
        PX = GRID_AREA_WIDTH
        pygame.draw.rect(screen, COLORS['panel_bg'], (PX, 0, PANEL_WIDTH, HEIGHT))
        pygame.draw.line(screen, COLORS['accent'], (PX, 0), (PX, HEIGHT), 1)

        screen.blit(font_title.render("PATHFINDING AI", True, COLORS['accent']), (PX + 10, 15))

        for label, y in [("ALGORITHM", 195), ("HEURISTIC", 242),
                          ("PLACEMENT", 357), ("GRID SETTINGS", 465)]:
            screen.blit(font_small.render(label, True, COLORS['text_dim']), (PX + 10, y))

        for btn in self.btns.values():
            btn.draw(screen)
        for sl in [self.sl_rows, self.sl_cols, self.sl_density, self.sl_speed]:
            sl.draw(screen)

        # Metrics
        my = 660
        screen.blit(font_label.render("── METRICS ──", True, COLORS['accent']), (PX + 30, my))
        my += 20
        labels = {"nodes": "Nodes", "cost": "Cost", "time_ms": "Time(ms)"}
        for k, v in self.metrics.items():
            screen.blit(font_small.render(f"{labels[k]}: {v}", True, COLORS['text']), (PX + 10, my))
            my += 15

        screen.blit(font_small.render(self.status[:28], True, (100, 255, 150)), (PX + 10, HEIGHT - 18))

    def draw_legend(self):
        items = [
            (COLORS['start'],    "Start"),
            (COLORS['goal'],     "Goal"),
            (COLORS['agent'],    "Agent"),
            (COLORS['path'],     "Path"),
            (COLORS['visited'],  "Visited"),
            (COLORS['frontier'], "Frontier"),
            (COLORS['wall'],     "Wall"),
        ]
        x, y = 5, HEIGHT - 20
        for color, label in items:
            pygame.draw.rect(screen, color, (x, y, 12, 12))
            txt = font_small.render(label, True, COLORS['text'])
            screen.blit(txt, (x + 15, y))
            x += txt.get_width() + 30

    def run(self):
        while True:
            clock.tick(FPS)
            self.handle_events()
            self.update()
            screen.fill(COLORS['bg'])

            # Get current animation frame
            if self.steps and self.anim_step > 0:
                idx = min(self.anim_step - 1, len(self.steps) - 1)
                cur_visited, cur_frontier = self.steps[idx]
            else:
                cur_visited, cur_frontier = set(), set()

            path_to_show = list(self.path) if self.anim_done else []

            self.grid.draw(screen, cur_visited, cur_frontier, path_to_show, self.agent_pos)
            self.draw_legend()
            self.draw_panel()
            pygame.display.flip()


# ─── Entry Point ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = App()
    app.run()
