import logging
from collections import namedtuple, defaultdict
from enum import Enum
from itertools import product
import gymnasium as gym
from gymnasium.utils import seeding
import numpy as np

class Action(Enum):
    NONE = 0
    NORTH = 1
    SOUTH = 2
    WEST = 3
    EAST = 4
    LOAD = 5

class CellEntity(Enum):
    # entity encodings for grid observations
    OUT_OF_BOUNDS = 0
    EMPTY = 1
    FOOD = 2
    AGENT = 3

class Player:
    def __init__(self):
        self.controller = None
        self.position = None
        self.level = None
        self.field_size = None
        self.score = None
        self.reward = 0
        self.history = None
        self.current_step = None

    def setup(self, position, level, field_size):
        self.history = []
        self.position = position
        self.level = level
        self.field_size = field_size
        self.score = 0
        self.reward = 0

    def set_controller(self, controller):
        self.controller = controller

    def step(self, obs):
        return self.controller._step(obs)

    @property
    def name(self):
        if self.controller:
            return self.controller.name
        else:
            return "Player"

class CustomLBFWarehouse(gym.Env):
    """
    A custom environment based on Level-Based Foraging where agents must lift
    and transport food to a goal location.
    """

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 5,
    }

    action_set = [Action.NORTH, Action.SOUTH, Action.WEST, Action.EAST, Action.LOAD]
    Observation = namedtuple(
        "Observation",
        ["field", "actions", "players", "game_over", "sight", "current_step"],
    )
    PlayerObservation = namedtuple(
        "PlayerObservation", ["position", "level", "history", "reward", "is_self"]
    )  # reward is available only if is_self

    def __init__(
        self,
        players,
        min_player_level,
        max_player_level,
        min_food_level,
        max_food_level,
        field_size,
        max_num_food,
        sight,
        max_episode_steps,
        force_coop,
        goal_position=(0, 0),
        normalize_reward=True,
        grid_observation=False,
        observe_agent_levels=True,
        penalty=0.0,
        render_mode=None,
    ):
        self.logger = logging.getLogger(__name__)
        self.render_mode = render_mode
        self.players = [Player() for _ in range(players)]
        
        # Dimensions
        # self.field = np.zeros(field_size, np.int32)
        # Note: field_size is (rows, cols)
        self.field_dim = field_size
        self.field = np.zeros(field_size, np.int32)
        
        self.penalty = penalty
        self.goal_position = goal_position

        # Food Levels
        if isinstance(min_food_level, (list, tuple, np.ndarray)):
             self.min_food_level = np.array(min_food_level)
        else:
             self.min_food_level = np.array([min_food_level] * max_num_food)

        if max_food_level is None:
             self.max_food_level = None
        elif isinstance(max_food_level, (list, tuple, np.ndarray)):
             self.max_food_level = np.array(max_food_level)
        else:
             self.max_food_level = np.array([max_food_level] * max_num_food)

        self.max_num_food = max_num_food
        self._food_spawned = 0.0

        # Player Levels
        if isinstance(min_player_level, (list, tuple, np.ndarray)):
             self.min_player_level = np.array(min_player_level)
        else:
             self.min_player_level = np.array([min_player_level] * players)

        if isinstance(max_player_level, (list, tuple, np.ndarray)):
             self.max_player_level = np.array(max_player_level)
        else:
             self.max_player_level = np.array([max_player_level] * players)

        self.sight = sight
        self.force_coop = force_coop
        self._game_over = None

        self._rendering_initialized = False
        self._valid_actions = None
        self._max_episode_steps = max_episode_steps

        self._normalize_reward = normalize_reward
        self._grid_observation = grid_observation
        self._observe_agent_levels = observe_agent_levels

        self.action_space = gym.spaces.Tuple(
            tuple([gym.spaces.Discrete(6)] * len(self.players))
        )
        self.observation_space = gym.spaces.Tuple(
            tuple([self._get_observation_space()] * len(self.players))
        )
        
        self.viewer = None
        self.n_agents = len(self.players)
        
        # New State: Carrying
        # Maps (food_row, food_col) -> list of player objects carryring it
        self.carrying = {} 

    def seed(self, seed=None):
        if seed is not None:
            self._np_random, seed = seeding.np_random(seed)

    def _get_observation_space(self):
        # reuse standard implementation but add goal if needed
        # For simplicity, we keep standard LBF observation structure
        # but agents might infer goal from static knowledge or we embed it
        return self._make_gym_obs_space()

    def _make_gym_obs_space(self):
        # Simplified reconstruction of LBF obs space logic
        player_levels = sorted(self.max_player_level)
        max_food_level = (
            max(self.max_food_level)
            if self.max_food_level is not None
            else sum(player_levels[:3])
        )
        
        if not self._grid_observation:
            field_x, field_y = self.field.shape
            max_num_food = self.max_num_food
            
            # Add goal position to observation? 
            # Original LBF: [food_y, food_x, food_lvl] * max_num_food + [p_y, p_x, p_lvl] * n_players
            # We will append goal_y, goal_x (2 floats)
            
            player_obs_len = 3 if self._observe_agent_levels else 2
            
            min_obs = [-1, -1, 0] * max_num_food + [-1, -1, 0] * len(self.players)
            max_obs = [field_x - 1, field_y - 1, max_food_level] * max_num_food + [
                field_x - 1,
                field_y - 1,
                max(self.max_player_level),
            ] * len(self.players)
            
            # Add goal
            min_obs.extend([0, 0])
            max_obs.extend([field_x - 1, field_y - 1])
            
        else:
             # Grid observation support is complex to port fully without errors
             # Skipping for now as user verification requested logic primarily
             raise NotImplementedError("Grid observation not fully ported yet for CustomLBFWarehouse")

        low_obs = np.array(min_obs, dtype=np.float32)
        high_obs = np.array(max_obs, dtype=np.float32)
        return gym.spaces.Box(
            low=low_obs, high=high_obs, shape=[len(low_obs)], dtype=np.float32
        )

    @property
    def field_size(self):
        return self.field.shape

    @property
    def rows(self):
        return self.field_size[0]

    @property
    def cols(self):
        return self.field_size[1]

    @property
    def game_over(self):
        return self._game_over

    def neighborhood(self, row, col, distance=1, ignore_diag=False):
        if not ignore_diag:
            return self.field[
                max(row - distance, 0) : min(row + distance + 1, self.rows),
                max(col - distance, 0) : min(col + distance + 1, self.cols),
            ]
        return (
            self.field[
                max(row - distance, 0) : min(row + distance + 1, self.rows), col
            ].sum()
            + self.field[
                row, max(col - distance, 0) : min(col + distance + 1, self.cols)
            ].sum()
        )

    def adjacent_food_location(self, row, col):
        if row > 0 and self.field[row - 1, col] > 0:
            return row - 1, col
        elif row < self.rows - 1 and self.field[row + 1, col] > 0:
            return row + 1, col
        elif col > 0 and self.field[row, col - 1] > 0:
            return row, col - 1
        elif col < self.cols - 1 and self.field[row, col + 1] > 0:
            return row, col + 1

    def adjacent_players(self, row, col):
        return [
            player
            for player in self.players
            if abs(player.position[0] - row) == 1
            and player.position[1] == col
            or abs(player.position[1] - col) == 1
            and player.position[0] == row
        ]

    def _is_empty_location(self, row, col):
        if self.field[row, col] != 0:
            return False
        for a in self.players:
            if a.position and row == a.position[0] and col == a.position[1]:
                return False
        return True
    
    def spawn_food(self, max_num_food, min_levels, max_levels):
        food_count = 0
        attempts = 0
        min_levels = max_levels if self.force_coop else min_levels
        
        # permute food levels
        food_permutation = self.np_random.permutation(max_num_food)
        min_levels = min_levels[food_permutation]
        max_levels = max_levels[food_permutation]

        while food_count < max_num_food and attempts < 1000:
            attempts += 1
            row = self.np_random.integers(1, self.rows - 1)
            col = self.np_random.integers(1, self.cols - 1)
            
            # Avoid goal
            if (row, col) == self.goal_position:
                continue

            if (
                self.neighborhood(row, col).sum() > 0
                or self.neighborhood(row, col, distance=2, ignore_diag=True) > 0
                or not self._is_empty_location(row, col)
            ):
                continue

            self.field[row, col] = (
                min_levels[food_count]
                if min_levels[food_count] == max_levels[food_count]
                else self.np_random.integers(
                    min_levels[food_count], max_levels[food_count] + 1
                )
            )
            food_count += 1
        self._food_spawned = self.field.sum()

    def spawn_players(self, min_player_levels, max_player_levels):
        player_permutation = self.np_random.permutation(len(self.players))
        min_player_levels = min_player_levels[player_permutation]
        max_player_levels = max_player_levels[player_permutation]
        for player, min_player_level, max_player_level in zip(
            self.players, min_player_levels, max_player_levels
        ):
            attempts = 0
            player.reward = 0
            while attempts < 1000:
                row = self.np_random.integers(0, self.rows)
                col = self.np_random.integers(0, self.cols)
                if self._is_empty_location(row, col) and (row, col) != self.goal_position:
                    player.setup(
                        (row, col),
                        self.np_random.integers(min_player_level, max_player_level + 1),
                        self.field_dim,
                    )
                    break
                attempts += 1

    def _gen_valid_moves(self):
        self._valid_actions = {
            player: [
                action for action in Action if self._is_valid_action(player, action)
            ]
            for player in self.players
        }

    def _is_valid_action(self, player, action):
        if action == Action.NONE:
            return True
        elif action == Action.NORTH:
            return (
                player.position[0] > 0
                # and self.field[player.position[0] - 1, player.position[1]] == 0
                # Relax valid action check: can try to move into anything, collision logic handles it
            ) 
        elif action == Action.SOUTH:
            return (
                player.position[0] < self.rows - 1
                # and self.field[player.position[0] + 1, player.position[1]] == 0
            )
        elif action == Action.WEST:
            return (
                player.position[1] > 0
                # and self.field[player.position[0], player.position[1] - 1] == 0
            )
        elif action == Action.EAST:
            return (
                player.position[1] < self.cols - 1
                # and self.field[player.position[0], player.position[1] + 1] == 0
            )
        elif action == Action.LOAD:
            return self.adjacent_food_location(*player.position) is not None
        return False

    def reset(self, seed=None, options=None):
        if seed is not None:
            super().reset(seed=seed, options=options)
        
        self.field = np.zeros(self.field_dim, np.int32)
        self.spawn_players(self.min_player_level, self.max_player_level)
        player_levels = sorted([player.level for player in self.players])

        self.spawn_food(
            self.max_num_food,
            min_levels=self.min_food_level,
            max_levels=self.max_food_level
            if self.max_food_level is not None
            else np.array([sum(player_levels[:3])] * self.max_num_food),
        )
        self.current_step = 0
        self._game_over = False
        self.carrying = {}
        self._gen_valid_moves()

        return self._make_gym_obs(), {}

    def step(self, actions):
        self.current_step += 1
        for p in self.players:
            p.reward = 0

        # Create dict of actions
        player_actions = {}
        for i, (p, a) in enumerate(zip(self.players, actions)):
            act = Action(a)
            # if act in self._valid_actions[p]:
            player_actions[p] = act
            # else:
            #     player_actions[p] = Action.NONE
        
        # 1. Processing Loading
        loading_attempts = defaultdict(list)
        for p, a in player_actions.items():
            if a == Action.LOAD:
                loc = self.adjacent_food_location(*p.position)
                if loc:
                    loading_attempts[loc].append(p)
        
        # Check levels and update carrying status
        for food_loc, loaders in loading_attempts.items():
            if food_loc in self.carrying:
                continue 
                
            food_lvl = self.field[food_loc]
            loader_lvl = sum(l.level for l in loaders)
            
            if loader_lvl >= food_lvl:
                self.carrying[food_loc] = loaders
        
        # 2. Processing Movement
        next_positions = {} # p -> (r, c)
        food_next_positions = {} # (r, c) -> (nr, nc)
        
        deltas = {
            Action.NORTH: (-1, 0),
            Action.SOUTH: (1, 0),
            Action.WEST: (0, -1),
            Action.EAST: (0, 1),
            Action.NONE: (0, 0),
            Action.LOAD: (0, 0),
        }
        
        processed_agents = set()
        
        # A. Resolve Food Group intentions
        for food_loc, carriers in self.carrying.items():
            acts = [player_actions.get(c, Action.NONE) for c in carriers]
            
            first_act = acts[0] if acts else Action.NONE
            consistent = all(a == first_act for a in acts) and first_act in [Action.NORTH, Action.SOUTH, Action.WEST, Action.EAST]
            
            if consistent:
                dr, dc = deltas[first_act]
                fr, fc = food_loc
                nfr, nfc = fr + dr, fc + dc
                
                # Boundary check for food
                food_valid = 0 <= nfr < self.rows and 0 <= nfc < self.cols
                
                # Boundary check for all agents
                agents_valid = True
                if food_valid:
                    for c in carriers:
                         cr, cc = c.position
                         ncr, ncc = cr + dr, cc + dc
                         if not (0 <= ncr < self.rows and 0 <= ncc < self.cols):
                             agents_valid = False
                             break
                
                if food_valid and agents_valid:
                    food_next_positions[food_loc] = (nfr, nfc)
                    for c in carriers:
                        cr, cc = c.position
                        next_positions[c] = (cr + dr, cc + dc)
                    processed_agents.update(carriers)
                else:
                    # Hit wall (food or agent), stay put
                    food_next_positions[food_loc] = food_loc
                    for c in carriers:
                        next_positions[c] = c.position
                    processed_agents.update(carriers)
            else:
                food_next_positions[food_loc] = food_loc
                for c in carriers:
                    next_positions[c] = c.position
                processed_agents.update(carriers)

        # B. Resolve Independent Agents
        for p in self.players:
            if p not in processed_agents:
                act = player_actions[p]
                if act in [Action.NORTH, Action.SOUTH, Action.WEST, Action.EAST]:
                    dr, dc = deltas[act]
                    pr, pc = p.position
                    npr, npc = pr + dr, pc + dc
                    
                    if 0 <= npr < self.rows and 0 <= npc < self.cols:
                         next_positions[p] = (npr, npc)
                    else:
                         next_positions[p] = p.position
                else:
                    next_positions[p] = p.position

        # 3. Collision Resolution
        
        # Iterative solver
        stable = False
        iter_count = 0
        while not stable and iter_count < 10:
            stable = True
            iter_count += 1
            
            # Map usage
            current_usage = defaultdict(list)
            for p, pos in next_positions.items():
                current_usage[pos].append(p)
            for f, pos in food_next_positions.items():
                current_usage[pos].append(f)

            to_revert = set()
            
            for pos, users in current_usage.items():
                # Conflict if > 1 user
                if len(users) > 1:
                    for u in users: to_revert.add(u)
                
                # Conflict if hitting static food (food in field but not in food_next_positions keys)
                if self.field[pos] > 0 and pos not in food_next_positions: 
                    for u in users: to_revert.add(u)
            
            if not to_revert:
                break
                
            stable = False
            for u in to_revert:
                if isinstance(u, tuple): # Food
                    food_next_positions[u] = u
                    if u in self.carrying:
                        for c in self.carrying[u]:
                             if next_positions[c] != c.position:
                                 next_positions[c] = c.position
                                 stable = False # Recheck needed
                elif isinstance(u, Player):
                    next_positions[u] = u.position
                    # Check if carrier, if so revert food
                    for f_loc, carriers in self.carrying.items():
                        if u in carriers:
                            if food_next_positions[f_loc] != f_loc:
                                food_next_positions[f_loc] = f_loc
                                stable = False # Recheck
                            # Revert all peers too (will be caught in next loop iteration via food revert, but let's be eager)

        # 4. Execute Moves
        new_field = np.copy(self.field)
        
        # Clear moving foods
        for old_pos, new_pos in food_next_positions.items():
            if old_pos != new_pos:
                new_field[old_pos] = 0
        
        # Set new food pos
        for old_pos, new_pos in food_next_positions.items():
            if old_pos != new_pos:
                new_field[new_pos] = self.field[old_pos]
                
        # Handle carrying key updates
        new_carrying = {}
        for old_pos, carriers in self.carrying.items():
            new_pos = food_next_positions[old_pos]
            new_carrying[new_pos] = carriers
        self.carrying = new_carrying
        
        self.field = new_field
        
        for p, new_pos in next_positions.items():
            p.position = new_pos
            
        # 5. Check Goal
        delivered_foods = []
        for f_pos, carriers in self.carrying.items():
            if f_pos == self.goal_position:
                delivered_foods.append(f_pos)
                
                food_val = self.field[f_pos] 
                
                for c in carriers:
                    reward = float(c.level * food_val)
                    if self._normalize_reward:
                         reward = reward / 10.0 # arbitrary scaling
                    c.reward += reward
                    c.score += c.reward
                
                self.field[f_pos] = 0
                
        for f in delivered_foods:
            del self.carrying[f]

        self._game_over = (
            self.field.sum() == 0 or self._max_episode_steps <= self.current_step
        )
        self._gen_valid_moves()

        return self._make_gym_obs(), [p.reward for p in self.players], self._game_over, False, {}

    def _make_gym_obs(self):
        obs_dim = self.observation_space[0].shape[0]
        
        # Foods
        food_indices = np.transpose(np.nonzero(self.field))
        food_list = sorted([tuple(f) for f in food_indices])
        
        # Common Obs
        food_obs = []
        for i in range(self.max_num_food):
            if i < len(food_list):
                 y, x = food_list[i]
                 food_obs.extend([y, x, self.field[y, x]])
            else:
                 food_obs.extend([-1, -1, 0])
         
        obs_list = []
        player_obs_len = 3 if self._observe_agent_levels else 2
        
        for i, p_self in enumerate(self.players):
             p_obs = []
             p_obs.extend(food_obs)
             
             # Reorder players: Self, then others
             ordered_players = [p_self] + [p for p in self.players if p is not p_self]
             
             for p in ordered_players:
                 p_obs.extend([p.position[0], p.position[1]])
                 if self._observe_agent_levels:
                     p_obs.append(p.level)
                     
             # Goal
             p_obs.extend([self.goal_position[0], self.goal_position[1]])
             
             obs_list.append(np.array(p_obs, dtype=np.float32))
             
        return tuple(obs_list)
        
    def render(self, mode="human"):
        if not self._rendering_initialized:
            self._init_render()

        return self.viewer.render(self, return_rgb_array=mode == "rgb_array")

    def _init_render(self):
        from .rendering import Viewer
        self.viewer = Viewer((self.rows, self.cols))
        self._rendering_initialized = True

    def close(self):
        if self.viewer:
            self.viewer.close()
