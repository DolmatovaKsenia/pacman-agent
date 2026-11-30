# YAMO GROUP -> BARBOSA, DOLMATOVA, MARTINEZ

import heapq
import math
import itertools
import os
import random
import time
import traceback
from collections import deque

from contest.capture_agents import CaptureAgent
from contest.game import Directions, Configuration, Actions
from contest.util import nearest_point

# small tuning constants we found with our test games
CAP_ALWAYS = 0
OPEN_RACE_FOOD = 40
CAP_EXIT_W = 40
CAP_ROUTE = 0

# settings for tracking where the enemies probably are
TRACK_SONAR = 6
TRACK_SIGHT = 5

# this class keeps a probability map of where each enemy could be
class EnemyTracker(object):

    def __init__(self, agent, game_state):
        walls = game_state.get_walls()
        self.cells = [(x, y) for x in range(walls.width) for y in range(walls.height) if not walls[x][y]]
        self.idx = {c: i for i, c in enumerate(self.cells)}
        self.V = len(self.cells)
        self.nb = []
        for (x, y) in self.cells:
            self.nb.append([self.idx[p] for p in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)) if p in self.idx])
        half = walls.width // 2
        red = game_state.is_on_red_team(agent.index)
        self.red = red
        self.our_side = [(c[0] < half) == red for c in self.cells]
        self.team = sorted(agent.get_team(game_state))
        self.opps = sorted(agent.get_opponents(game_state))
        self.start = {o: self.idx[game_state.get_initial_agent_position(o)] for o in self.opps}
        self.belief = {}
        for o in self.opps:
            b = [0.0] * self.V
            b[self.start[o]] = 1.0
            self.belief[o] = b
        self.updates = 0
        self.last_food = None
        self.last_caps = None
        self.last_turn = None

    # moves the belief one step forward (enemy could go to any neighbour)
    def elapse(self, o):
        b, nb = self.belief[o], self.nb
        new = [0.0] * self.V
        for i in range(self.V):
            p = b[i]
            if p > 0:
                ns = nb[i]
                share = p / (len(ns) + 1)
                new[i] += share
                for n in ns:
                    new[n] += share
        self.belief[o] = new

    # updates the belief with the noisy distance we get each turn
    def condition(self, b, nd, my_pos, team_pos, is_pacman):
        cells, side = self.cells, self.our_side
        mx, my = my_pos
        new = [0.0] * self.V
        total = 0.0
        for i in range(self.V):
            p = b[i]
            if p <= 0 or side[i] != is_pacman:
                continue
            x, y = cells[i]
            if nd is not None and abs(abs(x - mx) + abs(y - my) - nd) > TRACK_SONAR:
                continue
            seen = False
            for tp in team_pos:
                if tp is not None and abs(x - tp[0]) + abs(y - tp[1]) <= TRACK_SIGHT:
                    seen = True
                    break
            if seen:
                continue
            new[i] = p
            total += p
        if total <= 0:
            return None
        inv = 1.0 / total
        return [p * inv for p in new]

    # called every turn to refresh what we know about the enemies
    def update(self, agent, obs):

        turn = obs.data.timeleft
        if self.last_turn == turn:
            return
        self.last_turn = turn
        me = agent.index
        if self.updates > 0 or me != 0:
            mover = (me - 1) % 4
            if mover in self.opps:
                self.elapse(mover)
        self.updates += 1
        mover = (me - 1) % 4

        if self.red:
            food = set(obs.get_red_food().as_list())
            caps = set(obs.get_red_capsules())
        else:
            food = set(obs.get_blue_food().as_list())
            caps = set(obs.get_blue_capsules())
        eaten = []
        if self.last_food is not None:
            eaten = [self.idx[f] for f in self.last_food - food] + [self.idx[c] for c in self.last_caps - caps]
        self.last_food, self.last_caps = food, caps

        team_pos = [obs.get_agent_position(t) for t in self.team]
        noisy = obs.get_agent_distances()
        my_pos = obs.get_agent_position(me)
        for o in self.opps:
            pos = obs.get_agent_position(o)
            st = obs.get_agent_state(o)
            if pos is not None:
                b = [0.0] * self.V
                b[self.idx[nearest_point(pos)]] = 1.0
                self.belief[o] = b
                continue
            if eaten and o == mover:
                b = [0.0] * self.V
                for e in eaten:
                    b[e] = 1.0 / len(eaten)
                self.belief[o] = b
                continue
            nd = noisy[o] if noisy is not None else None
            new = self.condition(self.belief[o], nd, my_pos, team_pos, st.is_pacman)
            if new is None:
                b0 = [0.0] * self.V
                b0[self.start[o]] = 1.0
                new = self.condition(b0, nd, my_pos, team_pos, st.is_pacman)
                if new is None:
                    new = self.condition([1.0] * self.V, nd, my_pos, team_pos, st.is_pacman)
                if new is None:
                    new = [1.0 / self.V] * self.V
            self.belief[o] = new

    def mark_dead(self, o):
        b = [0.0] * self.V
        b[self.start[o]] = 1.0
        self.belief[o] = b

    # returns the most likely position of an enemy
    def estimate(self, o):
        b = self.belief[o]
        return self.cells[max(range(self.V), key=b.__getitem__)]

    # puts the estimated enemy positions into the observation
    def fill(self, obs):

        for o in self.opps:
            st = obs.data.agent_states[o]
            if st.configuration is None:
                st.configuration = Configuration(self.estimate(o), Directions.STOP)
        return obs

TRACKERS = {}

# both agents share one tracker so they agree on enemy positions
def get_tracker(agent, game_state):
    key = (id(agent.team_key), agent.red)
    tr = TRACKERS.get(key)
    if tr is None:
        tr = EnemyTracker(agent, game_state)
        TRACKERS[key] = tr
    return tr

# which pair of agents we use (attacker + keeper)
PLAN = 'adaptive'
PLANS = {
    'apex':         ('RoleAttacker', 'RoleGuard', {}),
    'capsule_race': ('CapsuleRusher', 'CapsuleKeeper', {}),
    'two_roles':    ('RoleAttacker', 'RoleGuard', {'ROLES_AFTER': 0}),
    'flex':         ('FlexAgent', 'FlexAgent', {}),
    'adaptive':     ('AdaptiveRusher', 'AdaptiveKeeper', {}),
}
PLAN_DEFAULTS = {'ROLES_AFTER': 15}

# builds our two agents
def create_team(first_index, second_index, is_red,
                first=None, second=None, num_training=0, plan=None):
    plan = plan or os.environ.get('OREO_PLAN') or PLAN
    if plan not in PLANS:
        plan = 'apex'
    p_first, p_second, overrides = PLANS[plan]
    for k, v in PLAN_DEFAULTS.items():
        setattr(PlannerAgentBase, k, overrides.get(k, v))
    agents = {cls.__name__: cls for cls in (PlannerAttacker, PlannerDefender, FlexAgent, RoleAttacker, RoleGuard,
                                            CapsuleRusher, CapsuleKeeper, AdaptiveRusher, AdaptiveKeeper)}
    team = [agents[first or p_first](first_index), agents[second or p_second](second_index)]
    key = object()
    for a in team:
        a.team_key = key
    return team

STEPS = {(0, 1): Directions.NORTH, (0, -1): Directions.SOUTH,
         (1, 0): Directions.EAST, (-1, 0): Directions.WEST}
INF = float('inf')
MOVE_TIME_BUDGET = 0.8

# the pddl style domain we used to design the attack planner
PACMAN_DOMAIN = """\
(define (domain pacman-strategy)
  (:requirements :strips :typing :action-costs)
  (:types target count)
  (:predicates
    (at ?t - target)                 ; where the attacker is (abstractly)
    (food ?t - target) (capsule ?t - target) (scared-ghost ?t - target)
    (home ?t - target)
    (safe ?a ?b - target)            ; path a->b avoids active ghosts
    (carrying ?n - count) (next ?n ?m - count) (enough ?n - count)
    (powered)                        ; a capsule was eaten: enemies are scared
    (banked) (ghost-eaten))
  (:functions (dist ?a ?b - target) (total-cost))

  (:action eat-food
    :parameters (?from ?to - target ?n ?m - count)
    :precondition (and (at ?from) (food ?to) (safe ?from ?to) (carrying ?n) (next ?n ?m))
    :effect (and (not (at ?from)) (at ?to) (not (food ?to))
                 (not (carrying ?n)) (carrying ?m) (increase (total-cost) (dist ?from ?to))))
  (:action eat-food-powered
    :parameters (?from ?to - target ?n ?m - count)
    :precondition (and (powered) (at ?from) (food ?to) (carrying ?n) (next ?n ?m))
    :effect (and (not (at ?from)) (at ?to) (not (food ?to))
                 (not (carrying ?n)) (carrying ?m) (increase (total-cost) (dist ?from ?to))))
  (:action eat-capsule
    :parameters (?from ?to - target)
    :precondition (and (at ?from) (capsule ?to) (safe ?from ?to))
    :effect (and (not (at ?from)) (at ?to) (not (capsule ?to)) (powered)
                 (increase (total-cost) (dist ?from ?to))))
  (:action hunt-ghost
    :parameters (?from ?to - target)
    :precondition (and (at ?from) (scared-ghost ?to))
    :effect (and (not (at ?from)) (at ?to) (not (scared-ghost ?to)) (ghost-eaten)
                 (increase (total-cost) (dist ?from ?to))))
  (:action return-home
    :parameters (?from ?h - target ?n - count)
    :precondition (and (at ?from) (home ?h) (safe ?from ?h) (carrying ?n) (enough ?n))
    :effect (and (not (at ?from)) (at ?h) (banked) (increase (total-cost) (dist ?from ?h))))
  (:action return-home-powered
    :parameters (?from ?h - target ?n - count)
    :precondition (and (powered) (at ?from) (home ?h) (carrying ?n) (enough ?n))
    :effect (and (not (at ?from)) (at ?h) (banked) (increase (total-cost) (dist ?from ?h)))))
"""

# a grounded planning action (preconditions, add and delete lists, cost)
class Action:
    __slots__ = ('name', 'args', 'pre', 'add', 'delete', 'cost')

    def __init__(self, name, args, pre, add, delete, cost):
        self.name, self.args = name, args
        self.pre, self.add, self.delete = frozenset(pre), frozenset(add), frozenset(delete)
        self.cost = cost

    def __repr__(self):
        return f'({self.name} {" ".join(map(str, self.args))})'

# a* search over planning states to get the best plan for the turn
def plan_astar(init, goal, actions, heuristic=lambda s: 0, max_expansions=20000, deadline=None):

    init, goal = frozenset(init), frozenset(goal)
    counter = itertools.count()
    frontier = [(heuristic(init), next(counter), 0, init, ())]
    best = {init: 0}
    expansions = 0
    while frontier:
        _, _, g, state, plan = heapq.heappop(frontier)
        if goal <= state:
            return list(plan), g
        if g > best.get(state, INF):
            continue
        expansions += 1
        if expansions > max_expansions or (deadline and time.perf_counter() > deadline):
            return None
        for a in actions:
            if a.pre <= state:
                nxt = (state - a.delete) | a.add
                ng = g + a.cost
                if ng < best.get(nxt, INF):
                    best[nxt] = ng
                    heapq.heappush(frontier, (ng + heuristic(nxt), next(counter), ng, nxt, plan + (a,)))
    return None

# base agent with all the shared helpers (distances, safety, defense)
class PlannerAgentBase(CaptureAgent):
    DEAD_END_SAFETY = False
    BIG_MAP_FOOD = 40
    LOCK_LEAD = 6
    POST_LOCK = True
    LOCK_MOVES = 60
    GUARD_DEPTH = 1
    BREAK_TURNS = 4
    lure_state = {}
    LURE_AFTER = 6
    LURE_MOVES = 25
    LURE_DEPTH = 5
    DECOY_MOVES = 30
    DECOY_DISTANCE = 3
    DECOY_GUARD = 8
    DECOY_STALL = 25
    DECOY_PUSH = 40
    decoy_roles = {}
    LOOP_WINDOW = 10
    LOOP_CELLS = 4
    RISK_TURNS = 6
    DETOUR_TURNS = 10
    RISK_MAX_CARRY = 2
    NOPLAN_RISK = 12

    team_key = None

    # we see the full board, so we keep the whole state
    def observation_function(self, game_state):
        obs = game_state.make_observation(self.index)
        try:
            tracker = get_tracker(self, obs)
            tracker.update(self, obs)
            self.real_obs = obs.deep_copy()
            return tracker.fill(obs)
        except Exception:
            traceback.print_exc()
            return obs

    def note_kills(self, action):
        obs = getattr(self, 'real_obs', None)
        if obs is None:
            return
        tracker = get_tracker(self, obs)
        succ = obs.generate_successor(self.index, action)
        for o in tracker.opps:
            p0 = obs.get_agent_position(o)
            p1 = succ.get_agent_position(o)
            if p0 is not None and p1 is not None and nearest_point(p1) == obs.get_initial_agent_position(o) \
                    and nearest_point(p0) != obs.get_initial_agent_position(o):
                tracker.mark_dead(o)

    # precomputes distances, borders and dead ends at the start
    def register_initial_state(self, game_state):
        CaptureAgent.register_initial_state(self, game_state)
        self.start = game_state.get_agent_position(self.index)
        self.walls = game_state.get_walls()
        self.mid = self.walls.width // 2
        border_x = self.mid - 1 if self.red else self.mid
        self.home_border = [(border_x, y) for y in range(self.walls.height) if not self.walls[border_x][y]]
        self.turn_start = time.perf_counter()
        self.team = sorted(self.get_team(game_state))
        self.analyse_dead_ends()
        self.history = deque(maxlen=self.LOOP_WINDOW)
        self.stuck_count = 0
        self.risk_turns = 0
        self.detour_turns = 0
        self.detour_target = None
        own = [(x, y) for x in range(self.walls.width) for y in range(self.walls.height)
               if not self.walls[x][y] and self.on_my_side((x, y))]
        depth = {c: self.distance_home(c) for c in own}
        best = min(abs(d - self.GUARD_DEPTH) for d in depth.values())
        self.guard_posts = [c for c, d in depth.items() if abs(d - self.GUARD_DEPTH) == best]
        self.own_depth = depth
        self.home_set = set(self.home_border)
        self.enemy_cells = [(x, y) for x in range(self.walls.width) for y in range(self.walls.height)
                            if not self.walls[x][y] and not self.on_my_side((x, y))]
        self.home_dist = {c: self.distance_home(c) for c in self.enemy_cells + own}
        self.big_map = len(self.get_food(game_state).as_list()) > self.BIG_MAP_FOOD
        ys = sorted(y for _, y in self.get_food(game_state).as_list())
        self.lane_split = ys[len(ys) // 2] if ys else self.walls.height // 2
        starts = {i: game_state.get_initial_agent_position(i)[1] for i in self.team}
        self.lane_top = max(self.team, key=lambda i: (starts[i], i)) == self.index

    LANES = False
    CAP_GUARD = 8
    CAP_LOST_SCARE = 99

    ROLES_AFTER = 15
    both_in = {}

    # checks if the enemies are attacking long enough to switch roles
    def roles_on(self, game_state):
        key, tl = tuple(self.team), game_state.data.timeleft
        st = self.both_in.get(key)
        if st is None or st[0] < tl:
            st = [tl + 1, 0]
            self.both_in[key] = st
        if st[0] != tl:
            st[0] = tl
            if all(e.is_pacman for e in (game_state.get_agent_state(i) for i in self.get_opponents(game_state))):
                st[1] += 1
        return not self.big_map and st[1] >= self.ROLES_AFTER

    def lane_food(self, game_state, food):

        if not self.LANES:
            return food
        mate = [i for i in self.team if i != self.index][0]
        if not game_state.get_agent_state(mate).is_pacman:
            return food
        lane = [f for f in food if (f[1] >= self.lane_split) == self.lane_top]
        return lane or food

    # this method checks if an invader is going for our capsule
    def capsule_threat(self, game_state):

        caps = self.get_capsules_you_are_defending(game_state)
        if not caps or not (CAP_ALWAYS or self.roles_on(game_state)):
            return None
        best = None
        for p, e in self.enemy_states(game_state):
            if e.is_pacman:
                for c in caps:
                    d = self.dist(p, c)
                    if d <= self.CAP_GUARD and (best is None or d < best[0]):
                        best = (d, p, c)
        return best and best[1:]

    # true when the invader will reach the capsule before us
    def capsule_lost(self, game_state):

        if not self.roles_on(game_state):
            return False
        for i in self.team:
            if game_state.get_agent_state(i).scared_timer >= self.CAP_LOST_SCARE:
                return True
        t = self.capsule_threat(game_state)
        if t is None:
            return False
        inv, cap = t
        d_inv = self.dist(inv, cap)
        if d_inv > 2:
            return False
        for i in self.team:
            st = game_state.get_agent_state(i)
            if not st.is_pacman and self.dist(self.cell(st.get_position()), cap) < d_inv:
                return False
        return True

    # moves to stand between the invader and our capsule
    def guard_capsule(self, game_state):

        t = self.capsule_threat(game_state)
        if t is None:
            return None
        inv, cap = t
        me = game_state.get_agent_state(self.index)
        if me.is_pacman or me.scared_timer > 0:
            return None
        my_pos = self.cell(me.get_position())
        mates = [self.cell(game_state.get_agent_state(i).get_position()) for i in self.team
                 if i != self.index and not game_state.get_agent_state(i).is_pacman
                 and game_state.get_agent_state(i).scared_timer == 0]
        mine = self.dist(my_pos, cap)
        if any(self.dist(m, cap) < mine or (self.dist(m, cap) == mine and i < self.index)
               for i, m in zip([i for i in self.team if i != self.index], mates)):
            return None
        d_inv = self.dist(inv, cap)
        best, best_v = None, None
        for a in game_state.get_legal_actions(self.index):
            dx, dy = Actions.direction_to_vector(a)
            c = (int(my_pos[0] + dx), int(my_pos[1] + dy))
            if not self.on_my_side(c):
                continue
            if c == inv:
                return a
            if c == cap or self.dist(c, cap) >= d_inv:
                continue
            v = self.dist(c, inv)
            if best_v is None or v < best_v:
                best, best_v = a, v
        if best is None:
            return None
        self.cap_guards = getattr(self, 'cap_guards', 0) + 1
        return best

    # decides if the team attacks or locks the lead when we are winning
    def team_mode(self, game_state):

        lead = self.get_score(game_state)
        if lead <= 0 and game_state.data.timeleft // 4 <= self.DECOY_MOVES:
            return 'decoy'
        if lead < 0 and isinstance(self, PlannerDefender) and self.siege(game_state, self.enemy_states(game_state)):
            return 'decoy'
        if lead <= 0:
            return 'attack'
        if self.POST_LOCK and getattr(self, 'phase', None) == 'post':
            return 'lock'
        if lead >= self.LOCK_LEAD or game_state.data.timeleft // 4 <= self.LOCK_MOVES:
            return 'lock'
        return 'balanced'

    def decoy_index(self, game_state):

        key = tuple(self.team)
        timeleft = game_state.data.timeleft
        stored = self.decoy_roles.get(key)
        if stored and stored[0] >= timeleft:
            return stored[1]
        defenders = [p for p, e in self.enemy_states(game_state) if not e.is_pacman]

        def closeness(i):
            st = game_state.get_agent_state(i)
            pos = self.cell(st.get_position())
            return (st.num_carrying, min((self.dist(pos, d) for d in defenders), default=0), i)
        decoy = min(self.team, key=closeness)
        self.decoy_roles[key] = (timeleft, decoy)
        return decoy

    def play_decoy_plan(self, game_state):
        if self.decoy_index(game_state) == self.index:
            return self.act_as_decoy(game_state)
        lead = self.get_score(game_state)
        needed = max(1, 1 - lead)
        return self.attack(game_state, needed)

    def act_as_decoy(self, game_state):

        self.decoy_now = True
        me = game_state.get_agent_state(self.index)
        my_pos = self.cell(me.get_position())
        enemies = self.enemy_states(game_state)
        active = [p for p, e in enemies if not e.is_pacman and e.scared_timer <= 2]
        progress = (self.get_score(game_state),
                    sum(game_state.get_agent_state(i).num_carrying for i in self.team))
        if progress != getattr(self, 'decoy_progress', None):
            self.decoy_progress, self.decoy_stall = progress, 0
        self.decoy_stall = getattr(self, 'decoy_stall', 0) + 1
        if self.decoy_stall % (self.DECOY_STALL + self.DECOY_PUSH) > self.DECOY_STALL:
            self.decoy_now = False
            self.decoy_pushes = getattr(self, 'decoy_pushes', 0) + 1
            return self.attack(game_state, max(1, 1 - self.get_score(game_state)))
        if not active:
            return self.attack(game_state, max(1, 1 - self.get_score(game_state)))
        target = min(active, key=lambda g: self.dist(my_pos, g))
        ghost_dist = min(self.dist(my_pos, g) for g in active)

        invaders = [p for p, e in enemies if e.is_pacman]
        if invaders and me.scared_timer == 0:
            close = [p for p in invaders if self.dist(my_pos, p) <= self.DECOY_GUARD]
            if close:
                if me.is_pacman:
                    action, _ = self.bfs(my_pos, self.home_border, self.danger_zone(active, my_pos))
                else:
                    action, _ = self.bfs(my_pos, close, allowed=self.on_my_side)
                if self.legal(game_state, action) and action != Directions.STOP:
                    return action

        if me.is_pacman and ghost_dist <= 2:
            action, _ = self.bfs(my_pos, self.home_border, self.danger_zone(active, my_pos))
            if self.legal(game_state, action) and action != Directions.STOP:
                return action
            return self.flee(game_state, active)

        if not me.is_pacman and self.dist(my_pos, target) > self.DECOY_DISTANCE + 1:
            crossing = min(self.home_border, key=lambda b: self.dist(target, b))
            if my_pos != crossing:
                action, _ = self.bfs(my_pos, [crossing], allowed=self.on_my_side)
                if self.legal(game_state, action) and action != Directions.STOP:
                    return action

        scorer = [self.cell(game_state.get_agent_state(i).get_position()) for i in self.team if i != self.index]
        danger = {c for g in active for c in [g] + self.neighbours(g)}

        def score(action):
            pos = self.cell(game_state.generate_successor(self.index, action).get_agent_position(self.index))
            if pos in danger:
                return INF
            away = min((self.dist(pos, p) for p in scorer), default=0)
            return abs(self.dist(pos, target) - self.DECOY_DISTANCE) - 0.05 * away + (0.5 if action == Directions.STOP else 0)
        return min(game_state.get_legal_actions(self.index), key=score)

    # main defense: go where the invader has to pass
    def defend(self, game_state, lock=False):

        me = game_state.get_agent_state(self.index)
        my_pos = self.cell(me.get_position())
        enemies = self.enemy_states(game_state)
        if not enemies:
            return Directions.STOP
        ghosts = [p for p, e in enemies if not e.is_pacman]
        if me.is_pacman:
            active = [p for p, e in enemies if not e.is_pacman and e.scared_timer <= 2]
            action, _ = self.bfs(my_pos, self.home_border, self.danger_zone(active, my_pos))
            if self.legal(game_state, action) and action != Directions.STOP:
                return action
            return self.flee(game_state, active)

        invaders = [p for p, e in enemies if e.is_pacman]
        action = self.guard_capsule(game_state)
        if action is not None:
            return action
        if lock and me.scared_timer == 0:
            action = self.lure(game_state, my_pos, enemies)
            if action is not None:
                self.guarding = True
                return action
        if me.scared_timer == 0:
            inv_t = self.trap_target(game_state)
            if inv_t is not None:
                action = self.trap(game_state, inv_t)
                if action is not None and self.legal(game_state, action):
                    return action
        mark_pos, mark = self.marked_enemy(game_state, enemies, lock)
        mate = self.mate_chaser(game_state)
        if mark.is_pacman:
            targets = [mark_pos]
        elif lock and mate is not None:
            loaded = [p for p, e in enemies if e.is_pacman and e.num_carrying >= self.LOCK_HELP_CARRY]
            targets = loaded or [p for p in invaders if self.dist(my_pos, p) <= self.HELP_RANGE]
        else:
            targets = invaders
        if targets:
            if me.scared_timer > 0:
                return self.keep_distance(game_state, targets, 2)
            inv = min(targets, key=lambda p: self.dist(my_pos, p))
            inv_carry = max([e.num_carrying for p, e in enemies if p == inv] or [0])
            if self.dist(my_pos, inv) >= self.CONTAIN_DIST and inv_carry >= self.CONTAIN_CARRY:
                action = self.contain(game_state, my_pos, inv, mate)
                if action is not None and self.legal(game_state, action):
                    return action
            action = self.pincer(game_state, my_pos, targets, mate)
            if action is None:
                action, _ = self.bfs(my_pos, targets, allowed=self.on_my_side)
            if self.legal(game_state, action):
                return action

        self.guarding = True
        near = {c for g in ghosts for c in [g] + self.neighbours(g)}
        if my_pos in near:
            return self.keep_distance(game_state, ghosts, self.GUARD_DEPTH + 1)
        crossing = min(self.home_border, key=lambda b: self.dist(mark_pos, b))
        post = min(self.guard_posts, key=lambda c: (self.dist(crossing, c), self.dist(my_pos, c)))
        action, _ = self.bfs(my_pos, [post], blocked=near, allowed=self.on_my_side)
        if self.legal(game_state, action):
            return action
        return Directions.STOP

    LOCK_HELP_CARRY = 3
    HELP_RANGE = 3

    CONTAIN_CARRY = 4
    CONTAIN_DIST = 3

    # cells the invader can reach before we do
    def invader_region(self, inv, ghosts):

        food = set(self.get_food_you_are_defending(self.cur_state).as_list())
        caps = set(self.get_capsules_you_are_defending(self.cur_state))
        seen = {inv: 0}
        frontier = deque([inv])
        score = 0
        while frontier:
            c = frontier.popleft()
            d = seen[c]
            score += 1 + (3 if c in food else 0) + (CAP_EXIT_W if c in caps else 0)
            if not self.on_my_side(c):
                score += 500
                continue
            for n in self.neighbours(c):
                if n not in seen and all(d + 1 < self.dist(g, n) for g in ghosts):
                    seen[n] = d + 1
                    frontier.append(n)
        return score

    # keeps the invader inside our side without chasing
    def contain(self, game_state, my_pos, inv, mate):

        self.cur_state = game_state
        others = [mate] if mate is not None else []
        best, best_v = None, None
        for action in game_state.get_legal_actions(self.index):
            pos = self.cell(game_state.generate_successor(self.index, action).get_agent_position(self.index))
            if not self.on_my_side(pos):
                continue
            if pos == inv:
                return action
            v = self.invader_region(inv, [pos] + others) * 10 + self.dist(pos, inv)
            if best_v is None or v < best_v:
                best, best_v = action, v
        return best

    TRAP_RANGE = 10
    TRAP_CARRY = 1

    def trap_target(self, game_state):

        enemies = self.enemy_states(game_state)
        invaders = [(p, e) for p, e in enemies if e.is_pacman and e.num_carrying >= self.TRAP_CARRY]
        if not invaders:
            return None
        ours = []
        for i in self.team:
            st = game_state.get_agent_state(i)
            if st.is_pacman or st.scared_timer > 0 or st.num_carrying > 0:
                return None
            ours.append(self.cell(st.get_position()))
        best = None
        for p, e in invaders:
            if all(self.dist(o, p) <= self.TRAP_RANGE for o in ours):
                key = (e.num_carrying, -sum(self.dist(o, p) for o in ours))
                if best is None or key > best[0]:
                    best = (key, p)
        return best and best[1]

    # tries to catch the invader in a dead end
    def trap(self, game_state, inv):

        self.cur_state = game_state
        mate = [i for i in self.team if i != self.index][0]
        my_pos = self.cell(game_state.get_agent_state(self.index).get_position())
        mate_pos = self.cell(game_state.get_agent_state(mate).get_position())
        mine = []
        for a in game_state.get_legal_actions(self.index):
            dx, dy = Actions.direction_to_vector(a)
            c = (int(my_pos[0] + dx), int(my_pos[1] + dy))
            if self.on_my_side(c):
                if c == inv:
                    return a
                mine.append((a, c))
        theirs = [mate_pos] + [n for n in self.neighbours(mate_pos) if self.on_my_side(n)]
        best, best_v = None, None
        for a, c in mine:
            for m in theirs:
                v = self.invader_region(inv, [c, m]) * 10 + self.dist(c, inv) + self.dist(m, inv)
                if best_v is None or v < best_v or (v == best_v and a != Directions.STOP and best == Directions.STOP):
                    best, best_v = a, v
        if best is not None:
            self.traps = getattr(self, 'traps', 0) + 1
        return best

    def mate_chaser(self, game_state):

        for i in self.team:
            if i != self.index:
                st = game_state.get_agent_state(i)
                if not st.is_pacman and st.scared_timer == 0:
                    return self.cell(st.get_position())
        return None

    # both agents close the invader from two sides
    def pincer(self, game_state, my_pos, targets, mate):

        if mate is None:
            return None
        inv = min(targets, key=lambda p: self.dist(my_pos, p))
        d_me, d_mate = self.dist(my_pos, inv), self.dist(mate, inv)
        if d_mate > d_me or (d_mate == d_me and self.index == self.team[0]) or d_me == 1 and d_mate > 1:
            return None
        lane = {c for c in self.own_depth if c != inv
                and self.dist(mate, c) + self.dist(c, inv) == d_mate}
        lane.discard(my_pos)
        action, length = self.bfs(my_pos, [inv], blocked=lane, allowed=self.on_my_side)
        if action is not None and length <= d_me + 12:
            self.pincers = getattr(self, 'pincers', 0) + 1
            return action
        exit_cell = min(self.home_border, key=lambda b: self.dist(inv, b))
        if self.dist(my_pos, exit_cell) > self.dist(inv, exit_cell):
            return None
        if my_pos == exit_cell:
            return Directions.STOP
        action, _ = self.bfs(my_pos, [exit_cell], blocked=lane, allowed=self.on_my_side)
        return action

    def lure(self, game_state, my_pos, enemies):

        key = tuple(self.team)
        timeleft = game_state.data.timeleft
        st = self.lure_state.get(key)
        if st is None or timeleft > st['seen']:
            st = self.lure_state[key] = dict(seen=timeleft, count=0, target=None, until=0, back=None, crossing=None)
        first_call = timeleft < st['seen'] or st.get('counted') != timeleft
        st['seen'] = timeleft
        positions = {i: self.cell(game_state.get_agent_state(i).get_position()) for i in self.team}
        enemy_at = {i: (self.cell(game_state.get_agent_state(i).get_position()), game_state.get_agent_state(i))
                    for i in self.get_opponents(game_state) if game_state.get_agent_state(i).get_position()}

        if st['target'] is not None:
            pos, enemy = enemy_at.get(st['target'], (None, None))
            if pos is None or timeleft <= st['until'] or (not enemy.is_pacman and self.distance_home(pos) > 4):
                st.update(target=None, count=0)
                return None
            if enemy.is_pacman:
                chaser = min(self.team, key=lambda i: (self.dist(positions[i], pos), i))
                if self.index == chaser:
                    goal = pos
                else:
                    goal = min(self.home_border, key=lambda b: self.dist(pos, b))
                    if self.dist(my_pos, pos) <= 2:
                        goal = pos
                if my_pos == goal:
                    return Directions.STOP
                action, _ = self.bfs(my_pos, [goal], allowed=self.on_my_side)
                return action if self.legal(game_state, action) else None
            crossing = st['crossing']
            if self.index == st['back']:
                spot = min((c for c, d in self.own_depth.items() if d == self.LURE_DEPTH),
                           key=lambda c: self.dist(c, crossing), default=None)
            else:
                spot = min((c for c, d in self.own_depth.items() if 2 <= d <= 3 and self.dist(c, pos) >= 4),
                           key=lambda c: (abs(self.dist(c, crossing) - 3), self.dist(my_pos, c)), default=None)
            if spot is None:
                return None
            if my_pos == spot:
                return Directions.STOP
            near = {c for c in [pos] + self.neighbours(pos)}
            action, _ = self.bfs(my_pos, [spot], blocked=near, allowed=self.on_my_side)
            return action if self.legal(game_state, action) else None

        if any(e.is_pacman for _, e in enemy_at.values()):
            st['count'] = 0
            return None
        waiting = [(i, p) for i, (p, e) in enemy_at.items()
                   if self.distance_home(p) <= 2 and all(self.dist(positions[a], p) <= 5 for a in self.team)]
        if self.index == self.team[0] and st.get('counted') != timeleft:
            st['counted'] = timeleft
            st['count'] = st['count'] + 1 if waiting else 0
        if waiting and st['count'] >= self.LURE_AFTER:
            target, pos = waiting[0]
            back = min(self.team, key=lambda i: (self.dist(positions[i], pos), i))
            st.update(target=target, until=timeleft - 4 * self.LURE_MOVES, back=back,
                      crossing=min(self.home_border, key=lambda b: self.dist(pos, b)), count=0)
            self.lures = getattr(self, 'lures', 0) + 1
            return self.lure(game_state, my_pos, enemies)
        return None

    def marked_enemy(self, game_state, enemies, lock):

        if not lock or len(enemies) < 2:
            me_pos = self.cell(game_state.get_agent_state(self.index).get_position())
            return min(enemies, key=lambda pe: (0, self.dist(me_pos, pe[0])) if pe[1].is_pacman
                       else (1, self.distance_home(pe[0])))
        pos = {i: self.cell(game_state.get_agent_state(i).get_position()) for i in self.team}

        def cost(pairing):
            return sum(self.dist(pos[a], p) + (0 if e.is_pacman else 2 * self.distance_home(p))
                       for a, (p, e) in zip(self.team, pairing))
        pairing = min([enemies, enemies[::-1]], key=cost)
        return pairing[self.team.index(self.index)]

    def _base_get_action(self, game_state):
        self.turn_start = time.perf_counter()
        self.guarding = False
        self.decoy_now = False
        self.plan_target = None
        try:
            action = super().get_action(game_state)
            action = self.loop_brain(game_state, action)
            return self.tactical(game_state, action)
        except Exception:
            traceback.print_exc()
            actions = game_state.get_legal_actions(self.index)
            return random.choice([a for a in actions if a != Directions.STOP] or actions)

    EAT_LATE = 0
    POWER_MARGIN = 2

    # picks the action for this turn and checks the time limit
    def get_action(self, game_state):
        try:
            phase = self.blitz(game_state)
        except Exception:
            traceback.print_exc()
            phase = None
        self.phase = phase
        action = None
        if phase == 'blitz':
            try:
                action = self.blitz_action(game_state)
            except Exception:
                traceback.print_exc()
        if action is None:
            action = self._base_get_action(game_state)
            try:
                action = self.power_filter(game_state, action)
            except Exception:
                traceback.print_exc()
        try:
            action = self.scared_filter(game_state, action)
        except Exception:
            traceback.print_exc()
        try:
            self.note_kills(action)
        except Exception:
            traceback.print_exc()
        return action

    # when we are scared we avoid touching the enemy pacman
    def scared_filter(self, game_state, action):

        me = game_state.get_agent_state(self.index)
        if me.is_pacman or me.scared_timer <= 0:
            return action
        obs = getattr(self, 'real_obs', None) or game_state
        inv = []
        for i in self.get_opponents(obs):
            st = obs.get_agent_state(i)
            if st.is_pacman and st.get_position() is not None:
                inv.append(self.cell(st.get_position()))
        if not inv:
            return action
        my_pos = self.cell(me.get_position())

        def nxt(a):
            dx, dy = Actions.direction_to_vector(a)
            return (int(my_pos[0] + dx), int(my_pos[1] + dy))

        def gap(a):
            n = nxt(a)
            return min(self.dist(n, p) for p in inv)
        if gap(action) >= 2:
            return action
        legal = game_state.get_legal_actions(self.index)
        safe = [a for a in legal if gap(a) >= 2]
        if not safe:
            return max(legal, key=gap)
        return max(safe, key=lambda a: (gap(a) >= 3, -abs(gap(a) - 3), a != Directions.STOP))

    # what to do while the enemy ghosts are scared
    def power_filter(self, game_state, action):

        me = game_state.get_agent_state(self.index)
        if not me.is_pacman or not self.big_map:
            return action
        ghosts = [(p, e) for p, e in self.enemy_states(game_state) if not e.is_pacman]
        if not ghosts or any(e.scared_timer <= 0 for _, e in ghosts):
            return action
        scare = min(e.scared_timer for _, e in ghosts)
        my_pos = self.cell(me.get_position())
        home = self.distance_home(my_pos)

        if scare <= self.EAT_LATE:
            close = [p for p, _ in ghosts if self.dist(my_pos, p) <= 2]
            if close:
                step = self.power_step(game_state, my_pos, set(close), set())
                if step:
                    return step
        avoid = set() if scare <= self.EAT_LATE else {p for p, _ in ghosts}

        if scare <= home + self.POWER_MARGIN:
            if me.num_carrying > 0:
                return self.power_step(game_state, my_pos, set(self.home_border), avoid) or action
            return action

        food = self.get_food(game_state).as_list()
        feasible = [f for f in food
                    if self.dist(my_pos, f) + self.distance_home(f) + self.POWER_MARGIN <= scare]
        if not feasible:
            if me.num_carrying > 0:
                return self.power_step(game_state, my_pos, set(self.home_border), avoid) or action
            return action
        target = min(feasible, key=lambda f: self.dist(my_pos, f) - 0.5 * self.distance_home(f))
        return self.power_step(game_state, my_pos, {target}, avoid) or action

    BLITZ_MARGIN = 2
    BLITZ_FROM = 0
    BLITZ_MIN_FOOD = 40
    BLITZ_MIN_FOOD = 40
    BLITZ_ABORT = 4
    blitz_state = {}

    def blitz(self, game_state):

        if not self.big_map:
            return None
        key, tl = tuple(self.team), game_state.data.timeleft
        st = self.blitz_state.get(key)
        if st is None or st['tl'] < tl:
            st = dict(tl=tl, phase=None, caps=len(self.get_capsules(game_state)), targets={})
            self.blitz_state[key] = st
        if st['tl'] == tl and st.get('done_tl') == tl:
            return st['phase']
        st['tl'], st['done_tl'] = tl, tl
        caps = len(self.get_capsules(game_state))
        enemies = [game_state.get_agent_state(i) for i in self.get_opponents(game_state)]
        scare = max([e.scared_timer for e in enemies] or [0])
        if caps < st['caps'] and scare > 0:
            st['phase'] = 'blitz'
        elif st['phase'] == 'blitz' and scare == 0:
            st['phase'] = 'post'
            st['targets'] = {}
        elif st['phase'] in (None, 'setup'):
            st['phase'] = 'setup' if caps > 0 and 1200 - tl >= self.BLITZ_FROM and \
                self.big_map and len(self.get_food(game_state).as_list()) > self.BLITZ_MIN_FOOD else None
        st['caps'] = caps
        return st['phase']

    def blitz_action(self, game_state):

        me = game_state.get_agent_state(self.index)
        my_pos = self.cell(me.get_position())
        enemies = [game_state.get_agent_state(i) for i in self.get_opponents(game_state)]
        ghosts = [(self.cell(e.get_position()), e.scared_timer) for e in enemies
                  if not e.is_pacman and e.get_position() is not None]
        if not ghosts:
            return None
        scare = min(t for _, t in ghosts)
        if scare <= 0:
            return None
        avoid = {p for p, _ in ghosts}
        home = self.distance_home(my_pos) if not self.on_my_side(my_pos) else 0
        st = self.blitz_state[tuple(self.team)]
        if scare <= home + self.BLITZ_MARGIN:
            st['targets'].pop(self.index, None)
            if me.is_pacman:
                return self.power_step(game_state, my_pos, set(self.home_border), avoid)
            return None
        food = self.get_food(game_state).as_list()
        mate_t = [t for i, t in st['targets'].items() if i != self.index]
        feasible = [f for f in food if f not in mate_t
                    and self.dist(my_pos, f) + self.distance_home(f) + self.BLITZ_MARGIN <= scare]
        if not feasible:
            st['targets'].pop(self.index, None)
            if me.is_pacman and me.num_carrying > 0:
                return self.power_step(game_state, my_pos, set(self.home_border), avoid)
            return None
        target = max(feasible, key=lambda f: (self.distance_home(f) - 0.5 * self.dist(my_pos, f)))
        st['targets'][self.index] = target
        return self.power_step(game_state, my_pos, {target}, avoid)

    def power_step(self, game_state, start, targets, blocked):

        if not targets:
            return None
        action, _ = self.bfs(start, targets, frozenset(blocked) - set(targets))
        if action is None or action == Directions.STOP or not self.legal(game_state, action):
            return None
        return action

    ESCAPE_MARGIN = 1

    # how many steps each enemy ghost needs to reach every cell
    def ghost_eta(self, game_state):

        ghosts = [(self.cell(e.get_position()), e.scared_timer) for e in
                  (game_state.get_agent_state(i) for i in self.get_opponents(game_state))
                  if e.get_position() is not None and not e.is_pacman]
        if not ghosts:
            return {}
        return {c: min(max(self.dist(g, c), s) for g, s in ghosts) for c in self.enemy_cells}

    def pocket_ok(self, my_pos, cell, eta):

        exit_cell = self.dead_exit.get(cell)
        if exit_cell is None or self.on_my_side(cell):
            return True
        out = self.dist(my_pos, cell) + self.dead_depth[cell]
        return out + self.ESCAPE_MARGIN < eta.get(exit_cell, INF)

    def cell_ok(self, c, t, eta):
        return self.on_my_side(c) or t + self.ESCAPE_MARGIN < eta.get(c, INF)

    def timed_reach(self, start, eta, t0=0):

        times = {start: t0}
        frontier = deque([start])
        while frontier:
            c = frontier.popleft()
            t = times[c] + 1
            for n in self.neighbours(c):
                if n not in times and self.cell_ok(n, t, eta):
                    times[n] = t
                    frontier.append(n)
        return times

    def timed_astar(self, start, t0, eta, goals, h):

        if not self.cell_ok(start, t0, eta):
            return None
        frontier = [(h(start), 0, start)]
        best = {start: 0}
        while frontier:
            f, g, c = heapq.heappop(frontier)
            if c in goals:
                return g
            if g > best.get(c, INF):
                continue
            for n in self.neighbours(c):
                ng = g + 1
                if ng < best.get(n, INF) and self.cell_ok(n, t0 + ng, eta):
                    best[n] = ng
                    heapq.heappush(frontier, (ng + h(n), ng, n))
        return None

    # checks if we can still get home safely from a cell
    def can_escape(self, cell, t0, eta, capsules=()):

        if not eta or self.on_my_side(cell):
            return True
        goals = self.home_set | set(capsules)
        if capsules:
            h = lambda c: min([self.home_dist[c]] + [self.dist(c, k) for k in capsules])
        else:
            h = self.home_dist.__getitem__
        return self.timed_astar(cell, t0, eta, goals, h) is not None

    def loop_brain(self, game_state, action):

        if not hasattr(self, 'memory'):
            self.memory, self.break_turns, self.banned = deque(maxlen=12), 0, set()
        me = game_state.get_agent_state(self.index)
        my_pos = self.cell(me.get_position())
        self.memory.append(my_pos)
        enemies = self.enemy_states(game_state)
        invaders = [p for p, e in enemies if e.is_pacman]
        if not me.is_pacman and self.break_turns == 0:
            return action

        mem = list(self.memory)
        if self.break_turns == 0:
            for p in (2, 3, 4):
                if len(mem) >= 3 * p and mem[-p:] == mem[-2 * p:-p] == mem[-3 * p:-2 * p] and len(set(mem[-p:])) > 1:
                    self.break_turns, self.banned = self.BREAK_TURNS, set(mem[-p:])
                    self.loops_broken = getattr(self, 'loops_broken', 0) + 1
                    break
        if self.break_turns == 0:
            return action
        self.break_turns -= 1

        active = [p for p, e in enemies if not e.is_pacman and e.scared_timer <= 2]
        danger = {c for g in active for c in [g] + self.neighbours(g) if not self.on_my_side(c)}
        invader_danger = set(invaders) if me.scared_timer > 0 else set()
        options = []
        for a in game_state.get_legal_actions(self.index):
            if a == Directions.STOP:
                continue
            nxt = self.cell(game_state.generate_successor(self.index, a).get_agent_position(self.index))
            if nxt in danger or nxt in invader_danger:
                continue
            options.append((nxt in self.banned, a))
        fresh = [a for banned, a in options if not banned]
        if fresh:
            return random.choice(fresh)
        return action

    def deadline(self):
        return self.turn_start + MOVE_TIME_BUDGET * 0.6

    def on_my_side(self, cell):
        return cell[0] < self.mid if self.red else cell[0] >= self.mid

    def neighbours(self, cell):
        x, y = cell
        return [(x + dx, y + dy) for dx, dy in STEPS if not self.walls[x + dx][y + dy]]

    def dist(self, a, b):
        return self.get_maze_distance(a, b)

    def distance_home(self, pos):
        return min(self.dist(pos, b) for b in self.home_border)

    @staticmethod
    def cell(pos):
        return tuple(int(c) for c in nearest_point(pos))

    def enemy_states(self, game_state):
        result = []
        for i in self.get_opponents(game_state):
            st = game_state.get_agent_state(i)
            if st.get_position() is not None:
                result.append((self.cell(st.get_position()), st))
        return result

    # finds dead ends, they are dangerous when a ghost is near
    def analyse_dead_ends(self):

        cells = [(x, y) for x in range(self.walls.width) for y in range(self.walls.height) if not self.walls[x][y]]
        degree = {c: len(self.neighbours(c)) for c in cells}
        removed = set()
        leaves = deque(c for c in cells if degree[c] <= 1)
        while leaves:
            c = leaves.popleft()
            if c in removed:
                continue
            removed.add(c)
            for n in self.neighbours(c):
                if n not in removed:
                    degree[n] -= 1
                    if degree[n] == 1:
                        leaves.append(n)
        self.dead_exit, self.dead_depth = {}, {}
        for root in cells:
            if root in removed:
                continue
            frontier = deque((n, 1) for n in self.neighbours(root) if n in removed)
            while frontier:
                c, d = frontier.popleft()
                if c in self.dead_exit:
                    continue
                self.dead_exit[c], self.dead_depth[c] = root, d
                frontier.extend((n, d + 1) for n in self.neighbours(c) if n in removed and n not in self.dead_exit)

    # cells we should not enter because a ghost can catch us there
    def danger_zone(self, ghosts, my_pos=None):

        if self.risk_turns > 0:
            return {g for g in ghosts if not self.on_my_side(g)}
        zone = {c for g in ghosts for c in [g] + self.neighbours(g) if not self.on_my_side(c)}
        if not self.DEAD_END_SAFETY or my_pos is None or not ghosts:
            return zone
        my_exit = self.dead_exit.get(my_pos)
        ghost_to = {}
        for c, exit_cell in self.dead_exit.items():
            if self.on_my_side(c) or exit_cell == my_exit:
                continue
            if exit_cell not in ghost_to:
                ghost_to[exit_cell] = min(self.dist(g, exit_cell) for g in ghosts)
            if ghost_to[exit_cell] <= self.dist(my_pos, c) + self.dead_depth[c] + 1:
                zone.add(c)
        return zone

    # avoids getting stuck going back and forth
    def check_loop(self, game_state, my_pos, active):

        food_left = len(self.get_food(game_state).as_list())
        self.history.append((my_pos, food_left))
        if self.risk_turns > 0:
            self.risk_turns -= 1
        if self.detour_turns > 0:
            self.detour_turns -= 1
            if my_pos == self.detour_target:
                self.detour_turns = 0
        if len(self.history) < self.LOOP_WINDOW or self.risk_turns or self.detour_turns:
            return
        cells = {c for c, _ in self.history}
        ate = self.history[0][1] != food_left
        if len(cells) > self.LOOP_CELLS or ate:
            return
        self.stuck_count += 1
        self.history.clear()
        carrying = game_state.get_agent_state(self.index).num_carrying
        p_risk = min(0.9, 0.4 + 0.2 * self.stuck_count)
        if carrying <= self.RISK_MAX_CARRY and random.random() < p_risk:
            self.risk_turns = self.RISK_TURNS
        else:
            ghosts = active or [my_pos]
            self.detour_target = max(self.home_border,
                                     key=lambda b: (min(self.dist(b, g) for g in ghosts), -self.dist(my_pos, b)))
            self.detour_turns = self.DETOUR_TURNS

    TACTIC = 'alphabeta'
    CONTACT = 5
    TACTIC_BUDGET = 0.04
    ROLLOUT_DEPTH = 10
    UCT_C = 1.2
    DEATH = -500
    CATCH = 400
    MARGIN = 200
    IMPROVE = 10000

    class _Timeout(Exception):
        pass

    # short alpha-beta search when an enemy is very close
    def tactical(self, game_state, action):

        me = game_state.get_agent_state(self.index)
        my_pos = self.cell(me.get_position())
        if self.guarding or getattr(self, 'decoy_now', False):
            return action
        opp = None
        best_d = self.CONTACT + 1
        for i in self.get_opponents(game_state):
            st = game_state.get_agent_state(i)
            if st.get_position() is None:
                continue
            p = self.cell(st.get_position())
            d = self.dist(my_pos, p)
            hunted = me.is_pacman and not st.is_pacman and st.scared_timer <= 2
            hunting = not me.is_pacman and st.is_pacman and me.scared_timer == 0
            if (hunted or hunting) and d < best_d:
                opp, best_d = i, d
        if opp is None:
            return action

        enemy = game_state.get_agent_state(opp)
        opp_pos = self.cell(enemy.get_position())
        food = self.get_food(game_state).as_list()
        self.tac = dict(
            my_start=self.start, opp_start=game_state.get_initial_agent_position(opp),
            attacking=me.is_pacman, target=self.plan_target, carrying=me.num_carrying,
            opp_carrying=enemy.num_carrying, food=len(food),
            bank=me.num_carrying >= 3 or len(food) <= 2
                 or game_state.data.timeleft // 4 <= self.distance_home(my_pos) + 6)
        root = (my_pos, opp_pos, me.num_carrying, enemy.num_carrying,
                frozenset(food), frozenset(self.get_food_you_are_defending(game_state).as_list()),
                frozenset(self.get_capsules(game_state)), frozenset(self.get_capsules_you_are_defending(game_state)),
                me.scared_timer, enemy.scared_timer, 0, 0)
        deadline = time.perf_counter() + self.TACTIC_BUDGET
        try:
            if self.TACTIC == 'mcts':
                values = self.mcts(root, deadline)
            else:
                values = self.alphabeta_root_values(root, deadline)
        except Exception:
            traceback.print_exc()
            return action
        return self.tactical_filter(game_state, action, values)

    def tactical_filter(self, game_state, action, values):

        if not values:
            return action
        legal = game_state.get_legal_actions(self.index)
        values = {a: v for a, v in values.items() if a in legal}
        if not values:
            return action
        best = max(values, key=values.get)
        planned = values.get(action)
        if planned is None:
            return action
        if planned <= self.DEATH and values[best] > planned + self.MARGIN:
            self.vetoes = getattr(self, 'vetoes', 0) + 1
            return best
        if values[best] >= self.CATCH and planned < self.CATCH - self.MARGIN:
            self.catches = getattr(self, 'catches', 0) + 1
            return best
        if values[best] >= planned + self.IMPROVE:
            self.improves = getattr(self, 'improves', 0) + 1
            return best
        return action

    def sim_moves(self, pos):
        return [pos] + self.neighbours(pos)

    def sim_step(self, s, mine, nxt):
        mp, op, mc, oc, ef, of, ec, oca, ms, os_, gain, dead = s
        if mine:
            mp = nxt
            if not self.on_my_side(mp):
                if mp in ef:
                    ef = ef - {mp}
                    mc += 1
                if mp in ec:
                    ec = ec - {mp}
                    os_ = 40
            elif mc:
                gain += mc
                mc = 0
            if ms:
                ms -= 1
        else:
            op = nxt
            if self.on_my_side(op):
                if op in of:
                    of = of - {op}
                    oc += 1
                if op in oca:
                    oca = oca - {op}
                    ms = 40
            elif oc:
                gain -= oc
                oc = 0
            if os_:
                os_ -= 1
        if mp == op:
            if not self.on_my_side(mp):
                dead = 2 if os_ else 1
            else:
                dead = 1 if ms else 2
        return (mp, op, mc, oc, ef, of, ec, oca, ms, os_, gain, dead)

    def tactical_value(self, s):

        mp, op, mc, oc, ef, of, ec, oca, ms, os_, gain, dead = s
        t = self.tac
        if dead == 1:
            return -1000 - 30 * (t['carrying'] + mc)
        v = 100.0 * gain + 15 * (t['food'] - len(ef)) + 5 * mc
        if dead == 2:
            return v + 600 + 30 * oc
        if t['attacking']:
            if not self.on_my_side(mp) and not os_:
                d = self.dist(mp, op)
                v += 8 * min(d, 4) - (400 if d <= 1 else 0)
            if t['target'] == 'home' or t['bank'] or mc >= 3:
                v -= 3 * self.distance_home(mp)
            elif t['target'] is not None:
                v -= 3 * self.dist(mp, t['target'])
            elif ef:
                v -= 1.5 * min(self.dist(mp, f) for f in ef)
        else:
            if self.on_my_side(op):
                v -= 12 * self.dist(mp, op) + 2 * oc
            else:
                v -= 80
        return v

    def alphabeta_root_values(self, root, deadline):

        moves = self.sim_moves(root[0])
        values, depth = {}, 2
        while depth <= 20:
            try:
                current = {}
                for nxt in moves:
                    v = self.alphabeta(self.sim_step(root, True, nxt), depth - 1, -INF, INF, False, deadline)
                    current[self.direction(root[0], nxt)] = v
            except self._Timeout:
                break
            values = current
            depth += 2
        self.last_tactic_depth = depth - 2
        return values

    # classic minimax with alpha-beta pruning
    def alphabeta(self, s, depth, alpha, beta, maximizing, deadline):
        if s[11] or depth == 0:
            return self.tactical_value(s)
        if time.perf_counter() > deadline:
            raise self._Timeout()
        if maximizing:
            value = -INF
            for nxt in self.sim_moves(s[0]):
                value = max(value, self.alphabeta(self.sim_step(s, True, nxt), depth - 1, alpha, beta, False, deadline))
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
            return value
        value = INF
        for nxt in self.sim_moves(s[1]):
            value = min(value, self.alphabeta(self.sim_step(s, False, nxt), depth - 1, alpha, beta, True, deadline))
            beta = min(beta, value)
            if alpha >= beta:
                break
        return value

    def direction(self, a, b):
        if a == b:
            return Directions.STOP
        return STEPS[(b[0] - a[0], b[1] - a[1])]

    # small monte carlo tree search used as a backup
    def mcts(self, root_state, deadline):
        root = dict(s=root_state, mine=True, n=0, w=0.0, children={}, parent=None,
                    untried=self.sim_moves(root_state[0]))
        while time.perf_counter() < deadline:
            node = root
            while not node['untried'] and node['children']:
                node = self.uct_child(node)
            if node['untried'] and not node['s'][11]:
                nxt = node['untried'].pop(random.randrange(len(node['untried'])))
                s = self.sim_step(node['s'], node['mine'], nxt)
                child = dict(s=s, mine=not node['mine'], n=0, w=0.0, children={}, parent=node,
                             untried=[] if s[11] else self.sim_moves(s[0] if not node['mine'] else s[1]))
                node['children'][nxt] = child
                node = child
            value = self.rollout(node['s'], node['mine'])
            reward = max(-1.0, min(1.0, value / 600.0))
            while node is not None:
                node['n'] += 1
                node['w'] += reward
                node = node['parent']
        return {self.direction(root_state[0], nxt): 600.0 * c['w'] / c['n']
                for nxt, c in root['children'].items() if c['n'] > 0}

    def uct_child(self, node):
        log_n = math.log(node['n'] + 1)
        sign = 1 if node['mine'] else -1

        def ucb(child):
            if child['n'] == 0:
                return INF
            return sign * child['w'] / child['n'] + self.UCT_C * math.sqrt(log_n / child['n'])
        return max(node['children'].values(), key=ucb)

    def rollout(self, s, mine):
        for _ in range(self.ROLLOUT_DEPTH):
            if s[11]:
                break
            pos = s[0] if mine else s[1]
            s = self.sim_step(s, mine, random.choice(self.neighbours(pos) or [pos]))
            mine = not mine
        return self.tactical_value(s)

    def legal(self, game_state, action):
        return action is not None and action in game_state.get_legal_actions(self.index)

    def bfs_distances(self, start, blocked=frozenset()):

        dist = {start: 0}
        frontier = deque([start])
        while frontier:
            c = frontier.popleft()
            for n in self.neighbours(c):
                if n not in dist and n not in blocked:
                    dist[n] = dist[c] + 1
                    frontier.append(n)
        return dist

    # shortest path to the closest target, avoiding blocked cells
    def bfs(self, start, targets, blocked=frozenset(), allowed=None):

        targets = set(targets)
        if not targets:
            return None, INF
        if start in targets:
            return Directions.STOP, 0
        frontier = deque([(start, None, 0)])
        seen = {start}
        while frontier:
            (x, y), first, d = frontier.popleft()
            for (dx, dy), direction in STEPS.items():
                nxt = (x + dx, y + dy)
                if self.walls[nxt[0]][nxt[1]] or nxt in seen or nxt in blocked:
                    continue
                if allowed is not None and not allowed(nxt):
                    continue
                seen.add(nxt)
                step = first or direction
                if nxt in targets:
                    return step, d + 1
                frontier.append((nxt, step, d + 1))
        return None, INF

    # runs away from the closest threat
    def flee(self, game_state, threats):
        actions = [a for a in game_state.get_legal_actions(self.index) if a != Directions.STOP] \
            or game_state.get_legal_actions(self.index)
        if not threats:
            return random.choice(actions)

        def score(action):
            pos = self.cell(game_state.generate_successor(self.index, action).get_agent_position(self.index))
            return min(self.dist(pos, t) for t in threats)
        return max(actions, key=score)

    def keep_distance(self, game_state, threats, target):
        def score(action):
            pos = self.cell(game_state.generate_successor(self.index, action).get_agent_position(self.index))
            if not self.on_my_side(pos):
                return INF
            return abs(min(self.dist(pos, t) for t in threats) - target)
        return min(game_state.get_legal_actions(self.index), key=score)

# planner that chooses which food to eat and when to go back home
class AttackPlanner:
    MAX_FOOD_TARGETS = 6
    HUNT_RANGE = 10
    COMMITMENT = 3
    HORIZON = 4
    OPEN_QUOTA = 60
    OPEN_MIN_FOOD = 40
    REMOTE_MIN = 2
    REMOTE_W = 1.0
    MAX_HAZARD = 0.15
    HAZARD_RANGE = 2.0

    def __init__(self, agent):
        self.agent = agent
        self.last_plan = []
        self.committed = None

    # builds the planning problem and solves it with a*
    def solve(self, game_state, quota_limit):

        a = self.agent
        me = game_state.get_agent_state(a.index)
        my_pos = a.cell(me.get_position())
        enemies = a.enemy_states(game_state)
        active = [p for p, e in enemies if not e.is_pacman and e.scared_timer <= 2]
        scared = [(p, e.scared_timer) for p, e in enemies if not e.is_pacman and e.scared_timer > 2]

        danger = a.danger_zone(active, my_pos)

        safe_from_me = a.bfs_distances(my_pos, danger)
        food = a.get_food(game_state).as_list()
        capsules = a.get_capsules(game_state)
        eta = a.ghost_eta(game_state)
        if eta:
            food_pool = [f for f in food if a.pocket_ok(my_pos, f, eta)]
            capsules = [c for c in capsules if a.pocket_ok(my_pos, c, eta)]
            self.trapped_food = len(food) - len(food_pool)
        else:
            food_pool = food
        remote = [f for f in food if safe_from_me.get(f, INF) == INF]
        if len(remote) < self.REMOTE_MIN:
            capsules = []
        if getattr(a, 'phase', None) == 'setup' and not all(
                game_state.get_agent_state(i).is_pacman for i in a.team):
            capsules = []
        food_pool = a.lane_food(game_state, food_pool)
        foods = sorted(food_pool, key=lambda f: (safe_from_me.get(f, INF) - self.REMOTE_W * a.distance_home(f),
                                                 a.dist(my_pos, f)))[:self.MAX_FOOD_TARGETS]
        prey = []

        targets = {'me': my_pos}
        targets.update({f'f{i}': f for i, f in enumerate(foods)})
        targets.update({f'c{i}': c for i, c in enumerate(capsules)})
        targets.update({f'g{i}': g for i, g in enumerate(prey)})

        safe, free = {}, {}
        for name, cell in targets.items():
            ds = a.bfs_distances(cell, danger)
            for other, ocell in targets.items():
                if other != name:
                    safe[name, other] = ds.get(ocell, INF)
                    free[name, other] = a.dist(cell, ocell)
            safe[name, 'home'] = min((ds.get(b, INF) for b in a.home_border), default=INF)
            free[name, 'home'] = a.distance_home(cell)

        carrying = me.num_carrying
        ghost_dist = min((a.dist(my_pos, g) for g in active), default=INF)
        moves_left = game_state.data.timeleft // 4
        quota = min(quota_limit, max(carrying, len(food) - 2))
        if carrying > 0 and (ghost_dist <= 2 or moves_left <= free['me', 'home'] + 4 or len(food) <= 2
                             or self.bank_now(my_pos, carrying, active, foods, safe_from_me, safe, free)):
            quota = carrying
        reachable = sum(1 for f in foods if safe_from_me.get(f, INF) < INF)
        if capsules:
            reachable = len(foods)
        open_side = len(food) > self.OPEN_MIN_FOOD and not any(not e.is_pacman for _, e in enemies)
        if open_side:
            quota = max(quota, min(self.OPEN_QUOTA, len(food) - 2))
        quota = min(quota, carrying + reachable, carrying + (self.OPEN_QUOTA if open_side else self.HORIZON))
        if quota <= carrying and carrying == 0:
            return None, False

        goal = {('ghost-eaten',)} if prey else {('banked',)}
        init, actions = self.ground(targets, safe, free, carrying, quota, bool(prey))
        result = plan_astar(init, goal, actions, deadline=a.deadline())
        if result is None and prey:
            goal = {('banked',)}
            init, actions = self.ground(targets, safe, free, carrying, quota, False)
            result = plan_astar(init, goal, actions, deadline=a.deadline())

        self.export_pddl(targets, init, goal, safe, free, carrying, quota)
        if not result:
            self.last_plan = []
            return None, False
        plan, _ = result
        self.last_plan = plan
        first = plan[0]
        powered = first.name.endswith('powered') or first.name == 'hunt-ghost'
        dest = first.args[1]
        if dest == 'home':
            self.committed = None
            return 'home', powered
        self.committed = targets[dest]
        return targets[dest], powered

    # decides if it is better to return the food now
    def bank_now(self, my_pos, carrying, ghosts, foods, safe_from_me, safe, free):

        if carrying == 0 or not ghosts:
            return False
        a = self.agent

        def hazard(cell):
            g = min(a.dist(cell, x) for x in ghosts)
            return min(self.MAX_HAZARD, self.MAX_HAZARD * math.exp(-(g - 2) / self.HAZARD_RANGE))

        steps_home = safe['me', 'home'] if safe['me', 'home'] < INF else free['me', 'home']
        bank = carrying * (1 - hazard(my_pos)) ** steps_home
        best_more = 0.0
        for f in foods:
            d = safe_from_me.get(f, INF)
            if d == INF:
                continue
            steps = d + a.distance_home(f)
            best_more = max(best_more, (carrying + 1) * (1 - max(hazard(f), hazard(my_pos))) ** steps)
        return bank >= best_more

    # creates the grounded actions (eat food, eat capsule, return home)
    def ground(self, targets, safe, free, carrying, quota, hunting):

        counts = list(range(carrying, max(quota, carrying) + 1))
        init = {('at', 'me'), ('carrying', carrying)}
        init |= {('food', t) for t in targets if t[0] == 'f'}
        init |= {('capsule', t) for t in targets if t[0] == 'c'}
        if hunting:
            init |= {('scared-ghost', t) for t in targets if t[0] == 'g'}
        enough = {n for n in counts if n >= quota}

        actions = []
        places = list(targets)

        def cost(frm, to, d):
            if frm == 'me' and targets.get(to) == self.committed:
                return max(0.5, d - self.COMMITMENT)
            return d

        for frm in places:
            for to in places:
                if frm == to:
                    continue
                if to[0] == 'f':
                    for n in counts[:-1]:
                        pre_n, eff_n = ('carrying', n), ('carrying', n + 1)
                        if safe[frm, to] < INF:
                            actions.append(Action('eat-food', (frm, to, n, n + 1),
                                                  {('at', frm), ('food', to), pre_n},
                                                  {('at', to), eff_n}, {('at', frm), ('food', to), pre_n},
                                                  cost(frm, to, safe[frm, to])))
                        actions.append(Action('eat-food-powered', (frm, to, n, n + 1),
                                              {('powered',), ('at', frm), ('food', to), pre_n},
                                              {('at', to), eff_n}, {('at', frm), ('food', to), pre_n},
                                              cost(frm, to, free[frm, to])))
                elif to[0] == 'c' and safe[frm, to] < INF:
                    actions.append(Action('eat-capsule', (frm, to), {('at', frm), ('capsule', to)},
                                          {('at', to), ('powered',)}, {('at', frm), ('capsule', to)},
                                          cost(frm, to, safe[frm, to])))
                elif to[0] == 'g' and hunting:
                    actions.append(Action('hunt-ghost', (frm, to), {('at', frm), ('scared-ghost', to)},
                                          {('at', to), ('ghost-eaten',)}, {('at', frm), ('scared-ghost', to)},
                                          cost(frm, to, free[frm, to])))
            for n in enough:
                if safe[frm, 'home'] < INF:
                    actions.append(Action('return-home', (frm, 'home', n), {('at', frm), ('carrying', n)},
                                          {('at', 'home'), ('banked',)}, {('at', frm)}, safe[frm, 'home']))
                actions.append(Action('return-home-powered', (frm, 'home', n),
                                      {('powered',), ('at', frm), ('carrying', n)},
                                      {('at', 'home'), ('banked',)}, {('at', frm)}, free[frm, 'home']))
        return init, actions

    # writes the problem as pddl files, only for debugging
    def export_pddl(self, targets, init, goal, safe, free, carrying, quota):

        folder = os.environ.get('PACMAN_PDDL_DIR')
        if not folder:
            return
        os.makedirs(folder, exist_ok=True)
        names = list(targets) + ['home']
        counts = range(carrying, max(quota, carrying) + 1)

        def fact(f):
            if f[0] == 'carrying':
                return f'(carrying n{f[1]})'
            return '(' + ' '.join(map(str, f)) + ')'
        lines = ['(define (problem pacman-turn) (:domain pacman-strategy)',
                 '  (:objects ' + ' '.join(names) + ' - target ' + ' '.join(f'n{n}' for n in counts) + ' - count)',
                 '  (:init', '    (home home)']
        lines += ['    ' + fact(f) for f in sorted(init, key=str)]
        lines += [f'    (next n{n} n{n + 1})' for n in list(counts)[:-1]]
        lines += [f'    (enough n{n})' for n in counts if n >= quota]
        for (x, y), d in free.items():
            lines.append(f'    (= (dist {x} {y}) {d})')
            if safe[x, y] < INF:
                lines.append(f'    (safe {x} {y})')
        lines += ['    (= (total-cost) 0))', '  (:goal (and ' + ' '.join(fact(g) for g in goal) + '))',
                  '  (:metric minimize (total-cost)))']
        with open(os.path.join(folder, 'domain.pddl'), 'w') as f:
            f.write(PACMAN_DOMAIN)
        with open(os.path.join(folder, f'problem_agent{self.agent.index}.pddl'), 'w') as f:
            f.write('\n'.join(lines) + '\n')

# offensive agent that follows the plan from AttackPlanner
class PlannerAttacker(PlannerAgentBase):
    QUOTA = 12
    HELP_CARRY = 2
    REFLEX_MAX = 8

    def register_initial_state(self, game_state):
        super().register_initial_state(game_state)
        self.planner = AttackPlanner(self)

    def choose_action(self, game_state):
        me = game_state.get_agent_state(self.index)
        if self.team_mode(game_state) == 'decoy':
            return self.play_decoy_plan(game_state)
        if self.team_mode(game_state) == 'lock' and not (me.is_pacman and me.num_carrying > 0):
            return self.defend(game_state, lock=True)
        return self.attack(game_state, self.QUOTA)

    # executes the first step of the current plan
    def attack(self, game_state, quota):

        me = game_state.get_agent_state(self.index)
        my_pos = self.cell(me.get_position())
        enemies = self.enemy_states(game_state)
        active = [p for p, e in enemies if not e.is_pacman and e.scared_timer <= 2]
        self.check_loop(game_state, my_pos, active)
        danger = self.danger_zone(active, my_pos)

        if self.detour_turns > 0 and self.detour_target is not None:
            if me.num_carrying > 0 and me.is_pacman:
                action, _ = self.bfs(my_pos, self.home_border, danger)
            else:
                action, _ = self.bfs(my_pos, [self.detour_target], danger)
            if self.legal(game_state, action) and action != Directions.STOP:
                return action
            self.detour_turns = 0

        if not me.is_pacman and me.scared_timer == 0:
            close = [p for p, e in enemies if e.is_pacman and self.dist(my_pos, p) <= 2]
            self.reflex_turns = getattr(self, 'reflex_turns', 0) + 1 if close else 0
            if close and self.reflex_turns <= self.REFLEX_MAX:
                action, _ = self.bfs(my_pos, close, allowed=self.on_my_side)
                if self.legal(game_state, action):
                    return action

        if not me.is_pacman and me.scared_timer == 0 and me.num_carrying == 0:
            inv_t = self.trap_target(game_state)
            if inv_t is not None:
                action = self.trap(game_state, inv_t)
                if action is not None and self.legal(game_state, action):
                    return action
        unguarded = all(e.is_pacman for p, e in enemies)
        if not me.is_pacman and me.scared_timer == 0 and not unguarded:
            loaded = [p for p, e in enemies if e.is_pacman and e.num_carrying >= self.HELP_CARRY]
            if loaded:
                mate = self.mate_chaser(game_state)
                action = self.pincer(game_state, my_pos, loaded, mate)
                if action is None:
                    action, _ = self.bfs(my_pos, loaded, allowed=self.on_my_side)
                if self.legal(game_state, action):
                    self.helps = getattr(self, 'helps', 0) + 1
                    return action

        if getattr(self, 'phase', None) == 'setup':
            caps = self.get_capsules(game_state)
            mate = [i for i in self.team if i != self.index][0]
            mst = game_state.get_agent_state(mate)
            mpos = self.cell(mst.get_position())
            if caps and me.is_pacman and mst.is_pacman:
                mine = min(self.dist(my_pos, c) for c in caps)
                theirs = min(self.dist(mpos, c) for c in caps)
                if mine < theirs or (mine == theirs and self.index < mate):
                    action, _ = self.bfs(my_pos, caps, danger)
                    if self.legal(game_state, action) and action != Directions.STOP:
                        return action
        target, powered = self.planner.solve(game_state, quota)
        self.plan_target = target
        blocked = frozenset() if powered else danger
        if target == 'home':
            action, _ = self.bfs(my_pos, self.home_border, blocked)
        elif target is not None:
            action, _ = self.bfs(my_pos, [target], blocked)
        else:
            action = None
        if self.legal(game_state, action) and action != Directions.STOP:
            self.no_plan = 0
            return action

        self.no_plan = getattr(self, 'no_plan', 0) + 1
        if self.no_plan >= self.NOPLAN_RISK and me.num_carrying == 0 and self.risk_turns == 0:
            self.no_plan = 0
            self.risk_turns = self.RISK_TURNS
            self.noplan_risks = getattr(self, 'noplan_risks', 0) + 1
            target, powered = self.planner.solve(game_state, quota)
            if target is not None and target != 'home':
                action, _ = self.bfs(my_pos, [target], self.danger_zone(active, my_pos))
                if self.legal(game_state, action) and action != Directions.STOP:
                    return action

        if me.num_carrying > 0 or me.is_pacman:
            action, _ = self.bfs(my_pos, self.home_border, danger)
            if self.legal(game_state, action) and action != Directions.STOP:
                return action
        if active:
            entry = max(self.home_border, key=lambda b: (min(self.dist(b, g) for g in active), -self.dist(my_pos, b)))
            action, _ = self.bfs(my_pos, [entry], danger)
            if self.legal(game_state, action) and action != Directions.STOP:
                return action
        return self.flee(game_state, active)

# defensive agent, it can also attack when there are no invaders
class PlannerDefender(PlannerAttacker):
    SCARED_ATTACK = 10
    RAID = {'attack':   dict(safe=4, back=3, quota=6),
            'balanced': dict(safe=6, back=4, quota=4)}

    OPEN_RACE = 60
    SIEGE_QUIET = 30
    SIEGE_QUOTA = 4
    quiet_since = {}

    def siege(self, game_state, enemies):

        key, tl = tuple(self.team), game_state.data.timeleft
        if key not in self.quiet_since or self.quiet_since[key] < tl:
            self.quiet_since[key] = tl
        if any(e.is_pacman for _, e in enemies):
            self.quiet_since[key] = tl
            return False
        return self.get_score(game_state) < 0 and self.quiet_since[key] - tl >= 4 * self.SIEGE_QUIET
    def choose_action(self, game_state):
        me = game_state.get_agent_state(self.index)
        enemies = self.enemy_states(game_state)
        mode = self.team_mode(game_state)
        if not enemies:
            return Directions.STOP
        if mode == 'decoy':
            return self.play_decoy_plan(game_state)
        if mode == 'lock':
            if me.is_pacman and me.num_carrying > 0:
                return self.attack(game_state, me.num_carrying)
            return self.defend(game_state, lock=True)

        invaders = [p for p, e in enemies if e.is_pacman]
        if me.scared_timer > self.SCARED_ATTACK:
            return self.attack(game_state, self.RAID['attack']['quota'])
        if invaders and all(e.is_pacman for _, e in enemies) and len(self.get_food(game_state).as_list()) > OPEN_RACE_FOOD:
            return self.attack(game_state, self.OPEN_RACE)
        if self.siege(game_state, enemies):
            return self.attack(game_state, self.SIEGE_QUOTA)
        threat = min(0 if e.is_pacman else self.distance_home(p) for p, e in enemies)
        raid = self.RAID[mode]
        raiding = me.is_pacman or me.num_carrying > 0
        if not invaders and (threat >= raid['safe'] or (raiding and threat >= raid['back'])):
            return self.attack(game_state, raid['quota'])
        return self.defend(game_state)

# agent that changes between attack and defense depending on the game
class FlexAgent(PlannerDefender):

    SWAP_GAIN = 3
    roles = {}

    # chooses which of our agents should defend
    def defender_index(self, game_state):
        key = tuple(self.team)
        tl = game_state.data.timeleft
        stored = self.roles.get(key)
        if stored and stored[0] == tl + 1 or stored and stored[0] == tl:
            return stored[1]
        enemies = self.enemy_states(game_state)
        invaders = [p for p, e in enemies if e.is_pacman]
        st = {i: game_state.get_agent_state(i) for i in self.team}
        pos = {i: self.cell(st[i].get_position()) for i in self.team}

        def threat_cost(i):
            if invaders:
                return min(self.dist(pos[i], p) for p in invaders)
            return self.distance_home(pos[i])
        loaded = [i for i in self.team if st[i].is_pacman and st[i].num_carrying > 0]
        current = stored[1] if stored else self.team[-1]
        if len(loaded) == 1:
            defender = [i for i in self.team if i not in loaded][0]
        else:
            other = [i for i in self.team if i != current][0]
            defender = other if threat_cost(other) + self.SWAP_GAIN <= threat_cost(current) else current
        self.roles[key] = (tl, defender)
        return defender

    def choose_action(self, game_state):
        if self.capsule_lost(game_state):
            self.cap_lost_moves = getattr(self, 'cap_lost_moves', 0) + 1
            return self.attack(game_state, self.RAID['attack']['quota'])
        action = self.guard_capsule(game_state)
        if action is not None:
            return action
        phase = getattr(self, 'phase', None)
        if phase == 'setup' and self.team_mode(game_state) in ('attack', 'balanced'):
            enemies = self.enemy_states(game_state)
            loaded = any(e.is_pacman and e.num_carrying >= self.BLITZ_ABORT for _, e in enemies)
            if not loaded:
                return self.attack(game_state, self.RAID['attack']['quota'])
        if self.defender_index(game_state) == self.index:
            return PlannerDefender.choose_action(self, game_state)
        return PlannerAttacker.choose_action(self, game_state)

# first agent: mostly attacks
class RoleAttacker(FlexAgent):

    def blitz(self, game_state):
        phase = super().blitz(game_state)
        if not self.roles_on(game_state):
            return phase
        return None if phase == 'setup' else phase

    def choose_action(self, game_state):
        if not self.roles_on(game_state):
            return FlexAgent.choose_action(self, game_state)
        me = game_state.get_agent_state(self.index)
        if self.team_mode(game_state) == 'lock' and not (me.is_pacman and me.num_carrying > 0):
            return self.defend(game_state, lock=True)
        return self.attack(game_state, self.QUOTA)

# second agent: mostly guards our side
class RoleGuard(FlexAgent):

    SNIPE_MAX = 14
    SNIPE_LEAD = 0

    def blitz(self, game_state):
        phase = super().blitz(game_state)
        if not self.roles_on(game_state):
            return phase
        return None if phase == 'setup' else phase

    def snipe_target(self, game_state, my_pos):
        eta = self.ghost_eta(game_state)
        food = self.get_food(game_state).as_list()
        if not eta:
            times = self.bfs_distances(my_pos)
            cands = [(times.get(f, INF) + self.home_dist.get(f, INF), f) for f in food]
        else:
            times = self.timed_reach(my_pos, eta)
            cands = [(times[f] + self.home_dist[f], f) for f in food
                     if f in times and self.can_escape(f, times[f], eta)]
        cands = [c for c in cands if c[0] <= self.SNIPE_MAX]
        return min(cands)[1] if cands else None

    QUIET_JOIN = 20

    def join_attack(self, game_state):
        enemies = self.enemy_states(game_state)
        me = game_state.get_agent_state(self.index)
        if any(e.is_pacman for _, e in enemies):
            self.quiet = 0
            return None
        self.quiet = getattr(self, 'quiet', 0) + 1
        if self.quiet >= self.QUIET_JOIN and self.get_score(game_state) < 0 and me.scared_timer == 0:
            self.joins = getattr(self, 'joins', 0) + 1
            return self.attack(game_state, self.QUOTA)
        return None

    def choose_action(self, game_state):
        if not self.roles_on(game_state):
            return FlexAgent.choose_action(self, game_state)
        action = self.join_attack(game_state)
        if action is not None:
            return action
        me = game_state.get_agent_state(self.index)
        my_pos = self.cell(me.get_position())
        enemies = self.enemy_states(game_state)
        if not enemies:
            return Directions.STOP
        active = [p for p, e in enemies if not e.is_pacman and e.scared_timer <= 2]
        danger = self.danger_zone(active, my_pos)
        invaders = [p for p, e in enemies if e.is_pacman]
        if me.is_pacman:
            target = getattr(self, 'snipe', None)
            food = set(self.get_food(game_state).as_list())
            if me.num_carrying == 0 and not invaders and target in food:
                action, _ = self.bfs(my_pos, [target], danger)
                if self.legal(game_state, action) and action != Directions.STOP:
                    return action
            self.snipe = None
            action, _ = self.bfs(my_pos, self.home_border, danger)
            if self.legal(game_state, action) and action != Directions.STOP:
                return action
            return self.flee(game_state, active)
        if me.scared_timer > self.SCARED_ATTACK and not invaders:
            return self.attack(game_state, 1)
        if me.scared_timer > self.SCARED_ATTACK and len(invaders) == len(enemies):
            self.counter_loots = getattr(self, 'counter_loots', 0) + 1
            return self.attack(game_state, self.QUOTA)
        if not invaders and self.get_score(game_state) <= self.SNIPE_LEAD:
            target = self.snipe_target(game_state, my_pos)
            if target is not None:
                self.snipe = target
                self.snipes = getattr(self, 'snipes', 0) + 1
                action, _ = self.bfs(my_pos, [target], danger)
                if self.legal(game_state, action) and action != Directions.STOP:
                    return action
        return self.defend(game_state)

# true on maps where the capsule is close to the border
def capsule_race(agent, game_state):

    return (not agent.big_map and len(agent.get_capsules(game_state)) == 1
            and len(agent.get_capsules_you_are_defending(game_state)) == 1)

# attacker that can rush for the enemy capsule
class CapsuleRusher(RoleAttacker):

    def register_initial_state(self, game_state):
        super().register_initial_state(game_state)
        self.race = capsule_race(self, game_state)

    def roles_on(self, game_state):
        return True if self.race else RoleAttacker.roles_on(self, game_state)

    def blitz(self, game_state):
        return None if self.race else RoleAttacker.blitz(self, game_state)

    def choose_action(self, game_state):
        if not self.race:
            return RoleAttacker.choose_action(self, game_state)
        me = game_state.get_agent_state(self.index)
        my_pos = self.cell(me.get_position())
        key = tuple(self.team)
        st = self.blitz_state.get(key)
        if st is None or st['tl'] < game_state.data.timeleft:
            st = dict(tl=game_state.data.timeleft, phase=None, caps=0, targets={})
            self.blitz_state[key] = st
        st['tl'] = game_state.data.timeleft
        enemies = [game_state.get_agent_state(i) for i in self.get_opponents(game_state)]
        if any(not e.is_pacman and e.scared_timer > 0 for e in enemies):
            action = self.blitz_action(game_state)
            if action is not None:
                return action
        caps = self.get_capsules(game_state) if getattr(self, 'RUSH', True) else []
        if caps and me.num_carrying <= self.RUSH_CARRY:
            active = [p for p, e in self.enemy_states(game_state) if not e.is_pacman and e.scared_timer <= 2]
            danger = self.danger_zone(active, my_pos)
            action, _ = self.bfs(my_pos, caps, danger)
            if self.legal(game_state, action) and action != Directions.STOP:
                self.rush_moves = getattr(self, 'rush_moves', 0) + 1
                return action
        return RoleAttacker.choose_action(self, game_state)

    RUSH_CARRY = 3

# guard that also protects our capsules
class CapsuleKeeper(RoleGuard):

    CAP_GUARD = 99
    SNIPE_LEAD = -99

    def register_initial_state(self, game_state):
        super().register_initial_state(game_state)
        self.race = capsule_race(self, game_state)
        if not self.race:
            self.CAP_GUARD, self.SNIPE_LEAD = RoleGuard.CAP_GUARD, RoleGuard.SNIPE_LEAD

    def roles_on(self, game_state):
        return True if self.race else RoleGuard.roles_on(self, game_state)

    def blitz(self, game_state):
        return None if self.race else RoleGuard.blitz(self, game_state)

    KEEP_RADIUS = 2
    KEEP_CHASE_CARRY = 2

    def reach_cells(self, cap, r):
        return [c for c in self.home_dist if self.dist(c, cap) <= r]

    def park_cell(self, cap):
        near = [c for c in self.neighbours(cap) if self.on_my_side(c)] or [cap]
        return min(near, key=lambda c: (self.distance_home(c), c))

    def choose_action(self, game_state):
        if not self.race:
            return RoleGuard.choose_action(self, game_state)
        action = self.join_attack(game_state)
        if action is not None:
            return action
        caps = self.get_capsules_you_are_defending(game_state)
        me = game_state.get_agent_state(self.index)
        if not caps or me.is_pacman or me.scared_timer > 0:
            return RoleGuard.choose_action(self, game_state)
        my_pos = self.cell(me.get_position())
        enemies = self.enemy_states(game_state)
        invaders = [p for p, e in enemies if e.is_pacman]
        cap = min(caps, key=lambda c: min((self.dist(p, c) for p, _ in enemies), default=0))
        for a in game_state.get_legal_actions(self.index):
            dx, dy = Actions.direction_to_vector(a)
            c = (int(my_pos[0] + dx), int(my_pos[1] + dy))
            if c in invaders and self.on_my_side(c):
                return a
        loaded = [e for _, e in enemies if e.is_pacman and e.num_carrying >= self.KEEP_CHASE_CARRY]
        if len(invaders) == 1 and loaded:
            self.keep_fix1 = getattr(self, 'keep_fix1', 0) + 1
            return self.defend(game_state)
        ring = [c for c in self.reach_cells(cap, self.KEEP_RADIUS) if c != cap and self.on_my_side(c)]
        if invaders and ring:
            inv = min(invaders, key=lambda p: self.dist(p, cap))
            post = min(ring, key=lambda c: (self.dist(c, inv), self.dist(c, cap)))
        else:
            post = self.park_cell(cap)
        if my_pos == post:
            return Directions.STOP
        action, _ = self.bfs(my_pos, [post], allowed=self.on_my_side)
        if self.legal(game_state, action):
            self.guarding = True
            return action
        return self.defend(game_state)

# changes behaviour depending on how the opponent plays
class _AdaptiveMixin:

    OBS = 50
    FIRST = 70
    HOLD = 150
    AGGR_PACMEN = 1.0
    START_AGGR = True
    adapt_state = {}

    def _adapt(self, game_state):
        key, tl = tuple(self.team), game_state.data.timeleft
        st = self.adapt_state.get(key)
        if st is None or st['tl'] < tl:
            st = dict(tl=tl, seen={}, aggr=self.START_AGGR, next=self.FIRST, log=[])
            self.adapt_state[key] = st
        st['tl'] = tl
        mv = (1200 - tl) // 4
        if tl not in st['seen']:
            st['seen'][tl] = sum(1 for o in self.get_opponents(game_state)
                                 if game_state.get_agent_state(o).is_pacman)
            if mv >= st['next']:
                window = [n for t, n in st['seen'].items() if (1200 - t) // 4 > mv - self.OBS]
                level = sum(window) / max(1, len(window))
                if st.get('locked'):
                    st['aggr'] = True
                elif st['aggr']:
                    st['aggr'] = level >= ADAPT_RELEASE
                else:
                    st['aggr'] = level >= self.AGGR_PACMEN
                if level >= self.AGGR_PACMEN:
                    st['locked'] = True
                st['log'].append((mv, round(level, 2), st['aggr']))
                st['next'] = mv + self.HOLD + self.OBS if False else mv + self.HOLD
        return st['aggr']

    @property
    def race(self):
        gs = getattr(self, '_gs', None)
        return bool(getattr(self, '_race_static', False) and gs is not None and self._adapt(gs))

    @race.setter
    def race(self, value):
        self._race_static = value

    def get_action(self, game_state):
        self._gs = game_state
        return super().get_action(game_state)

# our final attacker
class AdaptiveRusher(_AdaptiveMixin, CapsuleRusher):
    RUSH = False

# our final defender
class AdaptiveKeeper(_AdaptiveMixin, CapsuleKeeper):
    @property
    def CAP_GUARD(self):
        return CapsuleKeeper.CAP_GUARD if self.race else RoleGuard.CAP_GUARD

    @CAP_GUARD.setter
    def CAP_GUARD(self, v):
        pass

    @property
    def SNIPE_LEAD(self):
        return CapsuleKeeper.SNIPE_LEAD if self.race else RoleGuard.SNIPE_LEAD

    @SNIPE_LEAD.setter
    def SNIPE_LEAD(self, v):
        pass

INTENT_LOOK = 3
ADAPT_RELEASE = 0.8
INTENT_STATE = {}

def _intent_hist(agent, game_state):
    key = id(agent.team_key)
    st = INTENT_STATE.get(key)
    tl = game_state.data.timeleft
    if st is None:
        st = INTENT_STATE[key] = dict(tl=None, hist={})
    if st['tl'] != tl:
        st['tl'] = tl
        for o in agent.get_opponents(game_state):
            e = game_state.get_agent_state(o)
            pos = e.get_position()
            h = st['hist'].setdefault(o, deque(maxlen=INTENT_LOOK + 1))
            if pos is None or not e.is_pacman:
                h.clear()
                continue
            h.append((agent.cell(pos), e.num_carrying))
    return st['hist']

# this method checks the other pacman's goal (food, capsule or home)
def _intent_of(agent, game_state, o, hist):

    h = hist.get(o)
    if not h:
        return None
    pos, carry = h[-1]
    old = h[0][0]
    caps = agent.get_capsules_you_are_defending(game_state)
    d_home_now, d_home_old = agent.distance_home(pos), agent.distance_home(old)
    if caps:
        cap = min(caps, key=lambda c: agent.dist(pos, c))
        d_cap_now, d_cap_old = agent.dist(pos, cap), agent.dist(old, cap)
    else:
        d_cap_now = d_cap_old = None
    if len(h) >= 2:
        if caps and d_cap_now < d_cap_old and d_home_now >= d_home_old:
            food = agent.get_food_you_are_defending(game_state).as_list()
            d_food = min((agent.dist(pos, f) for f in food), default=INF)
            if d_cap_now <= 6 or d_cap_now <= d_food + 2:
                return 'capsule'
        if d_home_now < d_home_old:
            return 'return_food' if carry > 0 else 'return_empty'
    return 'points'

# cells where we can cut the invader before its goal
def _intercept_cells(agent, my_pos, inv, cap):

    d = agent.dist(inv, cap)
    return [c for c in agent.own_depth
            if agent.dist(inv, c) + agent.dist(c, cap) == d and agent.dist(my_pos, c) < agent.dist(inv, c)]

_orig_defend = PlannerDefender.defend

def _intent_defend(self, game_state, lock=False):
    try:
        action = _intent_action(self, game_state)
        if action is not None and self.legal(game_state, action):
            return action
    except Exception:
        traceback.print_exc()
    return _orig_defend(self, game_state, lock)

# defense based on the predicted goal of the invader
def _intent_action(self, game_state):
    me = game_state.get_agent_state(self.index)
    if me.is_pacman or me.scared_timer > 0 or self.big_map or getattr(self, 'race', False):
        return None
    hist = _intent_hist(self, game_state)
    my_pos = self.cell(me.get_position())
    invaders = []
    for o in self.get_opponents(game_state):
        e = game_state.get_agent_state(o)
        if e.is_pacman and e.get_position() is not None:
            invaders.append((o, self.cell(e.get_position()), e.num_carrying, _intent_of(self, game_state, o, hist)))
    if not invaders:
        return None
    for a in game_state.get_legal_actions(self.index):
        dx, dy = Actions.direction_to_vector(a)
        c = (int(my_pos[0] + dx), int(my_pos[1] + dy))
        if self.on_my_side(c) and any(c == p for _, p, _, _ in invaders):
            return a
    mate = self.mate_chaser(game_state)
    order = {'capsule': 0, 'return_food': 1, 'points': 2, 'return_empty': 3, None: 4}
    o, inv, carry, intent = min(invaders, key=lambda t: (order[t[3]], self.dist(my_pos, t[1])))
    self.intent_log = getattr(self, 'intent_log', {})
    self.intent_log[intent] = self.intent_log.get(intent, 0) + 1
    if intent == 'capsule':
        caps = self.get_capsules_you_are_defending(game_state)
        cap = min(caps, key=lambda c: self.dist(inv, c))
        cells = _intercept_cells(self, my_pos, inv, cap)
        if not cells and mate is not None and _intercept_cells(self, mate, inv, cap):
            return self.contain(game_state, my_pos, inv, mate)
        if not cells:
            if carry > 0:
                self.intent_counter = getattr(self, 'intent_counter', 0) + 1
                return self.attack(game_state, self.RAID['attack']['quota'])
            return None
        if carry > 0 and mate is not None and self.trap_target(game_state) is not None:
            return self.trap(game_state, inv)
        post = min(cells, key=lambda c: (self.dist(c, inv), self.dist(my_pos, c)))
        if post == my_pos:
            return self.contain(game_state, my_pos, inv, mate) if carry > 0 else Directions.STOP
        action, _ = self.bfs(my_pos, [post], allowed=self.on_my_side)
        return action
    if intent in ('points', 'return_food') and False:
        if self.dist(my_pos, inv) < self.CONTAIN_DIST:
            return None
        if mate is not None and self.trap_target(game_state) is not None:
            return self.trap(game_state, inv)
        return self.contain(game_state, my_pos, inv, mate)
    return None

PlannerDefender.defend = _intent_defend

BANK_CARRY = 5
BANK_GHOST = 3
_orig_attack = PlannerAttacker.attack

# goes home with the food when we carry enough and a ghost is close
def _bank_attack(self, game_state, quota):
    try:
        me = game_state.get_agent_state(self.index)
        if me.is_pacman and me.num_carrying >= BANK_CARRY:
            my_pos = self.cell(me.get_position())
            active = [p for p, e in self.enemy_states(game_state) if not e.is_pacman and e.scared_timer <= 2]
            if active and min(self.dist(my_pos, g) for g in active) <= BANK_GHOST:
                action, _ = self.bfs(my_pos, self.home_border, self.danger_zone(active, my_pos))
                if self.legal(game_state, action) and action != Directions.STOP:
                    self.banks_now = getattr(self, 'banks_now', 0) + 1
                    return action
    except Exception:
        traceback.print_exc()
    return _orig_attack(self, game_state, quota)

PlannerAttacker.attack = _bank_attack

AttackPlanner.REMOTE_MIN = 1

import traceback as _traceback_module

# safety layer: errors never crash the agent
class _QuietTraceback(object):
    errors = 0

    def print_exc(self, *args, **kwargs):
        _QuietTraceback.errors += 1
        if os.environ.get('OREO_DEBUG'):
            _traceback_module.print_exc(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(_traceback_module, name)

traceback = _QuietTraceback()

class _SafeHomeDist(dict):
    def __init__(self, agent, data):
        dict.__init__(self, data)
        self._agent = agent

    def __missing__(self, cell):
        try:
            value = self._agent.distance_home(cell)
        except Exception:
            value = INF
        self[cell] = value
        return value

_robust_register = PlannerAgentBase.register_initial_state

def _robust_register_initial_state(self, game_state):
    _robust_register(self, game_state)
    if isinstance(getattr(self, 'home_dist', None), dict) and not isinstance(self.home_dist, _SafeHomeDist):
        self.home_dist = _SafeHomeDist(self, self.home_dist)

PlannerAgentBase.register_initial_state = _robust_register_initial_state

# if something fails we still return a legal move
def _legal_fallback(agent, game_state):
    legal = game_state.get_legal_actions(agent.index)
    moves = [a for a in legal if a != Directions.STOP]
    return random.choice(moves) if moves else (legal[0] if legal else Directions.STOP)

# wraps the action so it is always legal and in time
def _safe_action(agent, inner):
    def get_action(game_state):
        try:
            action = inner(game_state)
        except Exception:
            traceback.print_exc()
            action = None
        try:
            if action not in game_state.get_legal_actions(agent.index):
                agent.illegal_fixed = getattr(agent, 'illegal_fixed', 0) + 1
                action = _legal_fallback(agent, game_state)
        except Exception:
            traceback.print_exc()
            action = Directions.STOP
        return action
    return get_action

_robust_create_team = create_team

def create_team(first_index, second_index, is_red, first=None, second=None, num_training=0, plan=None):
    team = _robust_create_team(first_index, second_index, is_red, first=first, second=second,
                               num_training=num_training, plan=plan)
    for a in team:
        a.get_action = _safe_action(a, a.get_action)
    return team

# jail break: if we are stuck behind a ghost for long we go home
JAIL_WINDOW = 30
JAIL_CELLS = 3
JAIL_GHOST = 3
JAIL_COMMIT = 6

# detects when our pacman is stuck and not eating
def _jail_step(agent, game_state):
    me = game_state.get_agent_state(agent.index)
    pos = me.get_position()
    if pos is None:
        return None
    my_pos = (int(pos[0]), int(pos[1]))
    hist = getattr(agent, 'jail_hist', None)
    if hist is None:
        hist = agent.jail_hist = deque(maxlen=JAIL_WINDOW)
        agent.jail_commit = 0
    food_left = len(agent.get_food(game_state).as_list())
    if game_state.data.timeleft > 1196 or not me.is_pacman:
        hist.clear()
        agent.jail_commit = 0
        return None
    hist.append((my_pos, food_left, me.num_carrying))
    if agent.jail_commit > 0:
        agent.jail_commit -= 1
    else:
        if len(hist) < JAIL_WINDOW:
            return None
        if len({c for c, _, _ in hist}) > JAIL_CELLS or hist[0][1] != food_left:
            return None
        ghosts = []
        for o in agent.get_opponents(game_state):
            st = game_state.get_agent_state(o)
            p = st.get_position()
            if p is not None and not st.is_pacman and st.scared_timer <= 2:
                ghosts.append((int(p[0]), int(p[1])))
        if not ghosts or min(agent.dist(my_pos, g) for g in ghosts) > JAIL_GHOST:
            return None
        agent.jail_commit = JAIL_COMMIT
        agent.jail_breaks = getattr(agent, 'jail_breaks', 0) + 1
        hist.clear()
    action, _ = agent.bfs(my_pos, agent.home_border)
    if action is None or action == Directions.STOP or action not in game_state.get_legal_actions(agent.index):
        return None
    return action

def _jail_wrap(agent, inner):
    def get_action(game_state):
        action = inner(game_state)
        try:
            a = _jail_step(agent, game_state)
            if a is not None:
                return a
        except Exception:
            traceback.print_exc()
        return action
    return get_action

_v2_create_team = create_team

def create_team(first_index, second_index, is_red, first=None, second=None, num_training=0, plan=None):
    team = _v2_create_team(first_index, second_index, is_red, first=first, second=second,
                           num_training=num_training, plan=plan)
    for a in team:
        a.get_action = _jail_wrap(a, a.get_action)
    return team

SCARE_PHASE2 = 8
# plan after eating a capsule: deep food first, then eat the ghost and go home
SCARE_EAT_DIST = 4
SCARE_MARGIN = 2
SCARE_CHASE_ONLY = True

# uses the scared time: first deep food, last 8 moves safe food or the ghost
def _scare_plan(self, game_state, action):
    me = game_state.get_agent_state(self.index)
    if not me.is_pacman:
        return action
    ghosts = [(p, e) for p, e in self.enemy_states(game_state) if not e.is_pacman]
    if not ghosts or any(e.scared_timer <= 0 for _, e in ghosts):
        return action
    scare = min(e.scared_timer for _, e in ghosts)
    my_pos = self.cell(me.get_position())
    home = self.distance_home(my_pos)
    food = self.get_food(game_state).as_list()
    border = set(self.home_border)
    if scare > SCARE_PHASE2:
        feasible = [f for f in food if self.dist(my_pos, f) + self.distance_home(f) + SCARE_MARGIN <= scare]
        if feasible:
            target = min(feasible, key=lambda f: self.dist(my_pos, f) - 0.5 * self.distance_home(f))
            return self.power_step(game_state, my_pos, {target}, set()) or action
        if me.num_carrying > 0:
            return self.power_step(game_state, my_pos, border, set()) or action
        return action

    last = getattr(self, 'scare_last_d', {})
    now = {p: self.dist(my_pos, p) for p, e in ghosts}
    prev_min = min(last.values()) if last else None
    self.scare_last_d = now
    chasing = prev_min is not None and min(now.values()) < prev_min
    prey = [(self.dist(my_pos, p), p) for p, e in ghosts
            if self.dist(my_pos, p) <= SCARE_EAT_DIST and self.dist(my_pos, p) + 1 < e.scared_timer
            and (chasing or not SCARE_CHASE_ONLY)]
    if prey:
        self.scare_kills = getattr(self, 'scare_kills', 0) + 1
        return self.power_step(game_state, my_pos, {min(prey)[1]}, set()) or action
    shallow = [f for f in food if self.dist(my_pos, f) + self.distance_home(f) <= min(scare, home + 4)]
    if shallow:
        target = min(shallow, key=lambda f: (self.distance_home(f), self.dist(my_pos, f)))
        return self.power_step(game_state, my_pos, {target}, set()) or action
    if me.num_carrying > 0:
        return self.power_step(game_state, my_pos, border, set()) or action
    return action

_scare_prev_power = PlannerAgentBase.power_filter

def _scare_power_filter(self, game_state, action):
    try:
        if not self.big_map:
            return _scare_plan(self, game_state, action)
    except Exception:
        traceback.print_exc()
    return _scare_prev_power(self, game_state, action)

PlannerAgentBase.power_filter = _scare_power_filter

# block exit: we wait where the invader has to cross back
BLOCK_EXIT_SLACK = 4
BLOCK_MAX_CANDS = 80
BLOCK_SNACK_RANGE = 3
BLOCK_SNACK_MARGIN = 3
BLOCK_TIME = 0.25

_block_prev_defend = PlannerDefender.defend

# cells on the invader's way back to its side
def _block_route_cells(self, inv):

    d_exit = {b: self.dist(inv, b) for b in self.home_border}
    best = min(d_exit.values())
    exits = [b for b, d in d_exit.items() if d <= best + BLOCK_EXIT_SLACK]
    if CAP_ROUTE:

        for cp in self.get_capsules_you_are_defending(self.cur_state):
            d_exit[cp] = self.dist(inv, cp)
            exits.append(cp)
    cells = set(exits)
    for c in self.own_depth:
        dc = self.dist(inv, c)
        for b in exits:
            if dc + self.dist(c, b) == d_exit[b]:
                cells.add(c)
                break
    return cells, best

def _block_snack(self, game_state, my_pos, inv, esc_time):

    ghosts = [p for p, e in self.enemy_states(game_state) if not e.is_pacman and e.scared_timer <= 2]
    best = None
    for f in self.get_food(game_state).as_list():
        d = self.dist(my_pos, f)
        if d > BLOCK_SNACK_RANGE or 2 * d + BLOCK_SNACK_MARGIN > esc_time:
            continue
        if any(self.dist(g, f) <= d + 2 for g in ghosts):
            continue
        if best is None or d < best[0]:
            best = (d, f)
    if best is None:
        return None
    action, _ = self.bfs(my_pos, [best[1]])
    if action is not None and self.legal(game_state, action) and action != Directions.STOP:
        self.block_snacks = getattr(self, 'block_snacks', 0) + 1
        return action
    return None

# go to the best blocking cell instead of chasing
def _block_action(self, game_state):
    me = game_state.get_agent_state(self.index)
    if me.is_pacman or me.scared_timer > 0:
        return None
    t0 = time.perf_counter()
    my_pos = self.cell(me.get_position())
    invaders = [(p, e) for p, e in self.enemy_states(game_state) if e.is_pacman]
    if not invaders:
        return None
    hist = _intent_hist(self, game_state)
    for o in self.get_opponents(game_state):
        e = game_state.get_agent_state(o)
        if e.is_pacman and e.get_position() is not None and _intent_of(self, game_state, o, hist) == 'capsule':
            return None

    inv_cells = {p for p, _ in invaders}
    for a in game_state.get_legal_actions(self.index):
        dx, dy = Actions.direction_to_vector(a)
        c = (int(my_pos[0] + dx), int(my_pos[1] + dy))
        if c in inv_cells and self.on_my_side(c):
            return a
    inv, inv_e = max(invaders, key=lambda t: (t[1].num_carrying, -self.dist(my_pos, t[0])))
    mate = self.mate_chaser(game_state)
    others = [mate] if mate is not None else []
    self.cur_state = game_state
    sealed_now = self.invader_region(inv, [my_pos] + others) < 500
    route, esc_time = _block_route_cells(self, inv)
    if sealed_now:

        self.block_holds = getattr(self, 'block_holds', 0) + 1
        a = _block_snack(self, game_state, my_pos, inv, esc_time)
        if a is not None:
            return a
        return self.contain(game_state, my_pos, inv, mate)
    cands = [c for c in route if self.dist(my_pos, c) < self.dist(inv, c)]
    cands.sort(key=lambda c: self.dist(my_pos, c))
    best, best_k = None, None
    for c in cands[:BLOCK_MAX_CANDS]:
        if time.perf_counter() - t0 > BLOCK_TIME:
            break
        k = (self.invader_region(inv, [c] + others), self.dist(my_pos, c))
        if best_k is None or k < best_k:
            best, best_k = c, k
    if best is None:

        self.block_contain = getattr(self, 'block_contain', 0) + 1
        return self.contain(game_state, my_pos, inv, mate)
    self.block_moves = getattr(self, 'block_moves', 0) + 1
    if best == my_pos:
        return Directions.STOP
    action, _ = self.bfs(my_pos, [best], allowed=self.on_my_side)
    return action

def _block_defend(self, game_state, lock=False):
    try:
        action = _block_action(self, game_state)
        if action is not None and self.legal(game_state, action):
            return action
    except Exception:
        traceback.print_exc()
    return _block_prev_defend(self, game_state, lock)

PlannerDefender.defend = _block_defend

# our agents never stand still, we pick a safe move instead
def _nostop_choice(agent, game_state):
    legal = [a for a in game_state.get_legal_actions(agent.index) if a != Directions.STOP]
    if not legal:
        return Directions.STOP
    me = game_state.get_agent_state(agent.index)
    my_pos = agent.cell(me.get_position())
    nxt = {}
    for a in legal:
        dx, dy = Actions.direction_to_vector(a)
        nxt[a] = (int(my_pos[0] + dx), int(my_pos[1] + dy))
    enemies = agent.enemy_states(game_state)
    if me.is_pacman:
        active = [p for p, e in enemies if not e.is_pacman and e.scared_timer <= 2]
        def key(a):
            c = nxt[a]
            g = min((agent.dist(c, p) for p in active), default=99)
            return (min(g, 4), -agent.distance_home(c))
        return max(legal, key=key)
    home = [a for a in legal if agent.on_my_side(nxt[a])] or legal
    invaders = [p for p, e in enemies if e.is_pacman]
    if invaders and me.scared_timer == 0:
        agent.cur_state = game_state
        mate = agent.mate_chaser(game_state)
        others = [mate] if mate is not None else []
        inv = min(invaders, key=lambda p: agent.dist(my_pos, p))
        return min(home, key=lambda a: (agent.invader_region(inv, [nxt[a]] + others), agent.dist(nxt[a], inv)))
    if invaders:
        return max(home, key=lambda a: min(agent.dist(nxt[a], p) for p in invaders))
    ref = min((p for p, _ in enemies), key=lambda p: agent.dist(my_pos, p), default=None)
    if ref is None:
        return home[0]
    crossing = min(agent.home_border, key=lambda b: agent.dist(ref, b))
    return min(home, key=lambda a: (agent.dist(nxt[a], crossing), agent.dist(nxt[a], ref)))

def _nostop_wrap(agent, inner):
    def get_action(game_state):
        action = inner(game_state)
        if action == Directions.STOP:
            try:
                alt = _nostop_choice(agent, game_state)
                if alt != Directions.STOP and alt in game_state.get_legal_actions(agent.index):
                    agent.nostop_fixes = getattr(agent, 'nostop_fixes', 0) + 1
                    return alt
            except Exception:
                traceback.print_exc()
                for a in game_state.get_legal_actions(agent.index):
                    if a != Directions.STOP:
                        return a
        return action
    return get_action

_nostop_create_team = create_team

def create_team(first_index, second_index, is_red, first=None, second=None, num_training=0, plan=None):
    team = _nostop_create_team(first_index, second_index, is_red, first=first, second=second,
                               num_training=num_training, plan=plan)
    for a in team:
        a.get_action = _nostop_wrap(a, a.get_action)
    return team

RACE_ALL = 0
RACE_KILL_DIST = 2
DEF_BOTH = 0

def _all_invading(agent, game_state):
    opp = [game_state.get_agent_state(o) for o in agent.get_opponents(game_state)]
    return opp and all(e.is_pacman for e in opp)

_two_prev_guard = RoleGuard.choose_action
_two_prev_att = RoleAttacker.choose_action

SCARED_LOOT = 1
SCARED_LOOT_MARGIN = 4
SCARED_GHOST_RULE = 1

# guard behaviour when we are scared or both enemies attack
def _two_guard(self, game_state):
    try:

        if SCARED_LOOT and self.roles_on(game_state):
            me = game_state.get_agent_state(self.index)
            if me.is_pacman and me.scared_timer > 0:
                my_pos = self.cell(me.get_position())
                if me.scared_timer > self.distance_home(my_pos) + SCARED_LOOT_MARGIN:
                    self.scared_loot = getattr(self, 'scared_loot', 0) + 1
                    return self.attack(game_state, self.QUOTA)
            elif SCARED_GHOST_RULE and not me.is_pacman and me.scared_timer > 0:

                my_pos = self.cell(me.get_position())
                food = self.get_food(game_state).as_list()
                trip = min((self.dist(my_pos, f) + self.distance_home(f) for f in food), default=INF)
                if me.scared_timer <= trip + SCARED_LOOT_MARGIN:
                    self.scared_hold = getattr(self, 'scared_hold', 0) + 1
                    return self.defend(game_state)
        if RACE_ALL and self.roles_on(game_state) and _all_invading(self, game_state):
            me = game_state.get_agent_state(self.index)
            my_pos = self.cell(me.get_position())
            inv = [p for p, e in self.enemy_states(game_state) if e.is_pacman]
            close = me.scared_timer == 0 and not me.is_pacman and \
                any(self.dist(my_pos, p) <= RACE_KILL_DIST for p in inv)
            if not close:
                self.race_moves = getattr(self, 'race_moves', 0) + 1
                return self.attack(game_state, self.QUOTA)
    except Exception:
        traceback.print_exc()
    return _two_prev_guard(self, game_state)

DEF_CARRY = 2
DEF_MIN_CARRY_INV = 0
DEF_SCARED = 0

# if an invader carries a lot of food our attacker comes back to cut it
HUNT_LOADED = 12
HUNT_HOME = 3
HUNT_CARRY = 2

# this method sends the attacker to cut an invader with lots of food
def _hunt_loaded(self, game_state):

    me = game_state.get_agent_state(self.index)
    if me.scared_timer > 0 or me.num_carrying > HUNT_CARRY:
        return None
    my_pos = self.cell(me.get_position())
    loaded = [(p, e) for p, e in self.enemy_states(game_state) if e.is_pacman and e.num_carrying >= HUNT_LOADED]
    if not loaded:
        return None
    if me.is_pacman:
        if self.distance_home(my_pos) > HUNT_HOME:
            return None
    inv, _ = max(loaded, key=lambda t: t[1].num_carrying)
    route, _ = _block_route_cells(self, inv) if hasattr(self, 'cur_state') else (set(), 0)
    home_pos = my_pos if not me.is_pacman else min(self.home_border, key=lambda b: self.dist(my_pos, b))
    lead = self.dist(my_pos, home_pos)
    if not any(lead + self.dist(home_pos, c) < self.dist(inv, c) for c in route):
        return None
    self.hunts = getattr(self, 'hunts', 0) + 1
    if me.is_pacman:
        action, _ = self.bfs(my_pos, [home_pos])
        return action if self.legal(game_state, action) and action != Directions.STOP else None
    return self.defend(game_state)

# attacker behaviour with the extra defense rules
def _two_att(self, game_state):
    try:
        if HUNT_LOADED and self.roles_on(game_state):
            self.cur_state = game_state
            a = _hunt_loaded(self, game_state)
            if a is not None:
                return a
        if DEF_BOTH and (DEF_BOTH >= 2 or self.roles_on(game_state)) and _all_invading(self, game_state):
            me = game_state.get_agent_state(self.index)
            inv_carry = sum(e.num_carrying for _, e in self.enemy_states(game_state) if e.is_pacman)
            mate_scared = any(game_state.get_agent_state(i).scared_timer > 0 for i in self.team)
            if me.scared_timer == 0 and (DEF_SCARED or not mate_scared) and inv_carry >= DEF_MIN_CARRY_INV:
                if not me.is_pacman and me.num_carrying == 0:
                    self.def_both = getattr(self, 'def_both', 0) + 1
                    return self.defend(game_state)
                if DEF_BOTH >= 2 and me.is_pacman and me.num_carrying <= DEF_CARRY:
                    my_pos = self.cell(me.get_position())
                    active = [p for p, e in self.enemy_states(game_state) if not e.is_pacman and e.scared_timer <= 2]
                    action, _ = self.bfs(my_pos, self.home_border, self.danger_zone(active, my_pos))
                    if action is not None and self.legal(game_state, action) and action != Directions.STOP:
                        self.def_return = getattr(self, 'def_return', 0) + 1
                        return action
    except Exception:
        traceback.print_exc()
    return _two_prev_att(self, game_state)

RoleGuard.choose_action = _two_guard
RoleAttacker.choose_action = _two_att

# scared reset: being eaten while scared costs nothing and we respawn normal
RESET = 1
RESET_MARGIN = 0
RESET_MIN_SCARE = 6

# lets the invader eat our scared ghost when it is next to us
def _reset_action(agent, game_state):
    me = game_state.get_agent_state(agent.index)
    if me.is_pacman or me.scared_timer < RESET_MIN_SCARE:
        return None
    my_pos = agent.cell(me.get_position())
    invaders = [p for p, e in agent.enemy_states(game_state) if e.is_pacman]
    if not invaders:
        return None
    start = agent.cell(game_state.get_initial_agent_position(agent.index))
    best = None
    for p in invaders:
        d = agent.dist(my_pos, p)
        if RESET < 2 and d > 1:
            continue
        back = agent.dist(start, p)
        if d + back + RESET_MARGIN < me.scared_timer and (best is None or d < best[0]):
            best = (d, p)
    if best is None:
        return None
    action, _ = agent.bfs(my_pos, [best[1]], allowed=agent.on_my_side)
    if action is None or action == Directions.STOP or action not in game_state.get_legal_actions(agent.index):
        return None
    agent.resets = getattr(agent, 'resets', 0) + 1
    return action

def _reset_wrap(agent, inner):
    def get_action(game_state):
        action = inner(game_state)
        if RESET:
            try:
                a = _reset_action(agent, game_state)
                if a is not None:
                    return a
            except Exception:
                traceback.print_exc()
        return action
    return get_action

_reset_create_team = create_team

def create_team(first_index, second_index, is_red, first=None, second=None, num_training=0, plan=None):
    team = _reset_create_team(first_index, second_index, is_red, first=first, second=second,
                              num_training=num_training, plan=plan)
    for a in team:
        a.get_action = _reset_wrap(a, a.get_action)
    return team
