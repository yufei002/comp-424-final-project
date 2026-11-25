"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time

# resources
# 500mb memory 
# 30s init time 
# 2s step time per move
# 5mb file 
# non persistent storage/agent

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        # the init has no args, meaning we dont know the state of the board 
        # we dont know which piece is randomly removed from the board, 
        # we dont know which player we are, we dont know the random removed block
        #  and we dont know the reserves of either player
        super().__init__()
        self.name = "StudentAgent"

    # thinking time is only limited during the step function, not during init.
    # this means that no threading while oponent is thinking is allowed
    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.
        return greedy(board, reserves, player, opponent)


# simple greedy bot just to test the gui and the given agents
# takes a win if there is one
# skips moves that uncover a line for the other player
# else picks the move with the best line count
from helpers import LINES

def score(b, me, opp):
	own, sz = top_view(b)
	s = 0
	for line in LINES[WIN_LENGTH]:
		a = 0
		d = 0
		dead = False
		for (r, c) in line:
			if own[r][c] == me:
				a += 1
			elif own[r][c] == opp:
				d += 1
			elif own[r][c] == OBSTACLE:
				dead = True
		if dead:
			continue
		if d == 0:
			s += a * a
		if a == 0:
			s -= d * d
	return s

def greedy(board, reserves, me, opp):
	moves = get_valid_moves(board, reserves, me)
	best = moves[0]
	top = -10000
	for m in moves:
		b, r = copy_state(board, reserves)
		execute_move(b, r, me, m)
		w = check_winner(b, me)
		if w == me:
			return m
		if w == opp:
			continue
		s = score(b, me, opp)
		if s > top:
			top = s
			best = m
	return best
