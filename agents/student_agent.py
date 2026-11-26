"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time

from helpers import LINES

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

        return pick(board, reserves, player, opponent, start)
        # return random_move(board, reserves, player)


# -----------------------------------------------------------------------------------------
# simple greedy bot just to test the gui and the given agents
# takes a win if there is one
# skips moves that uncover a line for the other player
# else picks the move with the best line count


# def score(b, me, opp):
# 	own, sz = top_view(b)
# 	s = 0
# 	for line in LINES[WIN_LENGTH]:
# 		a = 0
# 		d = 0
# 		dead = False
# 		for (r, c) in line:
# 			if own[r][c] == me:
# 				a += 1
# 			elif own[r][c] == opp:
# 				d += 1
# 			elif own[r][c] == OBSTACLE:
# 				dead = True
# 		if dead:
# 			continue
# 		if d == 0:
# 			s += a * a
# 		if a == 0:
# 			s -= d * d
# 	return s

# def greedy(board, reserves, me, opp):
# 	moves = get_valid_moves(board, reserves, me)
# 	best = moves[0]
# 	top = -10000
# 	for m in moves:
# 		b, r = copy_state(board, reserves)
# 		execute_move(b, r, me, m)
# 		w = check_winner(b, me)
# 		if w == me:
# 			return m
# 		if w == opp:
# 			continue
# 		s = score(b, me, opp)
# 		if s > top:
# 			top = s
# 			best = m
# 	return best


# -----------------------------------------------------------------------------------------
# yo one of yall add AB pruning 
# plain minimax - this beats the greedy and random
# looks DEPTH turns ahead with the given helpers 
# a win counts more the sooner it comes

DEPTH = 3
LIMIT = 1.5
WIN = 10000

# my pieces on open lines minus theirs
def score(b, me, opp):
	own, sz = top_view(b)
	own = own.tolist()
	s = 0

	for line in LINES[WIN_LENGTH]:
		a = 0
		d = 0
		dead = False

		for (r, c) in line:
			x = own[r][c]
			if x == me:
				a += 1
			elif x == opp:
				d += 1
			elif x == OBSTACLE:
				dead = True

		if dead:
			continue
		if d == 0:
			s += a * a
		if a == 0:
			s -= d * d
	return s

# value of the position for me when its turn to play
# d is how many turns are left to look at
# alpha is the best i can already get somewhere else
# beta is the best the other player can already get somewhere else
def minimax(b, r, turn, me, opp, d, alpha, beta):
	if d == 0:
		return score(b, me, opp)
	if turn == me:
		best = -2 * WIN
	else:
		best = 2 * WIN

	for m in get_valid_moves(b, r, turn):
		nb, nr = copy_state(b, r)
		execute_move(nb, nr, turn, m)
		w = check_winner(nb, turn)

		if w == me:
			v = WIN + d
		elif w == opp:
			v = -WIN - d
		else:
			v = minimax(nb, nr, 3 - turn, me, opp, d - 1, alpha, beta)

		if turn == me:
			if v > best:
				best = v
			if best > alpha:
				alpha = best
		else:
			if v < best:
				best = v
			if best < beta:
				beta = best

		# AB pruning - the other side already has a better option
		# so this branch never gets played and we stop looking
		if alpha >= beta:
			break

	return best


def pick(board, reserves, me, opp, start):
	moves = get_valid_moves(board, reserves, me)
	best = moves[0]
	top = -2 * WIN

	for m in moves:
		# out of time so keep what we have
		if time.perf_counter() - start > LIMIT:
			break

		b, r = copy_state(board, reserves)
		execute_move(b, r, me, m)
		w = check_winner(b, me)

		if w == me:
			return m
		if w == opp:
			v = -WIN - DEPTH
		else:
			# top is the best move so far so its our alpha
			v = minimax(b, r, opp, me, opp, DEPTH - 1, top, 2 * WIN)
		if v > top:
			top = v
			best = m
            
	return best
