"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
					 check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time

from helpers import LINES, state_key

# resources
# 500mb memory 
# 30s init time 
# 2s step time per move
# 5mb file 
# non persistent storage/agent

# order of operations: 
# When its our turn, game calls step() with the current board state
# That calls pick(), our function that picks the next move to play
	# First it get the valid moves and orders them into best moves first so that AB pruning can be more effective
	# Picks then runl an iterative depth serach of search()
		# search() is just minimax AB pruning at a specific depth d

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
		# how many times step got called in this game
		self.calls = 0
		self.last_search = None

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

		# step is not told the turn number so we count our own calls
		ply = 2 * self.calls + player - 1
		self.calls += 1
		
		try:   	
			return pick(board, reserves, player, opponent, start, ply, self)

		# strike prevention safety net: only legal moves can be played
		except Exception: 
			return get_valid_moves(board, reserves, player)[0]


# plain minimax - this beats the greedy and random
# looks DEPTH turns ahead with the given helpers 
# a win counts more the sooner it comes

LIMIT = 1.5
WIN = 10000
ORDERING = True
CACHE = True

# 1.4 what kind of value the cache holds for a position
# EXACT - the real value
# LOWER - the real value is this or more (the search got cut off early)
# UPPER - the real value is this or less
EXACT = 0
LOWER = 1
UPPER = 2

# raised inside the search when the time for this move is used up
class TimeUp(Exception):
	pass

# this is what the search remembers for 1 move
class Ctx:
	def __init__(self, start):
		self.start = start 
		self.killers = {} # last 2 moves that caused pruning at ply
		self.history = {} # frequency of pruning, deeper implies counting more
		self.nodes = 0 # position
		self.cache = {} # 1.4 positions already searched in this move
		

def board_to_bitboards(board):
	"""
	Input: 4x4x3 numpy board
	Output: the state bitboards (p1_small, p1_medium, p1_large, p2_small, p2_medium, p2_large, obstacle)
	"""
	# initialize all bitboards to 0
	p1_small = p1_medium = p1_large = 0
	p2_small = p2_medium = p2_large = 0
	obstacle = 0

	# loop through all cells
	for r in range(4):
		for c in range(4):

			# 1 at this cell's 1D index (0-15)
			bit = 1 << (r * 4 + c)

			# check if this cell is the obstacle
			if board[r, c, 0] == 3:
				obstacle |= bit
				continue

			# go through each size in this cell
			for s in range(3):
				val = board[r, c, s]

				if val == 1:	# player 1
					if s == 0:
						p1_small |= bit
					elif s == 1:
						p1_medium |= bit
					elif s == 2:
						p1_large |= bit

				elif val == 2:  # player 2
					if s == 0:
						p2_small |= bit
					elif s == 1:
						p2_medium |= bit
					elif s == 2:
						p2_large |= bit

	return (p1_small, p1_medium, p1_large, p2_small, p2_medium, p2_large, obstacle)


def get_top_view(state_bitboards):
	"""
	Input: state bitboards of the form (p1_s, p1_m, p1_l, p2_s, p2_m, p2_l, obs)
	Output: bitboards (top_p1, top_p2)
	"""
	p1_s, p1_m, p1_l, p2_s, p2_m, p2_l, obs = state_bitboards

	all_large = p1_l | p2_l
	all_medium = p1_m | p2_m

	# player 1 and player 2 top pieces
	top_p1 = (p1_l | (p1_m & ~all_large) | (p1_s & ~all_large & ~all_medium)) & 0xFFFF
	top_p2 = (p2_l | (p2_m & ~all_large) | (p2_s & ~all_large & ~all_medium)) & 0xFFFF

	return (top_p1, top_p2)


# This is the leaf node eval function used by minimax when search is cut off by depth
# b, board which is a 4x4x3 array of b[row, col, size] = value
	# row and column 0 - 3, size 0 for small, 1 for medium and 2 for large
	# value = 0 for empty, 1 for player 1 (BLUE), 2 for player 2 and 3 for obstacle
		# and it represent the stack

	# for exaple BROWNS's small lowest, player 1's medium on top, no large
	# b[0, 0] = [2, 1, 0]

# me, 1 if we move first, 2 if we move second
# opp, 1 if opponent move first, 2 if opponent move second
def score(b, me, opp):
	"""Return the score of the position for the given player, used for minimax eval"""
	# takes a board and returns the flat [row, col] view of the top board and the size of the top piece
	owner, size = top_view(b) # owner of the top piece and its sizes, same values as described above

	# conversion matrix to list, ex of a post conversion
	# [[1, 2, 0, 0], [0, 3, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]]
	owner = owner.tolist() 
	score = 0

	# line from every possible len 3 and len 4 lines in a 4x4 grid
	for line in LINES[WIN_LENGTH]:
		a = 0	   # nb of squares on a line that has OUR piece on top
		d = 0 	   # nb of squares on a line that has opponent piece on top
		dead = False

		for (r, c) in line:
			x = owner[r][c]
			if x == me:
				a += 1
			elif x == opp:
				d += 1
			elif x == OBSTACLE:
				dead = True

		if dead:
			continue

		# using our scoring system 
		# a line of size 1 = 1 point, size 2 = 4 points, size 3 = 9 points hence the square
		# with a plain linear system, the pieces would count for the same. More on this in the report
		if d == 0:
			score += a * a
		if a == 0:
			score -= d * d
	return score


# cells where piece can complete line
# a win : cell empty or coverable that would give player's move 4 in a row
# a block : a cell that blocks an opponent's row or line preventing them from  
# completing 4 in a row
def hot_cells(own, turn, other):
	wins = set()
	blocks = set()
	need = WIN_LENGTH - 1
	for line in LINES[WIN_LENGTH]:
		mine = 0
		opp = 0
		rest = []
		dead = False
		for (r, c) in line:
			x = own[r][c]
			if (x == turn):
				mine += 1
			elif (x == OBSTACLE):
				dead = True
			else:
				if x == other:
					opp += 1
				rest.append((r,c))
				
		if (dead):
			continue
		if (mine == need):
			wins.update(rest)
		if (opp == need):
			blocks.update(rest)
	return wins, blocks	
			

# order for key retrival is biggest to lowest
# then priority is the following: winning move, blocking move, killer move,
# gobbling move, moving bigger pieces, then finally a history heuristic
def order_key(m, own, other, wins, blocks, killers, history):
	r, c = m.dest
	return(m.dest in wins, m.dest in blocks, m in killers, 
		   own[r][c] == other, m.size, history.get(m, 0))


# move caused alpha-beta pruning, raises its history score and save
# move as a killer move for this ply
def remember_cutoff(ctx, ply, m, d):
	k = ctx.killers.get(ply)
	if (k is None):
		ctx.killers[ply] = [m]
	elif (m not in k):
		k.insert(0, m)
		del k[2:]
	ctx.history[m] = ctx.history.get(m, 0) + d*d
	
	
# b board, r reserves, turn (1 or 2) whose turn it is to play, me (1 or 2) our player number, opp opponent player number (1 or 2)
# d is how many turns are left to look at, which is just depth
# alpha (-20000 start), beta (20000 start), self explanatory
# ply is how many turns were played in the game so far
# ctx, search's memory/ context, shared by every call in one move
	# stores start time, killer moves, history of pruning and number of nodes searched and positions count
def minimax(b, r, turn, me, opp, d, alpha, beta, ply, ctx):
	"""Return the value of the position for me when its turn to play"""
	ctx.nodes += 1
	if d == 0:
		return score(b, me, opp)

	# out of time so drop this whole search
	if time.perf_counter() - ctx.start > LIMIT:
		raise TimeUp()

	# 1.4 position cache
	# two different move orders can end on the same board at the same turn
	# so look if this one was searched already in this move
	# a0 and b0 keep the alpha and beta we came in with
	a0 = alpha
	b0 = beta
	first = None

	if CACHE:
		key = (state_key(b, r, turn), ply)
		hit = ctx.cache.get(key)

		if hit is not None:
			hd, kind, hv, first = hit

			# only reuse a value that was searched just as deep as we need now
			if hd == d:
				if kind == EXACT:
					return hv
				if kind == LOWER and hv >= beta:
					return hv
				if kind == UPPER and hv <= alpha:
					return hv

	other = 3 - turn
	maxing = turn == me
	moves = get_valid_moves(b, r, turn)

	# if no legal moves for player, then player loses
	if not moves:
		return -2 * WIN if maxing else 2 * WIN

	if ORDERING:
		own = top_view(b)[0].tolist()
		wins, blocks = hot_cells(own, turn, other)
		
		killers = ctx.killers.get(ply, ())
		hist = ctx.history
		moves.sort(key=lambda m: order_key(m, own, other, wins, blocks, killers, hist),
				   reverse=True)

	# 1.4 the best move found here last time goes first
	if first is not None and first in moves:
		moves.remove(first)
		moves.insert(0, first)

	if maxing:
		best = -2 * WIN
	else:
		best = 2 * WIN

	# 1.4 the move that gave best - saved in the cache
	bm = None

	for m in moves:
		nb, nr = copy_state(b, r)
		execute_move(nb, nr, turn, m)
		w = check_winner(nb, turn)

		if w == me:
			v = WIN + d
		elif w == opp:
			v = -WIN - d
		elif ply + 1 >= MAX_PLIES:
			# the game stops as a draw after turn 100
			v = 0
		else:
			v = minimax(nb, nr, other, me, opp, d - 1, alpha, beta, ply + 1, ctx)

		if maxing:
			if v > best:
				best = v
				bm = m
			if best > alpha:
				alpha = best
		else:
			if v < best:
				best = v
				bm = m
			if best < beta:
				beta = best


		# if winning move exist, take it above any other move		
		if w == turn:
			break


		# AB pruning - the other side already has a better option
		# so this branch never gets played and we stop looking
		if alpha >= beta:
			if ORDERING:
				remember_cutoff(ctx, ply, m, d)
			break

	# 1.4 save what we found for this position
	# best at a0 or under - we only know the real value is that or less
	# best at b0 or over - we only know the real value is that or more
	# in between its the real value
	if CACHE:
		if best <= a0:
			kind = UPPER
		elif best >= b0:
			kind = LOWER
		else:
			kind = EXACT

		ctx.cache[key] = (d, kind, best, bm)

	return best


# one full search d turns deep
# gives back the best move and what its worth
def search(board, reserves, moves, me, opp, d, ply, ctx):
	best = moves[0]
	top = -2 * WIN
	values = {}

	for m in moves:
		b, r = copy_state(board, reserves)
		execute_move(b, r, me, m)
		w = check_winner(b, me)

		if w == me:
			return m, WIN + d, {m : WIN + d}
		if w == opp:
			v = -WIN - d
		elif ply + 1 >= MAX_PLIES:
			v = 0
		else:
			# top is the best move so far so its our alpha
			v = minimax(b, r, opp, me, opp, d - 1, top, 2 * WIN, ply + 1, ctx)

		values[m] = v
		if v > top:
			top = v
			best = m

	return best, top, values


def pick(board, reserves, me, opp, start, ply, agent):
	ctx = Ctx(start)
	moves = get_valid_moves(board, reserves, me)

	if ORDERING:
		own = top_view(board)[0].tolist()
		wins, blocks = hot_cells(own, me, opp)
		moves.sort(key=lambda m: order_key(m, own, opp, wins, blocks, (), ctx.history), reverse=True)
	best = moves[0]
	done = 0
	d = 1

	# iterative deepening - look 1 turn ahead then 2 then 3
	# keep going until the time is used up
	# only a depth that finished can change the move
	while d <= MAX_PLIES - ply:
		try:
			m, v, values = search(board, reserves, moves, me, opp, d, ply, ctx)
		except TimeUp:
			break
		except Exception:
			break

		best = m
		done = d

		# a sure win or a sure loss stays the same if we look deeper
		if v >= WIN or v <= -WIN:
			break

		if ORDERING: 
			# sort keys then finds best move to take by how they scored
			moves.sort(key=lambda mv: values.get(mv, -3 * WIN), reverse=True)
		d += 1

	agent.last_search = (done, ctx.nodes, time.perf_counter() - start)
			
	return best
