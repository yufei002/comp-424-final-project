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


# 2.0 the starter helpers again but on the bitboards
# bits is the tuple board_to_bitboards gives back
# res is the 6 reserve counts in the same order as the first 6 masks
# a cell is its number 0 to 15 which is row * 4 + col
# a move is (src, dest, size) like the helper Move
# src is None when the piece comes from the reserve

# one mask per line of LINES[WIN_LENGTH]
# empty until line_bits runs for the first time
LINE_BITS = []


# gives back LINE_BITS and fills it the first time
# a loop outside of a function makes the validator warn
def line_bits():
	if not LINE_BITS:
		for line in LINES[WIN_LENGTH]:
			mask = 0

			for (r, c) in line:
				mask |= 1 << (r * 4 + c)

			LINE_BITS.append(mask)

	return LINE_BITS


# the numpy reserves as 6 plain counts
def to_res(reserves):
	res = []

	for p in (1, 2):
		for s in range(3):
			res.append(int(reserves[p, s]))

	return tuple(res)


# our move tuple back to the Move that step has to return
def to_move(m):
	src, dest, size = m

	if src is not None:
		src = (src // 4, src % 4)

	return Move(src, (dest // 4, dest % 4), size)


# every legal move of turn
# same moves in the same order as get_valid_moves
def valid_moves(bits, res, turn):
	p1_s, p1_m, p1_l, p2_s, p2_m, p2_l, obs = bits
	medium = p1_m | p2_m
	large = p1_l | p2_l
	k = (turn - 1) * 3

	# cells where a piece of each size can not go
	# a small only fits on an empty cell
	# a medium fits on a small too
	# a large fits on everything but a large
	shut = (obs | p1_s | p2_s | medium | large, obs | medium | large, obs | large)

	# our pieces of each size with nothing on top of them
	tops = (bits[k] & ~(medium | large), bits[k + 1] & ~large, bits[k + 2])

	# spots[size] is the cells a piece of that size can go on
	spots = []

	for size in range(3):
		cells = []

		for cell in range(16):
			if (shut[size] >> cell) & 1 == 0:
				cells.append(cell)

		spots.append(cells)

	moves = []

	# placements from the reserve
	for size in range(3):
		if res[k + size] > 0:
			for dest in spots[size]:
				moves.append((None, dest, size))

	if not ALLOW_MOVES:
		return moves

	# board moves
	# the old cell is never in spots so a piece can not land where it was
	for src in range(16):
		for size in range(3):
			if (tops[size] >> src) & 1:
				for dest in spots[size]:
					moves.append((src, dest, size))

	return moves


# plays m for turn and gives back the new bits and the new res
# the ones passed in are not changed so there is nothing to undo
# m has to come from valid_moves - nothing is checked here
def make_move(bits, res, turn, m):
	src, dest, size = m
	i = (turn - 1) * 3 + size
	nb = list(bits)
	nr = list(res)

	if src is None:
		nr[i] -= 1
	else:
		# lift the piece off its old cell
		# what was under it is still in its own mask so it shows again
		nb[i] &= ~(1 << src)

	nb[i] |= 1 << dest

	return tuple(nb), tuple(nr)


# who has a line after last moved - 1 or 2 and 0 for nobody
def who_won(bits, last):
	tops = get_top_view(bits)
	other = 3 - last

	# the other player is checked first
	# lifting a piece can uncover their line and then they win
	for p in (other, last):
		top = tops[p - 1]

		for mask in line_bits():
			if (top & mask) == mask:
				return p

	return 0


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


# 2.0 the same count as score but read from the bitboards
# minimax calls this one now
def score_bits(bits, me, opp):
	tops = get_top_view(bits)
	mine = tops[me - 1]
	theirs = tops[opp - 1]
	obs = bits[6]
	total = 0

	for mask in line_bits():
		# a line through the obstacle can never be filled
		if mask & obs:
			continue

		# bit_count gives how many bits are 1
		a = (mine & mask).bit_count()
		d = (theirs & mask).bit_count()

		if d == 0:
			total += a * a
		if a == 0:
			total -= d * d

	return total


# 2.1 points for the pieces that sit under a piece of the other side
# a covered piece is out of the game until the piece on top moves
# ours under theirs count against us and theirs under ours count for us
# a small counts 1 and a medium 2 - a large is never covered
def buried(bits, me, opp):
	tops = get_top_view(bits)
	mine = tops[me - 1]
	theirs = tops[opp - 1]
	k = (me - 1) * 3
	j = (opp - 1) * 3

	# our small and medium on the cells where their piece is on top
	lost = (bits[k] & theirs).bit_count() + 2 * (bits[k + 1] & theirs).bit_count()

	# their small and medium on the cells where our piece is on top
	held = (bits[j] & mine).bit_count() + 2 * (bits[j + 1] & mine).bit_count()

	return held - lost


# cells where piece can complete line
# a win : cell empty or coverable that would give player's move 4 in a row
# a block : a cell that blocks an opponent's row or line preventing them from  
# completing 4 in a row
def hot_cells(tops, obs, turn, other): # 2.0 takes the top masks and gives back 2 masks
	wins = 0
	blocks = 0
	need = WIN_LENGTH - 1
	mine = tops[turn - 1]
	theirs = tops[other - 1]

	for mask in line_bits():
		# a line through the obstacle can never be filled
		if mask & obs:
			continue

		# the cells of this line where we are not on top
		rest = mask & ~mine

		if (mine & mask).bit_count() == need:
			wins |= rest
		if (theirs & mask).bit_count() == need:
			blocks |= rest

	return wins, blocks	
			

# order for key retrival is biggest to lowest
# then priority is the following: winning move, blocking move, killer move,
# gobbling move, moving bigger pieces, then finally a history heuristic
def order_key(m, theirs, wins, blocks, killers, history): # 2.0 m is a tuple and the rest are masks
	src, dest, size = m
	return((wins >> dest) & 1, (blocks >> dest) & 1, m in killers,
		   (theirs >> dest) & 1, size, history.get(m, 0))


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
		return score_bits(b, me, opp) + buried(b, me, opp) # 2.1 the covered pieces count too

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
		key = (b, r, turn, ply) # 2.0 the bitboards and the reserves are the key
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
	moves = valid_moves(b, r, turn) # 2.0

	# if no legal moves for player, then player loses
	if not moves:
		return -2 * WIN if maxing else 2 * WIN

	if ORDERING:
		tops = get_top_view(b) # 2.0
		theirs = tops[other - 1] # 2.0
		wins, blocks = hot_cells(tops, b[6], turn, other) # 2.0
		
		killers = ctx.killers.get(ply, ())
		hist = ctx.history
		moves.sort(key=lambda m: order_key(m, theirs, wins, blocks, killers, hist), # 2.0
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
		nb, nr = make_move(b, r, turn, m) # 2.0
		w = who_won(nb, turn) # 2.0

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
def search(bits, res, moves, me, opp, d, ply, ctx): # 2.0 takes the bitboards and the 6 reserve counts
	best = moves[0]
	top = -2 * WIN
	values = {}

	for m in moves:
		b, r = make_move(bits, res, me, m) # 2.0
		w = who_won(b, me) # 2.0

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

	# 2.0 the numpy board is converted once here
	# the search only sees the bitboards after this
	bits = board_to_bitboards(board)
	res = to_res(reserves)
	moves = valid_moves(bits, res, me)

	if ORDERING:
		tops = get_top_view(bits) # 2.0
		wins, blocks = hot_cells(tops, bits[6], me, opp) # 2.0
		moves.sort(key=lambda m: order_key(m, tops[opp - 1], wins, blocks, (), ctx.history), reverse=True) # 2.0
	best = moves[0]
	done = 0
	d = 1

	# iterative deepening - look 1 turn ahead then 2 then 3
	# keep going until the time is used up
	# only a depth that finished can change the move
	while d <= MAX_PLIES - ply:
		try:
			m, v, values = search(bits, res, moves, me, opp, d, ply, ctx) # 2.0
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

	return to_move(best) # 2.0 back to the Move that the game wants
