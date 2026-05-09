import random
from flask import Flask, render_template, request, jsonify
import chess
from rl_agent import DQN, board_to_array

app = Flask(__name__)

board = chess.Board()
agent = DQN()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/game")
def game():
    global board
    # CRITICAL: Always sync the backend board when a user loads a fresh frontend game page.
    board.reset()
    color = request.args.get("color", "white").lower()
    return render_template("game.html", color=color)

@app.route("/reset", methods=["POST"])
def reset():
    global board
    board.reset()
    return jsonify({"status": "ok"})



piece_values = { chess.PAWN: 10, chess.KNIGHT: 30, chess.BISHOP: 30, chess.ROOK: 50, chess.QUEEN: 90, chess.KING: 0 }

def evaluate_board(b):
    if b.is_checkmate():
        return -9999 if b.turn else 9999
    score = 0
    for sq in chess.SQUARES:
        piece = b.piece_at(sq)
        if piece:
            val = piece_values.get(piece.piece_type, 0)
            score += val if piece.color == chess.WHITE else -val
    return score

def minimax(b, depth, alpha, beta, maximizing):
    if depth == 0 or b.is_game_over():
        return evaluate_board(b)
    
    legal_moves = list(b.legal_moves)
    if maximizing:
        max_eval = -float('inf')
        for move in legal_moves:
            b.push(move)
            eval_score = minimax(b, depth - 1, alpha, beta, False)
            b.pop()
            max_eval = max(max_eval, eval_score)
            alpha = max(alpha, eval_score)
            if beta <= alpha: break
        return max_eval
    else:
        min_eval = float('inf')
        for move in legal_moves:
            b.push(move)
            eval_score = minimax(b, depth - 1, alpha, beta, True)
            b.pop()
            min_eval = min(min_eval, eval_score)
            beta = min(beta, eval_score)
            if beta <= alpha: break
        return min_eval

def get_best_move(b, depth=3):
    best_move = None
    legal_moves = list(b.legal_moves)
    # Shuffle prevents strictly identical games on mirrored inputs
    random.shuffle(legal_moves)
    
    if b.turn == chess.WHITE:
        # Maximize for White
        max_val = -float('inf')
        for move in legal_moves:
            b.push(move)
            val = minimax(b, depth - 1, -float('inf'), float('inf'), False)
            b.pop()
            if val > max_val:
                max_val = val
                best_move = move
    else:
        # Minimize for Black
        min_val = float('inf')
        for move in legal_moves:
            b.push(move)
            val = minimax(b, depth - 1, -float('inf'), float('inf'), True)
            b.pop()
            if val < min_val:
                min_val = val
                best_move = move
                
    return best_move

@app.route("/move", methods=["POST"])
def move():
    data = request.json
    user_move = chess.Move.from_uci(data["move"])

    if user_move not in board.legal_moves:
        return jsonify({"error": "illegal move"})

    board.push(user_move)

    if board.is_game_over():
        return jsonify({"ai_move": None})

    # Execute upgraded Minimax AI
    ai_move_obj = get_best_move(board, depth=3)
    if not ai_move_obj:
        ai_move_obj = random.choice(list(board.legal_moves))
        
    board.push(ai_move_obj)

    return jsonify({
        "ai_move": ai_move_obj.uci()
    })

@app.route("/ai_start", methods=["POST"])
def ai_start():
    import random
    if len(board.move_stack) == 0:  
        
        # Minimax first move
        ai_move_obj = get_best_move(board, depth=3)
        if not ai_move_obj:
            ai_move_obj = random.choice(list(board.legal_moves))
            
        board.push(ai_move_obj)
        return jsonify({"ai_move": ai_move_obj.uci()})
        
    return jsonify({"error": "game already started"})

if __name__ == "__main__":
    app.run(debug=True)