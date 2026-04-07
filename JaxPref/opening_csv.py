import os
import csv
import random
import requests

# startpos
FEN_STARTPOS = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
BASE = "https://explorer.lichess.ovh"

# startpos 합법 첫 수 20개(안전용 필터)
LEGAL_FIRST_MOVES = {
    "a2a3","a2a4","b2b3","b2b4","c2c3","c2c4","d2d3","d2d4",
    "e2e3","e2e4","f2f3","f2f4","g2g3","g2g4","h2h3","h2h4",
    "b1a3","b1c3","g1f3","g1h3"
}

def fetch_firstmove_stats(db="lichess"):
    # db: "lichess" or "masters"
    url = f"{BASE}/{db}"
    params = {"variant": "standard", "fen": FEN_STARTPOS}
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r.json()

def get_probs(payload):
    # payload["moves"] each has uci, white, draws, black
    moves = payload.get("moves", [])
    rows = []
    total = 0
    for m in moves:
        uci = m.get("uci")
        if uci not in LEGAL_FIRST_MOVES:
            continue
        w = int(m.get("white", 0))
        d = int(m.get("draws", 0))
        b = int(m.get("black", 0))
        cnt = w + d + b
        if cnt <= 0:
            continue
        rows.append((uci, cnt))
        total += cnt

    rows_prob = [(uci, cnt / total, cnt) for (uci, cnt) in rows]
    rows_prob.sort(key=lambda x: x[1], reverse=True)  # high -> low
    return rows_prob

def write_one_move_csv(path, game_id, move_uci, label_value):
    # CSV는 "move 1개만" 넣고, padding은 collect()에서 처리하는 게 안전함
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["game_id", "move", "label"])
        w.writerow([game_id, move_uci, f"{label_value:.10f}"])

def make_pairs(out_root, rows_prob, topk=8, bottomk=8, n_pairs=30000, seed=0, label_mode="prob"):
    """
    label_mode:
      - "prob": label=확률 (추천: 0~1이라 안정적)
      - "count": label=빈도(count) (스케일 큼)
    """
    random.seed(seed)
    os.makedirs(out_root, exist_ok=True)

    train1 = os.path.join(out_root, "train1")
    train2 = os.path.join(out_root, "train2")
    os.makedirs(train1, exist_ok=True)
    os.makedirs(train2, exist_ok=True)

    # Top8 / Bottom8 (중간 4개는 버림)
    top = rows_prob[:topk]
    bottom = rows_prob[-bottomk:]

    top_moves = [u for (u, p, c) in top]
    bot_moves = [u for (u, p, c) in bottom]

    # lookup
    prob_map = {u: p for (u, p, c) in rows_prob}
    cnt_map  = {u: c for (u, p, c) in rows_prob}

    # 샘플링 가중치(Top은 확률 비례, Bottom도 확률 비례로 두면 “덜 이상한” low 분포가 됨)
    top_w = [prob_map[u] for u in top_moves]
    bot_w = [prob_map[u] for u in bot_moves]

    for i in range(n_pairs):
        gid = f"g{i:06d}"

        # train1: 높은 쪽
        a = random.choices(top_moves, weights=top_w, k=1)[0]
        # train2: 낮은 쪽
        b = random.choices(bot_moves, weights=bot_w, k=1)[0]

        if label_mode == "prob":
            la = prob_map[a]
            lb = prob_map[b]
        else:
            la = float(cnt_map[a])
            lb = float(cnt_map[b])

        write_one_move_csv(os.path.join(train1, f"{gid}.csv"), gid, a, la)
        write_one_move_csv(os.path.join(train2, f"{gid}.csv"), gid, b, lb)

    # 기록(어떤 top/bottom이었는지)
    with open(os.path.join(out_root, "top_bottom_moves.txt"), "w", encoding="utf-8") as f:
        f.write("TOP (high prob)\n")
        for u, p, c in top:
            f.write(f"{u}\tprob={p:.8f}\tcount={c}\n")
        f.write("\nBOTTOM (low prob)\n")
        for u, p, c in bottom:
            f.write(f"{u}\tprob={p:.8f}\tcount={c}\n")

if __name__ == "__main__":
    payload = fetch_firstmove_stats(db="lichess")  # 또는 "masters"
    rows_prob = get_probs(payload)

    # sanity: startpos는 20개가 나와야 정상(필터링 때문에 20 미만이면 DB응답이 일부 없을 수 있음)
    print("n_moves:", len(rows_prob))
    print("top5:", rows_prob[:5])
    print("bottom5:", rows_prob[-5:])

    make_pairs(
        out_root="/home/hail/Desktop/chess_pt/JaxPref/data/firstmove_pairs",
        rows_prob=rows_prob,
        topk=8,
        bottomk=8,
        n_pairs=30000,
        seed=13,
        label_mode="prob",
    )
    print("DONE")
