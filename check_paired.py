"""
학습 때 쓴 evaluate_pairwise_accuracy 함수를 그대로 사용해서
best_model.pkl의 실제 pairwise f1/gap을 측정
"""
import os, sys, pickle
import numpy as np
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
sys.path.insert(0, '/home/hail/Desktop/chess_pt')
sys.path.insert(0, '/home/hail/Desktop/chess_pt/JaxPref')

from JaxPref.utils import set_random_seed
set_random_seed(42)

from JaxPref.new_preference_exp_pair import ChessDataset, evaluate_pairwise_accuracy

with open('JaxPref/reward_model/chess/PrefTransformer/expert_0325_seed5/s5/best_model.pkl', 'rb') as f:
    rm = pickle.load(f)["reward_model"]

for name, d1, d2 in [
    ("train_eval (exp_vs_merged)", "/home/hail/chess_eval/exp_vs_merged/dataA",   "/home/hail/chess_eval/exp_vs_merged/dataB"),
    ("test      (exp_test)",       "/home/hail/chess_pairs_test_1/exp_test/dataA", "/home/hail/chess_pairs_test_1/exp_test/dataB"),
]:
    ds = ChessDataset(data_dir_1=d1, data_dir_2=d2, len_query=4)
    result = evaluate_pairwise_accuracy(rm, ds, batch_size=64)
    r1, r2 = result["r1"], result["r2"]
    print(f"\n{name}")
    print(f"  f1_score : {result['f1_score']:.4f}")
    print(f"  accuracy : {result.get('accuracy', float(np.mean(r1 > r2))):.4f}")
    print(f"  r1_mean  : {np.mean(r1):.3f}  (dataA = preferred)")
    print(f"  r2_mean  : {np.mean(r2):.3f}  (dataB = non-preferred)")
    print(f"  gap_mean : {np.mean(r1 - r2):.3f}")
    print(f"  r1>r2    : {np.mean(r1 > r2)*100:.1f}%")
