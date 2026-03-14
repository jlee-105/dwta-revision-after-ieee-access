"""
Evaluate all checkpoints on fixed seed instances.
Computes objective = alpha * remaining_value_normalized + (1-alpha) * cost_normalized
"""
import sys, os, glob, torch
sys.path.insert(0, os.path.dirname(__file__))

from common.Dynamic_HYPER_PARAMETER import *
from common.TORCH_OBJECTS import *
from common.Dynamic_Instance_generation import input_generation
from common.DWTA_GNN import create_gnn_actor
from rl_rollout.DWTA_Simulator_rollout import Environment

EVAL_ALPHA = 1.0  # pure destruction
EVAL_N = 50
EVAL_NW, EVAL_NT, EVAL_MT = 5, 5, 5
SEED = 42
CKPT_DIR = "result/GNN_TRAIN_20260308"


def generate_fixed_instances(n, seed):
    """Generate n instances with fixed seed for fair comparison."""
    torch.manual_seed(seed)
    instances = []
    for _ in range(n):
        ae, wtp = input_generation(
            NUM_WEAPON=EVAL_NW, NUM_TARGET=EVAL_NT,
            value=None, prob=None, TW=None,
            max_time=EVAL_MT, batch_size=1, alpha=EVAL_ALPHA,
        )
        instances.append((ae.clone(), wtp.clone()))
    return instances


@torch.no_grad()
def evaluate_model(actor, instances):
    """Evaluate actor on fixed instances, return avg objective."""
    actor.eval()
    total_remaining = 0.0
    total_cost_norm = 0.0

    for ae, wtp in instances:
        ae_exp = ae.unsqueeze(1)
        wtp_exp = wtp.unsqueeze(1)
        env = Environment(ae_exp, wtp_exp, max_time=EVAL_MT)

        init_value = env.current_target_value[:, :, 0:EVAL_NT].sum().item()

        for _ in range(EVAL_MT):
            for _ in range(EVAL_NW):
                mask = env.mask.clone()
                if (mask > 0).any():
                    policy, _ = actor(env.assignment_encoding, env.weapon_to_target_prob, mask)
                    flat = policy.view(-1, EVAL_NW * EVAL_NT + 1)
                    action = flat.argmax(dim=1).view(1, 1)
                else:
                    action = torch.tensor([[EVAL_NW * EVAL_NT]], device=DEVICE)
                env.update_internal_variables(selected_action=action)
            env.time_update()

        remaining = env.current_target_value[:, :, 0:EVAL_NT].sum().item()
        cost_norm = env.total_cost.sum().item() / max(env.max_possible_cost, 1e-8)
        remaining_norm = remaining / max(init_value, 1e-8)

        total_remaining += remaining_norm
        total_cost_norm += cost_norm

    n = len(instances)
    avg_remaining = total_remaining / n
    avg_cost = total_cost_norm / n
    objective = EVAL_ALPHA * avg_remaining + (1 - EVAL_ALPHA) * avg_cost
    destruction = 1.0 - avg_remaining

    return objective, destruction, avg_remaining, avg_cost


def main():
    print(f"Generating {EVAL_N} fixed instances (seed={SEED}) ...")
    instances = generate_fixed_instances(EVAL_N, SEED)
    print(f"Done. Evaluating checkpoints in {CKPT_DIR} ...\n")

    ckpt_folders = sorted(glob.glob(os.path.join(CKPT_DIR, "CheckPoint_epoch*")))
    print(f"Found {len(ckpt_folders)} checkpoints.\n")

    results = []
    best_obj = float('inf')
    best_epoch = None

    for folder in ckpt_folders:
        epoch_str = os.path.basename(folder).replace("CheckPoint_epoch", "")
        epoch = int(epoch_str)

        actor_path = os.path.join(folder, "GNN_ACTOR_state_dic.pt")
        if not os.path.exists(actor_path):
            continue

        actor = create_gnn_actor().to(DEVICE)
        actor.load_state_dict(torch.load(actor_path, map_location=DEVICE, weights_only=False))

        obj, destr, rem, cost = evaluate_model(actor, instances)
        results.append((epoch, obj, destr, rem, cost))

        marker = ""
        if obj < best_obj:
            best_obj = obj
            best_epoch = epoch
            marker = " <-- BEST"

        print(f"Epoch {epoch:3d} | Obj={obj:.4f} | Destr={destr:.2%} | RemVal={rem:.4f} | Cost={cost:.4f}{marker}")

        del actor
        torch.cuda.empty_cache()

    print(f"\n{'='*60}")
    print(f"BEST MODEL: Epoch {best_epoch} | Objective = {best_obj:.4f}")
    print(f"Path: {CKPT_DIR}/CheckPoint_epoch{best_epoch:05d}/")
    print(f"{'='*60}")

    with open(os.path.join(CKPT_DIR, "checkpoint_evaluation.txt"), "w") as f:
        f.write(f"seed={SEED}, alpha={EVAL_ALPHA}, n_instances={EVAL_N}, size={EVAL_NW}x{EVAL_NT}x{EVAL_MT}\n")
        f.write(f"{'Epoch':>5} {'Objective':>10} {'Destruction':>12} {'RemVal':>10} {'Cost':>10}\n")
        for epoch, obj, destr, rem, cost in results:
            f.write(f"{epoch:5d} {obj:10.4f} {destr:12.2%} {rem:10.4f} {cost:10.4f}\n")
        f.write(f"\nBEST: Epoch {best_epoch}, Objective = {best_obj:.4f}\n")

    print(f"Results saved to {CKPT_DIR}/checkpoint_evaluation.txt")


if __name__ == "__main__":
    main()
