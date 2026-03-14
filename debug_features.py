"""Debug: check 9 features are correctly set and updated."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import torch
from common.Dynamic_HYPER_PARAMETER import *
from common.TORCH_OBJECTS import *
from common.Dynamic_Instance_generation import input_generation
from rl_rollout.DWTA_Simulator_rollout import Environment

print(f"NUM_FEATURES={NUM_FEATURES}, NUM_WEAPON_FEATURES={NUM_WEAPON_FEATURES}")

ae, wtp = input_generation(
    NUM_WEAPON=5, NUM_TARGET=5, value=None, prob=None,
    TW=None, max_time=5, batch_size=1,
)

print(f"\nae shape: {ae.shape}")
names = ['ammo', 'avail', 'time_left', 'wait', 'hits', 'start', 'end', 'value', 'prob']
f = ae[0, 0, :]
for i, (name, val) in enumerate(zip(names, f)):
    print(f"  [{i}] {name:12s} = {val.item():.4f}")

ae_exp = ae.unsqueeze(1)
wtp_exp = wtp.unsqueeze(1)
env = Environment(ae_exp, wtp_exp, max_time=5)

action = torch.tensor([[0]], device=DEVICE)
env.update_internal_variables(selected_action=action)

print(f"\nAfter firing W0->T0:")
enc = env.assignment_encoding[0, 0, 0, :]
for i, (name, val) in enumerate(zip(names, enc)):
    print(f"  [{i}] {name:12s} = {val.item():.4f}")

env.time_update()
print(f"\nAfter time_update:")
enc = env.assignment_encoding[0, 0, 0, :]
for i, (name, val) in enumerate(zip(names, enc)):
    print(f"  [{i}] {name:12s} = {val.item():.4f}")

print("\nDone.")
