import argparse
import json
import os
from pathlib import Path
import random
import runpy
import sys
import threading

import numpy as np
import torch


parser = argparse.ArgumentParser()
parser.add_argument('--script', required=True)
parser.add_argument('--profile', required=True)
parser.add_argument('--audit-dir', type=Path, required=True)
args, overrides = parser.parse_known_args()
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
torch.cuda.init()
torch.cuda.set_device(0)
torch.ones(1, device='cuda').add_(1)
args.audit_dir.mkdir(parents=True, exist_ok=True)
if args.profile == 'reflection':
    from arbwam.stage2.planner.defense_agent import PreventionDiTAgent as Agent
else:
    from arbwam.stage2.planner.risk_dit_agent import RiskDriveJEPADiTAgent as Agent
original_compute = Agent.compute_trajectory
counter = 0
from navsim.common.dataloader import SceneLoader
original_input = SceneLoader.get_agent_input_from_token
context = threading.local()


def recorded_input(self, token):
    context.token = str(token)
    return original_input(self, token)


def audited_compute(self, agent_input, scene=None):
    global counter
    trajectory = original_compute(self, agent_input, scene)
    token = str(getattr(context, 'token', '') or getattr(self, '_eval_token', '') or counter)
    np.save(args.audit_dir / f'{counter:06d}_{token}.npy', trajectory.poses)
    with (args.audit_dir / 'order.jsonl').open('a') as stream:
        stream.write(json.dumps({'index': counter, 'token': token}) + '\n')
    counter += 1
    return trajectory


Agent.compute_trajectory = audited_compute
SceneLoader.get_agent_input_from_token = recorded_input
print(json.dumps({'agent_source': sys.modules[Agent.__module__].__file__,
                  'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
                  'pythonhashseed': os.environ.get('PYTHONHASHSEED')}), flush=True)
sys.argv = [args.script, *overrides]
runpy.run_path(args.script, run_name='__main__')

