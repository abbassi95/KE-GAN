"""Train KE-GAN v2 on the intact measurements. Arguments are Config fields as key=value.

    python experiments/train_loop.py name=loop_s0 seed=0
    python experiments/train_loop.py name=nod_s0 seed=0 variant=nod
"""
import sys

from kegan.data import load_intact40
from kegan.loop.train import Config, train

if __name__ == "__main__":
    cfg = Config.from_args(sys.argv[1:])
    print(cfg, flush=True)
    train(cfg, load_intact40())
