"""Command line: python -m shoplearn train | evaluate | compare."""

import argparse
import hashlib
import json
import math
import sys

import numpy as np

import lab08_core as core
from shoplearn import checkpoint
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import GAMMA, Trainer

DEFAULT_ALPHA = 0.5
DEFAULT_HALF_LIFE = 50.0
DEFAULT_EPSILON = 0.2


class UsageError(Exception):
    """A wrong argument or a resume whose settings do not match."""


# 1. ARGUMENT CHECKS (argparse prints the message and exits with code 2)

def non_negative_int(text):
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {value}")
    return value


def positive_int(text):
    value = non_negative_int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def number(text):
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if math.isnan(value):
        raise argparse.ArgumentTypeError("nan is not allowed")
    return value


def alpha_value(text):
    value = number(text)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {text}")
    return value


def half_life_value(text):
    value = number(text)
    if not value > 0:
        raise argparse.ArgumentTypeError(f"must be > 0 (inf allowed), got {text}")
    return value


def epsilon_value(text):
    value = number(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {text}")
    return value


def n_seeds_value(text):
    value = positive_int(text)
    if value < 2:
        raise argparse.ArgumentTypeError(f"must be >= 2, got {value}")
    return value


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m shoplearn",
                                     description="Q-learning shop with checkpoints.")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train Q-learning and save a checkpoint")
    train.add_argument("--fee", type=non_negative_int, required=True)
    train.add_argument("--days", type=positive_int, required=True)
    train.add_argument("--seed", type=non_negative_int, required=True)
    train.add_argument("--out", required=True)
    train.add_argument("--resume")
    train.add_argument("--alpha", type=alpha_value)
    train.add_argument("--half-life", type=half_life_value)
    train.add_argument("--epsilon", type=epsilon_value)

    evaluate = sub.add_parser("evaluate", help="score the greedy policy of a checkpoint")
    evaluate.add_argument("file")

    compare = sub.add_parser("compare", help="compare the three routes of Lab 07")
    compare.add_argument("--fee", type=non_negative_int, required=True)
    compare.add_argument("--days", type=positive_int, required=True)
    compare.add_argument("--n-seeds", type=n_seeds_value, required=True)
    return parser


# 2. TRAIN

def run_train(args):
    if args.resume is None:
        trainer = Trainer(
            args.fee, args.seed,
            DEFAULT_ALPHA if args.alpha is None else args.alpha,
            DEFAULT_HALF_LIFE if args.half_life is None else args.half_life,
            DEFAULT_EPSILON if args.epsilon is None else args.epsilon)
    else:
        trainer = checkpoint.load(args.resume)
        given = {"fee": args.fee, "seed": args.seed, "alpha": args.alpha,
                 "half-life": args.half_life, "epsilon": args.epsilon}
        saved = {"fee": trainer.fee, "seed": trainer.seed, "alpha": trainer.alpha,
                 "half-life": trainer.half_life, "epsilon": trainer.epsilon}
        for name, value in given.items():
            if value is not None and value != saved[name]:
                raise UsageError(f"--{name} {value} does not match the checkpoint "
                                 f"({saved[name]})")
    trainer.train(args.days)
    checkpoint.save(trainer, args.out)


# 3. EVALUATE

def q_sha256(q):
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def run_evaluate(args):
    trainer = checkpoint.load(args.file)
    params = trainer.params
    policy = core.greedy_policy(trainer.q, trainer.mask)
    score = core.score_policy(params, policy, GAMMA)
    optimum = core.run_value_iteration(params, GAMMA, bellman_backup).score
    result = {
        "days_trained": trainer.days_trained,
        "fee": trainer.fee,
        "seed": trainer.seed,
        "alpha": trainer.alpha,
        "half_life": "inf" if math.isinf(trainer.half_life) else trainer.half_life,
        "epsilon": trainer.epsilon,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "q_sha256": q_sha256(trainer.q),
    }
    print(json.dumps(result, allow_nan=False))


# 4. COMPARE

def run_compare(args):
    params = core.ShopParams(order_fixed_cost=args.fee)
    cmp = core.compare_strategies(
        params, GAMMA, backup=bellman_backup, choose_action=epsilon_greedy,
        update=q_update, q_steps=args.days, seeds=tuple(range(args.n_seeds)))
    routes = []
    for row in cmp.rows():
        routes.append({"route": row["route"], "runs": row["runs"],
                       "score_mean": row["score_mean"], "score_sd": row["score_sd"],
                       "regret_mean": row["regret_mean"]})
    print(json.dumps({"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
                      "optimum": cmp.optimum, "routes": routes}))


# 5. MAIN

def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "train":
            run_train(args)
        elif args.command == "evaluate":
            run_evaluate(args)
        else:
            run_compare(args)
    except (checkpoint.CheckpointError, UsageError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: cannot write file: {exc}", file=sys.stderr)
        return 1
    return 0