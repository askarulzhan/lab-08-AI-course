"""Save a Trainer to a JSON file and load it back."""

import hashlib
import json
import os

import numpy as np

from shoplearn.training import Trainer

FORMAT_VERSION = 1


class CheckpointError(Exception):
    """The checkpoint is missing, damaged or of a version we do not read."""


def _checksum(body):
    """sha256 of the body written in a fixed way, to notice a changed file."""
    text = json.dumps(body, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def save(trainer, path):
    """Write the checkpoint. A temporary file is renamed at the end, so a crash
    never leaves a half-written file at `path`."""
    body = {
        "format_version": FORMAT_VERSION,
        "fee": trainer.fee,
        "seed": trainer.seed,
        "alpha": trainer.alpha,
        "half_life": trainer.half_life,
        "epsilon": trainer.epsilon,
        "days_trained": trainer.days_trained,
        "q": trainer.q.tolist(),
        "visits": trainer.visits.tolist(),
        "env": trainer.env.get_state(),
        "agent_rng": trainer.agent_rng.bit_generator.state,
    }
    data = {"checksum": _checksum(body), "body": body}
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def load(path):
    """Read a checkpoint and rebuild the Trainer. Raises CheckpointError if anything is wrong."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        raise CheckpointError(f"checkpoint not found: {path}") from None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise CheckpointError(f"checkpoint is damaged or not a checkpoint: {path}") from None

    if not isinstance(data, dict) or not isinstance(data.get("body"), dict):
        raise CheckpointError(f"checkpoint is damaged or not a checkpoint: {path}")
    body = data["body"]
    if body.get("format_version") != FORMAT_VERSION:
        raise CheckpointError(
            f"checkpoint format version {body.get('format_version')!r} is not supported "
            f"(this program reads version {FORMAT_VERSION})")
    if data.get("checksum") != _checksum(body):
        raise CheckpointError(f"checkpoint is damaged (checksum does not match): {path}")

    try:
        trainer = Trainer(body["fee"], body["seed"], body["alpha"],
                          body["half_life"], body["epsilon"])
        q = np.array(body["q"], dtype=float)
        visits = np.array(body["visits"], dtype=float)
        if q.shape != trainer.q.shape or visits.shape != trainer.visits.shape:
            raise ValueError("table has the wrong shape")
        trainer.q = q
        trainer.visits = visits
        trainer.days_trained = int(body["days_trained"])
        trainer.env.set_state(body["env"])
        trainer.agent_rng.bit_generator.state = body["agent_rng"]
    except (KeyError, TypeError, ValueError):
        raise CheckpointError(f"checkpoint is damaged (bad contents): {path}") from None
    return trainer