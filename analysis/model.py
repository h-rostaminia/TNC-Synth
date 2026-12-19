"""Independent forward pass for the exact archived CPU seed-42 checkpoint.

The original PyTorch producer is in app/tnc_residual_gru_predictor.py.
Only the 13 known little-endian float arrays are read from this specific
checkpoint. There is no object deserialization. Python arithmetic can
change the last decimal places. The verification target is the selected set.
"""
from functools import lru_cache
import hashlib
from io import BytesIO
from math import exp, log, tanh
from struct import unpack
from zipfile import ZipFile

from .inputs import SHA256


def linear(weights, bias, x):
    width = len(x)
    return [b + sum(a * v for a, v in zip(weights[i*width:(i+1)*width], x, strict=True))
            for i, b in enumerate(bias)]


def sigmoid(value):
    return 1.0 / (1.0 + exp(-value))


def predictor(checkpoint, train):
    if hashlib.sha256(checkpoint).hexdigest() != SHA256["results/residual_gru/model.pt"]:
        raise ValueError("This reader supports only the archived seed-42 model.")
    sizes = [11*64, 288*64, 288*96, 288, 288, 6*16, 5*16,
             96*128, 96, 48*96, 48, 48, 1]
    with ZipFile(BytesIO(checkpoint)) as archive:
        weights = [unpack(f"<{n}f", archive.read(f"model/data/{i}"))
                   for i, n in enumerate(sizes)]
    tokens, wi, wh, bi, bh, caps, steps, *head = weights
    # Match the sorted vocabulary in the original training code.
    vocab = sorted({t for row in train for t in row["trajectory"]})
    services = sorted({r["candidate_capability"] for r in train})
    token_id = {t: i for i, t in enumerate(vocab, 2)}
    cap_id = {s: i for i, s in enumerate(services, 1)}

    @lru_cache(maxsize=256)
    def encode(history):
        if not history:
            return [0.0] * 96
        previous = encode(history[:-1])
        start = 64 * token_id.get(history[-1], 1)
        a = linear(wi, bi, tokens[start:start+64])
        b = linear(wh, bh, previous)
        state = []
        for i, value in enumerate(previous):
            reset = sigmoid(a[i] + b[i])
            update = sigmoid(a[i+96] + b[i+96])
            proposed = tanh(a[i+192] + reset * b[i+192])
            state.append(proposed + update * (value - proposed))
        return state

    def score(history, step, cap, prior):
        offset = cap_id[cap] * 16
        x = encode(history) + list(caps[offset:offset+16]) + list(steps[step*16:step*16+16])
        for i in (0, 2, 4):
            x = linear(head[i], head[i+1], x)
            if i != 4:
                x = [max(0.0, v) for v in x]
        p = min(1 - 1e-5, max(1e-5, prior))
        return sigmoid(log(p / (1-p)) + x[0])

    return score
