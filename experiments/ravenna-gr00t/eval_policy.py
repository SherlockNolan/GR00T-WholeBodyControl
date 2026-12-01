"""Serve one checkpoint to independent Ravenna environments on the same GPU."""

import random
from contextlib import contextmanager

import numpy as np
import torch

from g1_reference_spatial.serve import Policy, main


@contextmanager
def episode_rng():
    # PolicyServer handles requests serially. Preserve the process RNGs while
    # this request advances only the requesting environment's random stream.
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        try:
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def rng_state():
    return random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state()


class EvaluationPolicy(Policy):
    def __init__(self, checkpoint):
        self.sessions = {}
        super().__init__(checkpoint)

    def reset(self, options=None):
        session = (options or {}).get("evaluation_session")
        if session is None:
            return super().reset(options)
        with episode_rng():
            result = super().reset(options)
            self.sessions[session] = rng_state()
        return result

    def get_action(self, observation, options=None):
        session = observation["evaluation_session"]
        python_state, numpy_state, cpu_state, cuda_state = self.sessions[session]
        with episode_rng():
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_rng_state(cpu_state)
            torch.cuda.set_rng_state(cuda_state)
            # The common policy reconstructs history and the committed chunk
            # from the request. The environment keeps both across its steps.
            result = super().get_action(observation, options)
            self.sessions[session] = rng_state()
        return result


if __name__ == "__main__":
    main(EvaluationPolicy)
