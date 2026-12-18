"""
Once a model is learned, use this to play it.
"""

from flat_game import carmunk
import numpy as np
import argparse
from pathlib import Path
from nn import neural_net

NUM_SENSORS = 3


def play(model):

    car_distance = 0
    game_state = carmunk.GameState()

    # initial.
    _, state = game_state.frame_step((2))

    # move.
    while True:
        car_distance += 1

        # choose action.
        action = (np.argmax(model(state, training=False).numpy()))

        # take action.
        _, state = game_state.frame_step(action)

       
        if car_distance % 1000 == 0:
            print("Current distance: %d frames." % car_distance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    candidates = list((root / 'saved-models').glob('128-128-64-50000-*.h5'))
    if args.weights is not None:
        saved_model = args.weights
    elif candidates:
        def steps(p):
            return int(p.name.split('-')[-1].split('.')[0])
        saved_model = max(candidates, key=steps)
    else:
        parser.exit(1, "No trained simulator checkpoint found. Run python learning.py first, or supply --weights PATH. The Saver/model.ckpt is a separate steering CNN.\n")
    if not saved_model.is_file():
        parser.exit(1, f"Checkpoint not found: {saved_model}\n")
    print("Loading:", saved_model)
    model = neural_net(NUM_SENSORS, [128, 128], str(saved_model))
    play(model)
