"""Obtain AFS from its authors and prepare the local TensorFlow 2 dependency."""

import argparse
from pathlib import Path
import re
from urllib.request import urlopen


UPSTREAM_COMMIT = "6e16db77f5ac2c5ad9fe031b2b5b11624236c54c"
UPSTREAM_URL = "https://github.com/upup123/AAAI-2019-AFS"
SOURCE_URL = f"https://raw.githubusercontent.com/upup123/AAAI-2019-AFS/{UPSTREAM_COMMIT}"
DEFAULT_DESTINATION = (
    Path(__file__).resolve().parents[1] / "compare_model/AAAI-2019-AFS-master"
)


def prepare_model(source):
    """Apply the TensorFlow changes used by the benchmark's AFS implementation."""
    replacements = {
        "tf.app.flags": "tf.compat.v1.app.flags",
        "tf.placeholder": "tf.compat.v1.placeholder",
        "tf.add_to_collection": "tf.compat.v1.add_to_collection",
        "tf.variable_scope": "tf.compat.v1.variable_scope",
        "tf.truncated_normal": "tf.random.truncated_normal",
        "tf.train.": "tf.compat.v1.train.",
        "tf.trainable_variables(scope='test_model_{}'.format(index))": (
            "tf.compat.v1.get_collection(tf.compat.v1.GraphKeys.TRAINABLE_VARIABLES, "
            "scope='test_model_{}'.format(index))"
        ),
        "tf.trainable_variables()": "tf.compat.v1.trainable_variables()",
        "tf.contrib.layers.l2_regularizer": "tf.keras.regularizers.l2",
        "tf.get_collection": "tf.compat.v1.get_collection",
        "tf.GraphKeys": "tf.compat.v1.GraphKeys",
        "tf.no_op": "tf.compat.v1.no_op",
        "global_step = tf.Variable(0, trainable=False)": (
            "global_step = tf.Variable(0, trainable=False, dtype=tf.int32)"
        ),
        "var_list=[vars_A, vars_L,vars_R]": "var_list=vars_A + vars_L + vars_R",
        "var_list=[vars_m, vars_l]": "var_list=vars_m + vars_l",
        "with tf.Session() as sess:": (
            "with tf.compat.v1.Session(config=session_config) as sess:"
        ),
        "tf.global_variables_initializer().run()": (
            "sess.run(tf.compat.v1.global_variables_initializer())"
        ),
    }
    for old, new in replacements.items():
        if old not in source:
            raise ValueError(f"Expected upstream TensorFlow expression not found: {old}")
        source = source.replace(old, new)
    source, count = re.subn(
        r"def test\(([^\n]*)\):",
        r"def test(\1, session_config=None):",
        source,
    )
    if count != 1:
        raise ValueError("Expected one upstream AFS test function")
    return source


def prepare_utils(source):
    """Keep the batch iterator without the unused matplotlib example helper."""
    source = source.replace("import matplotlib.pyplot as plt\n", "")
    source = source.replace("from matplotlib.ticker import MultipleLocator,FixedLocator\n", "")
    return source.split("def show_result(", 1)[0].rstrip() + "\n"


def prepare(destination):
    """Download missing files; preserve every existing local AFS installation."""
    paths = [destination / name for name in ("model.py", "utils.py")]
    if all(path.is_file() for path in paths):
        print(f"Existing AFS files preserved: {destination}")
        return
    if any(path.exists() for path in paths):
        raise FileExistsError(
            f"Incomplete AFS installation preserved at {destination}. "
            "Use --destination with a new directory to prepare a complete copy."
        )

    prepared = {}
    for name, transform in (("model.py", prepare_model), ("utils.py", prepare_utils)):
        with urlopen(f"{SOURCE_URL}/{name}", timeout=60) as response:
            source = response.read().decode("utf-8-sig")
        prepared[name] = transform(source.replace("\r\n", "\n"))
        compile(prepared[name], name, "exec")

    destination.mkdir(parents=True, exist_ok=True)
    for name, source in prepared.items():
        with (destination / name).open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(source)
    print(f"AFS source: {UPSTREAM_URL}, commit {UPSTREAM_COMMIT}")
    print(f"Prepared TensorFlow-compatible AFS files: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--destination", type=Path, default=DEFAULT_DESTINATION,
        help="Local AFS directory (default: compare_model/AAAI-2019-AFS-master)",
    )
    args = parser.parse_args()
    prepare(args.destination.resolve())


if __name__ == "__main__":
    main()
