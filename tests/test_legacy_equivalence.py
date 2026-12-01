"""The PyTorch models must reproduce the original Keras models on the published checkpoints."""
import numpy as np
import pytest
import torch
from conftest import TF_CKPT

from kegan.legacy import PUBLISHED, load_from_tf_checkpoint
from kegan.models import make_input

pytestmark = pytest.mark.legacy


def _keras_models():
    import tf_keras as keras
    from tf_keras import layers

    g = keras.Sequential([
        layers.Dense(6144, use_bias=False, input_shape=(432,)), layers.BatchNormalization(), layers.LeakyReLU(),
        layers.Reshape((12, 2, 256)),
        layers.Conv2DTranspose(128, (16, 4), strides=(2, 2), padding="same", use_bias=False), layers.BatchNormalization(), layers.LeakyReLU(),
        layers.Conv2DTranspose(64, (16, 4), strides=(3, 3), padding="same", use_bias=False), layers.BatchNormalization(), layers.LeakyReLU(),
        layers.Conv2DTranspose(64, (16, 4), strides=(3, 3), padding="same", use_bias=False), layers.BatchNormalization(), layers.LeakyReLU(),
        layers.Conv2DTranspose(1, (16, 4), strides=(2, 1), padding="same", use_bias=False, activation="tanh")])
    d = keras.Sequential([
        layers.Conv2D(64, 5, strides=2, padding="same", input_shape=[432, 36, 1]), layers.LeakyReLU(), layers.Dropout(0.2),
        layers.Conv2D(128, 5, strides=2, padding="same"), layers.LeakyReLU(), layers.Dropout(0.2),
        layers.Conv2D(128, 5, strides=3, padding="same"), layers.LeakyReLU(), layers.Dropout(0.2),
        layers.Flatten(), layers.Dense(1), layers.Activation("sigmoid")])
    return g, d


@pytest.mark.parametrize("name", ["pcc", "tof"])
def test_torch_port_matches_keras(name):
    pytest.importorskip("tf_keras")
    import tensorflow as tf

    prefix = f"{TF_CKPT}/{PUBLISHED[name]}"
    kg, kd = _keras_models()
    st = tf.train.Checkpoint(generator=kg, discriminator=kd).restore(prefix)
    st.expect_partial(); st.assert_existing_objects_matched()
    tg, td = load_from_tf_checkpoint(prefix)

    rng = np.random.default_rng(0)
    z = rng.standard_normal((6, 432)).astype(np.float32)
    z[:, -36:] = rng.uniform(100, 300, (6, 36)) if name == "tof" else rng.uniform(0, 0.02, (6, 36))
    xk = kg(z, training=False).numpy()[..., 0]
    with torch.no_grad():
        xt = tg(make_input(z, None)).numpy()
    assert np.abs(xk - xt).max() < 1e-4, np.abs(xk - xt).max()

    pk = kd(xk[..., None], training=False).numpy()
    with torch.no_grad():
        pt = td(torch.as_tensor(xk)).numpy()
    assert np.abs(pk - pt).max() < 1e-5
