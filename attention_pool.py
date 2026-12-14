# attention layer that turns the windows of one clip into one verdict
# used by notebook 15 (training) and app.py (inference), so both build the same model
import keras
import numpy as np
from keras import ops

EMB = 512   # run 4 window embedding size (global average pooling output)


@keras.saving.register_keras_serializable(package="voxshield")
class AttentionStatsPool(keras.layers.Layer):
    # learns a weight per window (attention, Ilse et al. 2018), then returns the weighted mean and
    # weighted std of the window embeddings (attentive statistics, Okabe et al. 2018)
    def __init__(self, hidden=128, **kwargs):
        super().__init__(**kwargs)
        self.hidden = hidden
        self.proj = keras.layers.Dense(hidden, activation="tanh", name="attn_proj")
        self.score = keras.layers.Dense(1, name="attn_score")

    def call(self, x, mask):
        # x: (batch, windows, 512), mask: (batch, windows), 1 = real window, 0 = padding
        a = ops.squeeze(self.score(self.proj(x)), axis=-1)
        a = ops.where(mask > 0, a, ops.full_like(a, -1e9))     # padding gets no weight
        w = ops.softmax(a, axis=-1)
        mean = ops.sum(w[..., None] * x, axis=1)
        var = ops.sum(w[..., None] * ops.square(x - mean[:, None, :]), axis=1)
        std = ops.sqrt(var + 1e-6)
        return ops.concatenate([mean, std], axis=-1), w

    def get_config(self):
        return {**super().get_config(), "hidden": self.hidden}


def build_attention_model(hidden=128, dropout=0.3, run4_kernel=None, run4_bias=None):
    # inputs: window embeddings + mask; outputs: clip logit and the weight of every window
    x = keras.Input((None, EMB), name="windows")
    m = keras.Input((None,), name="mask")
    pooled, weights = AttentionStatsPool(hidden, name="attn_pool")(x, m)
    h = keras.layers.Dropout(dropout, name="drop")(pooled)
    out = keras.layers.Dense(1, name="clip_logit")
    logit = out(h)
    if run4_kernel is not None:
        # start from run 4's own dense layer on the weighted mean, std part at zero,
        # so training starts close to "average the windows and ask run 4"
        k = np.zeros((2 * EMB, 1), dtype="float32")
        k[:EMB] = run4_kernel
        out.set_weights([k, np.asarray(run4_bias, dtype="float32").reshape(1)])
    return keras.Model([x, m], [logit, weights], name="voxshield_attention")
