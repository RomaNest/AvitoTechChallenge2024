from typing import NamedTuple
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import haiku as hk
import optax
import numpy as np
from scipy.special import expit

class DeepFM(hk.Module):
    def __init__(self,
                 cat_input_length,
                 cont_input_length,
                 cont_input_type,
                 num_fields_fm,
                 vocab_size_linear,
                 vocab_size_fm,
                 embedding_size,
                 hid_units,
                 hid_dropout,
                 lin_dropout,
                 embed_dropout,
                 init_scale=0.1):
        super(DeepFM, self).__init__(name='deepfm')
        self.cat_input_length = cat_input_length
        self.cont_input_length = cont_input_length
        self.cont_input_type = cont_input_type
        self.num_fields_fm = num_fields_fm
        self.vocab_size_linear = vocab_size_linear
        self.vocab_size_fm = vocab_size_fm
        self.embedding_size = embedding_size
        self.hid_units = hid_units
        self.hid_dropout = hid_dropout
        self.lin_dropout = lin_dropout
        self.embed_dropout = embed_dropout
        self.init_scale = init_scale
        self.mlp = hk.nets.MLP(self.hid_units + [1], activate_final=False, name='mlp')

    def __call__(self, x_cat, x_cont, is_training=True):

        # Linear part

        cont_linear_input_idx = [k for k, v in self.cont_input_type.items() if v == 'linear']

        w = hk.get_parameter('w', shape=[self.vocab_size_linear + len(cont_linear_input_idx)],
                             dtype='float64', init=jnp.zeros)
        b = hk.get_parameter('b', shape=[1], dtype='float64', init=jnp.zeros)

        w_input = w[x_cat]

        if x_cont is not None and len(cont_linear_input_idx) > 0:
            w_input = jnp.concatenate(
                [w_input, w[self.vocab_size_linear:] * x_cont[:, cont_linear_input_idx]], axis=1)

        if is_training and self.lin_dropout > 0:
            w_input = hk.dropout(rng=hk.next_rng_key(), rate=self.lin_dropout, x=w_input)

        logits = jnp.sum(w_input, axis=1) + b

        # FM part
        v_init_0 = hk.initializers.RandomUniform(0, 1)

        def v_init(shape, dtype):
            return v_init_0(shape, dtype) * (1 / jnp.sqrt(self.embedding_size) * self.init_scale)

        v = hk.get_parameter("v", [self.vocab_size_fm, self.embedding_size], dtype='float64', init=v_init)

        ex = v[x_cat[:, :self.num_fields_fm]]
        square_of_sum = jnp.square(jnp.sum(ex, axis=1))
        sum_of_square = jnp.sum(jnp.square(ex), axis=1)
        logits += 0.5 * jnp.sum(square_of_sum - sum_of_square, axis=1)

        # MLP part

        cont_mlp_input_idx = [k for k, v in self.cont_input_type.items() if v == 'mlp']

        # concatenate embeddings
        em = []
        for i in range(self.num_fields_fm):
            em.append(ex[:, i, :])
        em = jnp.concatenate(em, axis=1)

        if is_training and self.embed_dropout > 0:
            em = hk.dropout(rng=hk.next_rng_key(), rate=self.embed_dropout, x=em)

        if x_cont is not None and len(cont_mlp_input_idx) > 0:
            em = jnp.concatenate([em, x_cont[:, cont_mlp_input_idx]], axis=1)

        if is_training and self.hid_dropout > 0:
            mlp_out = self.mlp(em, dropout_rate=self.hid_dropout, rng=hk.next_rng_key())
        else:
            mlp_out = self.mlp(em)

        logits += jnp.sum(mlp_out, axis=1)

        return logits


class TrainingState(NamedTuple):
    params: hk.Params  # Current network parameters.
    opt_state: optax.OptState  # Optimiser state (e.g. gradient moments).
    rng_key: jax.Array  # RNG used for e.g. dropout. Split on each update step.
    step: jax.Array  # Tracks the number of training steps.


class DeepFMModel:
    def __init__(self, field_dims, categorical_features, continuous_features, config):
        self.field_dims = field_dims
        self.categorical_features = categorical_features
        self.continuous_features = continuous_features
        self.config = config
        self.state = None
        self.forward_pass = None
        self.optimizer = None
        self.cont_input_type = {}

    def initialize(self, embedding_size, hid_units, hid_dropout, lin_dropout, embed_dropout, learning_rate, seed=42):
        @hk.transform
        def forward_pass(x_cat, x_cont, is_training=True):
            return DeepFM(
                cat_input_length=len(self.categorical_features),
                cont_input_length=0, #len(self.continuous_features),
                cont_input_type=self.cont_input_type,
                num_fields_fm=len(self.categorical_features),
                vocab_size_linear=np.sum(self.field_dims),
                vocab_size_fm=np.sum(self.field_dims[:len(self.categorical_features)]),
                embedding_size=embedding_size,
                hid_units=hid_units,
                hid_dropout=hid_dropout,
                lin_dropout=lin_dropout,
                embed_dropout=embed_dropout,
            )(x_cat, x_cont, is_training)

        self.forward_pass = forward_pass
        self.optimizer = optax.adam(learning_rate)
        self.rng = jax.random.PRNGKey(seed=seed)

    def init_state(self, x_cat, x_cont):
        rng, init_rng = jax.random.split(self.rng)
        initial_params = self.forward_pass.init(init_rng, x_cat, x_cont)
        initial_opt_state = self.optimizer.init(initial_params)
        self.state = TrainingState(
            params=initial_params,
            opt_state=initial_opt_state,
            rng_key=rng,
            step=jnp.array(0),
        )

    def train(self, x_cat, x_cont, y, batch_size, epochs, log_interval):
        @jax.jit
        def loss_fn(params, rng, x_cat, x_cont, y):
            logits = self.forward_pass.apply(params, rng, x_cat, x_cont)
            return jnp.mean(jnp.log1p(jnp.exp(-y * logits)))

        @jax.jit
        def update(state, x_cat, x_cont, y):
            rng, net_rng = jax.random.split(state.rng_key)
            loss, gradients = jax.value_and_grad(loss_fn)(
                state.params, net_rng, x_cat, x_cont, y)
            updates, new_opt_state = self.optimizer.update(gradients, state.opt_state)
            new_params = optax.apply_updates(state.params, updates)

            new_state = TrainingState(
                params=new_params,
                opt_state=new_opt_state,
                rng_key=rng,
                step=state.step + 1,
            )

            metrics = {'step': state.step, 'loss': loss}
            return new_state, metrics

        def batch_loader(x_cat, x_cont, y, batch_size, shuffle=True):
            idx = np.arange(x_cat.shape[0])
            if shuffle:
                np.random.shuffle(idx)
            for i in range(0, x_cat.shape[0], batch_size):
                yield (
                    x_cat[idx[i:i + batch_size]],
                    x_cont[idx[i:i + batch_size]] if x_cont is not None else None,
                    y[idx[i:i + batch_size]],
                )

        for epoch in range(epochs):
            print(f"Epoch {epoch + 1}/{epochs}")
            for batch_idx, (x_batch_cat, x_batch_cont, y_batch) in enumerate(
                batch_loader(x_cat, x_cont, y, batch_size=batch_size)
            ):
                self.state, metrics = update(self.state, x_batch_cat, x_batch_cont, y_batch)
                if batch_idx % log_interval == 0:
                    print(f"Batch {batch_idx}: Loss = {metrics['loss']}")

    def predict_proba(self, x_cat, x_cont):
        rng, net_rng = jax.random.split(self.state.rng_key)
        logits = self.forward_pass.apply(self.state.params, net_rng, x_cat, x_cont, False)
        return expit(logits)
