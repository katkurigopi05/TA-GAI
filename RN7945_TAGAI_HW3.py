# -*- coding: utf-8 -*-
"""
Spyder script for Tasks 1-5

Sections included:
1. Scaled dot-product attention math explanation
2. Word-level Transformer generative model for: "the cat sits on the mat"
3. NADE-style website-session model and dynamic purchase-probability prediction
4. Another practical NADE use case
5. Langevin-generation experiment comparing correct, too much, and too little noise

Required packages:
pip install numpy matplotlib torch

Run this file in Spyder as a normal Python script.
"""

import math
import os
import random
from functools import lru_cache

import numpy as np
import matplotlib.pyplot as plt

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:
    raise ImportError(
        "This script needs PyTorch. Install it with: pip install torch"
    ) from exc


# Reproducibility
SEED = 7
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)


# Task 1: Why scaled dot-product attention uses 1/sqrt(d)


def task1_scaled_attention_explanation():
    print("\n" + "=" * 80)
    print("Task 1: Scaled dot-product attention explanation")
    print("=" * 80)

    explanation = r'''
In self-attention, the unnormalized attention score is usually

z_ij = q_i^T k_j.

The softmax output is

a_i = exp(z_i) / sum_j exp(z_j).

1) Why do gradients get small when the dot products are large?

The softmax Jacobian is

d a_i / d z_j = a_i (1 - a_i), if i = j
              = -a_i a_j,     if i != j.

If one logit is much larger than the others, softmax becomes saturated. For
example, if z_k is very large, then

a_k approximately 1,
a_j approximately 0 for j != k.

Therefore,

a_k(1 - a_k) approximately 0,
-a_i a_j approximately 0.

So the softmax Jacobian entries become close to zero, meaning gradients passed
back through softmax become very small.

2) Why scale by 1/sqrt(d) instead of 1/d?

Assume the query and key components are independent random variables with

E[q_r] = E[k_r] = 0,
Var(q_r) = sigma_q^2,
Var(k_r) = sigma_k^2.

The dot product is

q^T k = sum_{r=1}^d q_r k_r.

For one component,

E[q_r k_r] = E[q_r] E[k_r] = 0,

and, assuming independence,

Var(q_r k_r) = E[q_r^2 k_r^2] - 0
             = E[q_r^2] E[k_r^2]
             = sigma_q^2 sigma_k^2.

Because the sum has d independent terms,

Var(q^T k) = d sigma_q^2 sigma_k^2.

So the standard deviation of q^T k grows like sqrt(d). If d is large, the logits
entering softmax become large and softmax can saturate.

Now scale the dot product by alpha:

z = alpha q^T k.

Then

Var(z) = alpha^2 Var(q^T k)
       = alpha^2 d sigma_q^2 sigma_k^2.

To keep this variance constant as d changes, choose alpha so that

alpha^2 d = 1.

Thus,

alpha = 1 / sqrt(d).

With alpha = 1/sqrt(d),

Var((q^T k) / sqrt(d)) = sigma_q^2 sigma_k^2,

which does not grow with d.

Why not 1/d?

If alpha = 1/d, then

Var((q^T k) / d) = sigma_q^2 sigma_k^2 / d,

which goes to zero as d gets large. Then the logits become too small, attention
becomes close to uniform, and the attention mechanism loses useful contrast.

Therefore:

no scaling         -> variance grows with d   -> softmax saturation
scaling by 1/d     -> variance shrinks with d -> attention too uniform
scaling by 1/sqrt(d)-> variance stays approximately constant

In multi-head attention, d is usually the key/query dimension per head, often
written d_k.
'''
    print(explanation)


# Task 2: Word-level Transformer generative model

class TinyWordTransformer(nn.Module):
    """A tiny decoder-style language model using TransformerEncoder + causal mask.

    Although PyTorch calls the block TransformerEncoder, the causal mask makes it
    behave like a decoder-only autoregressive language model.
    """

    def __init__(self, vocab_size, d_model=32, n_heads=4, n_layers=1, max_len=20):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=64,
            dropout=0.0,
            batch_first=True,
            activation="relu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.output_layer = nn.Linear(d_model, vocab_size)
        self.max_len = max_len

    @staticmethod
    def causal_mask(seq_len, device):
        # Upper triangular entries are -inf, so position t cannot attend to future positions.
        return torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=device),
            diagonal=1,
        )

    def forward(self, token_ids):
        # token_ids shape: [batch_size, seq_len]
        batch_size, seq_len = token_ids.shape
        if seq_len > self.max_len:
            raise ValueError("Sequence length is larger than max_len.")

        positions = torch.arange(seq_len, device=token_ids.device).unsqueeze(0)
        x = self.token_embedding(token_ids) + self.position_embedding(positions)
        mask = self.causal_mask(seq_len, token_ids.device)
        h = self.transformer(x, mask=mask)
        logits = self.output_layer(h)
        return logits


def task2_word_level_transformer():
    print("\n" + "=" * 80)
    print("Task 2: Word-level Transformer generative model")
    print("=" * 80)

    # Data preprocessing
    sentence = "the cat sits on the mat"
    words = sentence.split()
    words_with_eos = words + ["<EOS>"]

    vocab = sorted(set(words_with_eos))
    stoi = {word: i for i, word in enumerate(vocab)}
    itos = {i: word for word, i in stoi.items()}

    token_ids = torch.tensor([stoi[w] for w in words_with_eos], dtype=torch.long)

    # Language modeling setup:
    # input: the cat sits on the mat
    # target: cat sits on the mat <EOS>
    x_train = token_ids[:-1].unsqueeze(0)
    y_train = token_ids[1:].unsqueeze(0)

    print("\nData preprocessing")
    print("Original sentence:", sentence)
    print("Word tokens:", words)
    print("Tokens with EOS:", words_with_eos)
    print("Vocabulary:", vocab)
    print("Input IDs:", x_train.tolist())
    print("Target IDs:", y_train.tolist())

    # Model setup
    model = TinyWordTransformer(
        vocab_size=len(vocab),
        d_model=32,
        n_heads=4,
        n_layers=1,
        max_len=20,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)

    print("\nModel setup")
    print(model)

    # Model training
    print("\nModel training")
    model.train()
    num_epochs = 300
    for epoch in range(1, num_epochs + 1):
        optimizer.zero_grad()
        logits = model(x_train) # [batch, seq_len, vocab_size]
        loss = F.cross_entropy(logits.reshape(-1, len(vocab)), y_train.reshape(-1))
        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % 50 == 0:
            print(f"Epoch {epoch:4d} | loss = {loss.item():.6f}")

    # Text generation using start string "the cat"
    def generate(start_string, max_new_words=10):
        model.eval()
        generated_words = start_string.split()
        generated_ids = []
        for w in generated_words:
            if w not in stoi:
                raise ValueError(f"Unknown word in start string: {w}")
            generated_ids.append(stoi[w])

        with torch.no_grad():
            for _ in range(max_new_words):
                x = torch.tensor([generated_ids], dtype=torch.long)
                logits = model(x)
                next_id = int(torch.argmax(logits[0, -1]).item())
                next_word = itos[next_id]

                if next_word == "<EOS>":
                    break

                generated_words.append(next_word)
                generated_ids.append(next_id)

        return " ".join(generated_words)

    start_string = "the cat"
    generated_text = generate(start_string)
    print("\nText generation")
    print("Start string:", start_string)
    print("Generated text:", generated_text)

    return model, stoi, itos


# Task 3: NADE-style model for customer website behavior

class SessionNADE(nn.Module):
    """A simple NADE-style autoregressive model for discrete action sequences.

    For a prefix x_1, ..., x_{t-1}, the model predicts P(x_t | x_<t).

    A prefix representation is built by summing token embeddings and position
    embeddings from all previously observed actions. This keeps the autoregressive
    flavor of NADE: the prediction at time t only uses actions before time t.
    """

    def __init__(self, vocab_size, max_len=12, emb_dim=24, hidden_dim=48):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, emb_dim)
        self.position_embedding = nn.Embedding(max_len, emb_dim)
        self.empty_prefix = nn.Parameter(torch.zeros(emb_dim))
        self.hidden_layer = nn.Linear(emb_dim, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, vocab_size)
        self.max_len = max_len

    def forward_one_prefix(self, prefix_ids):
        # prefix_ids is a 1D LongTensor with length t.
        t = prefix_ids.numel()
        if t == 0:
            prefix_summary = self.empty_prefix
        else:
            if t > self.max_len:
                raise ValueError("Prefix length is larger than max_len.")
            positions = torch.arange(t, device=prefix_ids.device)
            prefix_summary = (
                self.token_embedding(prefix_ids) + self.position_embedding(positions)
            ).sum(dim=0)

        hidden = torch.tanh(self.hidden_layer(prefix_summary))
        logits = self.output_layer(hidden)
        return logits


def task3_nade_purchase_prediction():
    print("\n" + "=" * 80)
    print("Task 3: NADE-style website-session model")
    print("=" * 80)

    sessions = [
        ["home", "search", "view", "cart", "purchase"],
        ["home", "view", "view", "cart", "purchase"],
        ["home", "search", "view", "view", "cart", "purchase"],
        ["home", "view", "cart", "purchase"],
        ["home", "search", "exit"],
        ["home", "view", "exit"],
        ["home", "search", "view", "exit"],
        ["home", "search", "view", "cart", "exit"],
        ["home", "view", "view", "exit"],
        ["home", "search", "view", "cart", "purchase"],
    ]

    actions = ["home", "search", "view", "cart", "purchase", "exit"]
    action_to_id = {a: i for i, a in enumerate(actions)}
    id_to_action = {i: a for a, i in action_to_id.items()}

    print("\nDataset")
    for s in sessions:
        print("  ", " -> ".join(s))

    # Build NADE training pairs: prefix -> next action
    training_pairs = []
    for session in sessions:
        for t in range(len(session)):
            prefix = session[:t]
            target = session[t]
            prefix_ids = torch.tensor([action_to_id[a] for a in prefix], dtype=torch.long)
            target_id = torch.tensor(action_to_id[target], dtype=torch.long)
            training_pairs.append((prefix_ids, target_id, prefix, target))

    print("\nExample NADE training pairs")
    for _, _, prefix, target in training_pairs[:8]:
        prefix_text = " -> ".join(prefix) if prefix else "<empty>"
        print(f"  P(next={target:8s} | prefix={prefix_text})")

    # Train the NADE-style next-action model
    model = SessionNADE(vocab_size=len(actions), max_len=12, emb_dim=24, hidden_dim=48)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)

    print("\nModel training")
    num_epochs = 800
    for epoch in range(1, num_epochs + 1):
        optimizer.zero_grad()

        losses = []
        for prefix_ids, target_id, _, _ in training_pairs:
            logits = model.forward_one_prefix(prefix_ids)
            losses.append(F.cross_entropy(logits.unsqueeze(0), target_id.unsqueeze(0)))

        loss = torch.stack(losses).mean()
        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % 100 == 0:
            print(f"Epoch {epoch:4d} | average loss = {loss.item():.6f}")

    # Use the NADE model for dynamic probability of eventual purchase
    terminal_actions = {"purchase", "exit"}

    def next_action_probabilities(prefix):
        """Return model probabilities P(next_action | prefix).

        We also apply a simple validity rule: after the first action, do not
        allow another "home" action. The remaining probabilities are
        renormalized.
        """
        model.eval()
        prefix_ids = torch.tensor([action_to_id[a] for a in prefix], dtype=torch.long)
        with torch.no_grad():
            logits = model.forward_one_prefix(prefix_ids)
            probs = torch.softmax(logits, dim=0).cpu().numpy()

        valid_mask = np.ones(len(actions), dtype=np.float64)
        if len(prefix) > 0:
            valid_mask[action_to_id["home"]] = 0.0
        if len(prefix) > 0 and prefix[-1] in terminal_actions:
            valid_mask[:] = 0.0

        probs = probs * valid_mask
        total = probs.sum()
        if total > 0:
            probs = probs / total

        return {a: float(probs[action_to_id[a]]) for a in actions}

    def eventual_purchase_probability(prefix, max_total_len=8):
        """Compute P(session eventually reaches purchase | observed prefix).

        This recursively sums over possible future actions from the autoregressive
        next-action model. A finite horizon is used because real website sessions
        are finite and the toy data has a maximum length of 6.
        """
        prefix_tuple = tuple(prefix)

        @lru_cache(maxsize=None)
        def recurse(prefix_tuple_inner):
            prefix_inner = list(prefix_tuple_inner)

            if len(prefix_inner) > 0 and prefix_inner[-1] == "purchase":
                return 1.0
            if len(prefix_inner) > 0 and prefix_inner[-1] == "exit":
                return 0.0

            probs = next_action_probabilities(prefix_inner)

            # If the horizon is reached, use immediate purchase probability as a
            # conservative approximation for the remaining tail.
            if len(prefix_inner) >= max_total_len:
                return probs["purchase"]

            total_prob = 0.0
            for next_action, p_next in probs.items():
                if p_next <= 1e-12:
                    continue
                if next_action == "purchase":
                    total_prob += p_next
                elif next_action == "exit":
                    total_prob += 0.0
                else:
                    new_prefix = tuple(prefix_inner + [next_action])
                    total_prob += p_next * recurse(new_prefix)
            return total_prob

        return recurse(prefix_tuple)

    print("\nDynamic monitoring of purchase intent")
    example_live_session = ["home", "search", "view", "cart"]
    print("Live user actions:", " -> ".join(example_live_session))
    print("\nAfter each observed action:")
    print(f"{'Observed prefix':35s} | {'P(eventual purchase)':>20s} | Decision")
    print("-" * 80)
    for t in range(1, len(example_live_session) + 1):
        prefix = example_live_session[:t]
        p_purchase = eventual_purchase_probability(prefix, max_total_len=8)
        decision = "offer small discount / reminder" if 0.45 <= p_purchase < 0.80 else "monitor"
        if p_purchase >= 0.80:
            decision = "high intent: reduce friction, do not over-discount"
        prefix_text = " -> ".join(prefix)
        print(f"{prefix_text:35s} | {p_purchase:20.3f} | {decision}")

    print("\nNext-action probabilities for final observed prefix")
    final_prefix = example_live_session
    probs = next_action_probabilities(final_prefix)
    for action, probability in probs.items():
        print(f"  P(next={action:8s} | {' -> '.join(final_prefix)}) = {probability:.3f}")

    return model, action_to_id, id_to_action, eventual_purchase_probability


# Task 4: Another practical NADE use case

def task4_another_nade_use_case():
    print("\n" + "=" * 80)
    print("Task 4: Another practical NADE use case")
    print("=" * 80)

    text = r'''
Use case: customer-support escalation prediction.

A support interaction can be represented as a sequence of discrete events:

login -> open_ticket -> chatbot -> failed_answer -> agent_chat -> refund_request

A NADE-style autoregressive model can learn

P(event_t | previous events)

and can dynamically compute probabilities such as

P(escalation | events observed so far),
P(refund_request | events observed so far),
P(churn_risk_event | events observed so far).

Why this is practically valuable:

1. It supports real-time intervention. If the probability of escalation becomes
   high after repeated failed chatbot answers, the company can immediately route
   the customer to a human agent.

2. It reduces cost. Human agents are expensive, so the company can reserve them
   for cases where the predicted escalation probability is high.

3. It improves customer experience. The model uses the whole sequence, not just
   the current event. For example, "failed_answer" after one chatbot attempt is
   different from "failed_answer" after four attempts.

4. It is interpretable at the business level because the output can be monitored
   after each new event as a probability of a future outcome.
'''
    print(text)


# Task 5: Langevin generation experiment

def simulate_langevin(c, n_samples=3000, step_size=0.02, n_steps=1500, seed=0):
    """Simulate Langevin updates for target p(x) proportional to exp(-0.5 ||x||^2).

    The score is s(x) = grad_x log p(x) = -x.

    Update:
        x_{t+1} = x_t + step_size * (-x_t)
                + c * sqrt(2 * step_size) * z_t,

    where z_t ~ N(0, I).
    """
    rng = np.random.default_rng(seed)

    # Random initialization far wider than the target distribution.
    x = rng.uniform(low=-6.0, high=6.0, size=(n_samples, 2))

    for _ in range(n_steps):
        score = -x
        noise = rng.normal(size=x.shape)
        x = x + step_size * score + c * math.sqrt(2.0 * step_size) * noise

    return x


def task5_langevin_experiment():
    print("\n" + "=" * 80)
    print("Task 5: Langevin noise experiment")
    print("=" * 80)

    n_samples = 3000
    step_size = 0.02
    n_steps = 1500

    # Case A: correct noise c = 1
    # Case B: too much noise c > 1
    # Case C: too little noise 0 < c < 1
    cases = {
        "True Gaussian N(0,I)": None,
        "A: correct noise, c=1.0": 1.0,
        "B: too much noise, c=2.0": 2.0,
        "C: too little noise, c=0.25": 0.25,
    }

    rng = np.random.default_rng(SEED)
    samples = {"True Gaussian N(0,I)": rng.normal(size=(n_samples, 2))}

    for label, c in cases.items():
        if c is not None:
            samples[label] = simulate_langevin(
                c=c,
                n_samples=n_samples,
                step_size=step_size,
                n_steps=n_steps,
                seed=SEED + int(c * 100),
            )

    print("\nEmpirical means and variances of final samples")
    print(f"{'Case':35s} | {'mean_x':>8s} {'mean_y':>8s} | {'var_x':>8s} {'var_y':>8s}")
    print("-" * 80)
    for label, x in samples.items():
        mean = x.mean(axis=0)
        var = x.var(axis=0)
        print(f"{label:35s} | {mean[0]:8.3f} {mean[1]:8.3f} | {var[0]:8.3f} {var[1]:8.3f}")

    print("\nMathematical check for the variance")
    print("For one coordinate, the update is x_next = (1 - eps) x + c sqrt(2 eps) z.")
    print("At stationarity, v = (1 - eps)^2 v + 2 c^2 eps.")
    print("Therefore v = 2 c^2 eps / (1 - (1 - eps)^2) = c^2 / (1 - eps/2).")
    print("With eps = 0.02, c=1 gives variance about 1.01, close to the true variance 1.")

    # Plot the final samples and compare them with the true Gaussian.
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharex=True, sharey=True)
    axis_limit = 6.0

    for ax, (label, x) in zip(axes, samples.items()):
        # Plot only a subset to keep the figure readable.
        plot_x = x[:1200]
        ax.scatter(plot_x[:, 0], plot_x[:, 1], s=5, alpha=0.35)
        ax.set_title(label)
        ax.set_xlim(-axis_limit, axis_limit)
        ax.set_ylim(-axis_limit, axis_limit)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.25)

    fig.suptitle("Langevin samples: correct noise vs too much vs too little noise")
    fig.tight_layout()

    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        script_dir = os.getcwd()
    output_file = os.path.join(script_dir, "langevin_comparison.png")
    fig.savefig(output_file, dpi=200)
    print(f"\nSaved plot as: {output_file}")

    print("\nObservation")
    print("Case A matches the true N(0,I) cloud because the drift -x pulls samples inward")
    print("and the noise sqrt(2 * step_size) supplies exactly the diffusion needed to keep")
    print("the stationary variance near 1.")
    print("Case B uses c=2, so the stationary variance is roughly 4 times too large;")
    print("the samples are too spread out.")
    print("Case C uses c=0.25, so the stationary variance is roughly 1/16 of the correct")
    print("variance; the drift dominates and the samples collapse too tightly near zero.")

    plt.show()


# Main: run all tasks
if __name__ == "__main__":
    task1_scaled_attention_explanation()
    task2_word_level_transformer()
    task3_nade_purchase_prediction()
    task4_another_nade_use_case()
    task5_langevin_experiment()
