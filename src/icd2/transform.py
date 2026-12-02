"""Logit transforms used by the scoring pipeline."""

import numpy as np
import torch
import zlib
from icd2.mmlu import CHOICES, format_messages

def temperature(tau):
    if tau == 1.0:
        return None

    return lambda logits, input_ids, n_prompt: logits.float() / tau

def candidate_token_ids(tokenizer, item):
    """Return answer-letter token IDs using the scorer's chat template."""
    base = format_messages(item)[:2]
    ids = []
    for letter in CHOICES:
        msgs = base + [{"role": "assistant", "content": letter}]
        pids = tokenizer.apply_chat_template(msgs[:2], tokenize=True, add_generation_prompt=True, return_dict=False)
        fids = tokenizer.apply_chat_template(msgs, tokenize=True, return_dict=False)
        # The answer letter is the first token after the prompt; ignore the final EOT.
        assert fids[:len(pids)] == pids, f"prompt not a prefix for letter {letter!r}"
        ids.append(fids[len(pids)])
    return ids


class LogitTransform:
    """Replace token probabilities while preserving the predicted answer."""
    def __init__(self, t_pool, candidate_ids, seed):
        self.t_pool = np.asarray(t_pool, dtype=np.float64)
        self.candidate_ids = candidate_ids
        self.seed = seed
        self.margin = 5.0
        self.rng = np.random.default_rng(seed)


    def __call__(self, logits, input_ids, n_prompt):
        answer_pos = n_prompt - 1

        # Reuse one draw across the four answer-option passes for this prompt.
        t_star = self._draw(input_ids, n_prompt)

        if logits.ndim == 1:
            return self._answer_row(logits, t_star)

        if logits.ndim == 2:
            # Keep fp32 so bf16 rounding cannot change the winning answer option.
            out = logits.float().clone()
            out[answer_pos] = self._answer_row(out[answer_pos], t_star)
            return out

        # MIA path: transform each token row, then replace the answer row.
        L = logits[0]
        seq = L.shape[0]
        n = seq - 1                      # positions 0..seq-2 predict tokens 1..seq-1
        Lp = L[:n].float()
        p = torch.softmax(Lp, dim=-1)
        targets = input_ids[0, 1:seq]    # [n]

        # Draw one nonmember target log-probability per position.
        t_vec = torch.tensor(self.rng.choice(self.t_pool, size=n),
                             device=Lp.device, dtype=Lp.dtype)

        a = torch.exp(t_vec).clamp(max=1.0 - 1e-6)                # target prob [n]
        # Original probability assigned to each observed token.
        p_tgt = p.gather(1, targets.view(-1, 1)).squeeze(1)

        # Rescale other tokens so each row remains normalized.
        scale = ((1.0 - a) / (1.0 - p_tgt).clamp_min(1e-9)).unsqueeze(1)  # [n,1]
        q = p * scale
        q.scatter_(1, targets.view(-1, 1), a.unsqueeze(1))
        newlog = torch.log(q.clamp_min(1e-30))                    # log q; softmax(log q)=q

        if 0 <= answer_pos < n:
            newlog[answer_pos] = self._answer_row(Lp[answer_pos], t_star)

        # Keep fp32 to preserve the transformed probabilities during normalization.
        out = L.float().clone()
        out[:n] = newlog
        return out.unsqueeze(0)


    def _winner(self, row):
        cand = self.candidate_ids
        return cand[int(torch.argmax(torch.stack([row[c] for c in cand])))]

    # Transform the model's predicted option without using the gold answer.
    def _answer_row(self, row, t_star):
        winner = self._winner(row)
        row = self._transplant_row(row, winner, t_star)
        return self._reseat(row, winner)

    def _reseat(self, row, winner):
        """Keep the predicted option strictly above the other candidates."""
        wv = row[winner].item()
        for c in self.candidate_ids:
            if c != winner and row[c].item() >= wv:
                row[c] = wv - self.margin
        return row

    # Set the selected token to a sampled nonmember probability.
    def _transplant_row(self, row, target_id, t_star):
        p = torch.softmax(row.float(), dim=-1)
        a = min(float(np.exp(t_star)), 1.0 - 1e-6)
        scale = (1.0 - a) / max(1.0 - p[target_id].item(), 1e-9)
        q = p * scale
        q[target_id] = a
        return torch.log(q.clamp_min(1e-30))

    # Select a deterministic target value shared by all options for this prompt.
    def _draw(self, input_ids, n_prompt):
        key = zlib.crc32(np.asarray(input_ids[0, :n_prompt].cpu(), dtype=np.int64).tobytes())
        idx = np.random.default_rng([self.seed, key]).integers(len(self.t_pool))
        return float(self.t_pool[idx])
