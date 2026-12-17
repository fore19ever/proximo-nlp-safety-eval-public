"""PyTorch BiLSTM-CRF sequence tagger for structured entity extraction (BIO scheme).

Automatically detects CUDA if available in your `pytorch` environment and falls back
cleanly to CPU.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn


class BiLSTMCRF(nn.Module):
    """Minimal, exact PyTorch BiLSTM-CRF sequence labeling module."""

    def __init__(
        self,
        vocab_size: int,
        tag_to_ix: Dict[str, int],
        embedding_dim: int = 32,
        hidden_dim: int = 32,
    ) -> None:
        super().__init__()
        self.tag_to_ix = dict(tag_to_ix)
        self.ix_to_tag = {v: k for k, v in tag_to_ix.items()}
        self.tagset_size = len(tag_to_ix)
        self.start_id = self.tagset_size
        self.stop_id = self.tagset_size + 1
        num_states = self.tagset_size + 2

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim // 2,
            num_layers=1,
            bidirectional=True,
            batch_first=True,
        )
        self.hidden2tag = nn.Linear(hidden_dim, self.tagset_size)

        self.transitions = nn.Parameter(torch.randn(num_states, num_states) * 0.1)
        with torch.no_grad():
            self.transitions[self.start_id, :] = -10000.0
            self.transitions[:, self.stop_id] = -10000.0

    def _emissions(self, sentence_ids: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(sentence_ids.unsqueeze(0))
        lstm_out, _ = self.lstm(emb)
        return self.hidden2tag(lstm_out).squeeze(0)

    def _forward_alg(self, feats: torch.Tensor) -> torch.Tensor:
        alphas = self.transitions[: self.tagset_size, self.start_id] + feats[0]
        for t in range(1, feats.size(0)):
            emit_score = feats[t].unsqueeze(1)
            trans_score = self.transitions[: self.tagset_size, : self.tagset_size]
            alphas = torch.logsumexp(alphas.unsqueeze(0) + trans_score + emit_score, dim=1)
        terminal = alphas + self.transitions[self.stop_id, : self.tagset_size]
        return torch.logsumexp(terminal, dim=0)

    def _score_sentence(self, feats: torch.Tensor, tags: torch.Tensor) -> torch.Tensor:
        score = self.transitions[tags[0], self.start_id] + feats[0, tags[0]]
        for t in range(1, feats.size(0)):
            score = score + self.transitions[tags[t], tags[t - 1]] + feats[t, tags[t]]
        return score + self.transitions[self.stop_id, tags[-1]]

    def neg_log_likelihood(self, sentence_ids: torch.Tensor, tags: torch.Tensor) -> torch.Tensor:
        feats = self._emissions(sentence_ids)
        return self._forward_alg(feats) - self._score_sentence(feats, tags)

    def decode(self, sentence_ids: torch.Tensor) -> Tuple[float, List[int]]:
        with torch.no_grad():
            feats = self._emissions(sentence_ids)
            backpointers: List[List[int]] = []
            vvars = self.transitions[: self.tagset_size, self.start_id] + feats[0]
            for t in range(1, feats.size(0)):
                trans = self.transitions[: self.tagset_size, : self.tagset_size]
                next_scores = vvars.unsqueeze(0) + trans
                best_prev = torch.argmax(next_scores, dim=1)
                vvars = next_scores[torch.arange(self.tagset_size, device=feats.device), best_prev] + feats[t]
                backpointers.append(best_prev.tolist())
            terminal = vvars + self.transitions[self.stop_id, : self.tagset_size]
            best_tag = int(torch.argmax(terminal).item())
            best_score = float(terminal[best_tag].item())
            path = [best_tag]
            for bp in reversed(backpointers):
                best_tag = bp[best_tag]
                path.append(best_tag)
            path.reverse()
            return best_score, path


def run_synthetic_tagger_demo(epochs: int = 35, seed: int = 42) -> Dict[str, object]:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = [
        (["3700", "ohara", "st", "pittsburgh", "pa", "15261"], ["B-NUM", "B-ST", "I-ST", "B-CITY", "B-STATE", "B-ZIP"]),
        (["120", "forbes", "ave", "pittsburgh", "pa", "15213"], ["B-NUM", "B-ST", "I-ST", "B-CITY", "B-STATE", "B-ZIP"]),
        (["200", "craig", "st", "pittsburgh", "pa", "15260"], ["B-NUM", "B-ST", "I-ST", "B-CITY", "B-STATE", "B-ZIP"]),
        (["450", "main", "blvd", "boston", "ma", "02115"], ["B-NUM", "B-ST", "I-ST", "B-CITY", "B-STATE", "B-ZIP"]),
        (["88", "park", "rd", "seattle", "wa", "98109"], ["B-NUM", "B-ST", "I-ST", "B-CITY", "B-STATE", "B-ZIP"]),
    ]
    word_to_ix = {"<PAD>": 0, "<UNK>": 1}
    tag_to_ix = {"B-NUM": 0, "B-ST": 1, "I-ST": 2, "B-CITY": 3, "B-STATE": 4, "B-ZIP": 5}
    for words, _ in data:
        for w in words:
            if w not in word_to_ix:
                word_to_ix[w] = len(word_to_ix)

    model = BiLSTMCRF(len(word_to_ix), tag_to_ix, embedding_dim=24, hidden_dim=24).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

    initial_loss = None
    final_loss = None
    for epoch in range(epochs):
        epoch_loss = 0.0
        for words, tags in data:
            model.zero_grad()
            s_t = torch.tensor([word_to_ix.get(w, 1) for w in words], dtype=torch.long, device=device)
            y_t = torch.tensor([tag_to_ix[t] for t in tags], dtype=torch.long, device=device)
            loss = model.neg_log_likelihood(s_t, y_t)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
        if epoch == 0:
            initial_loss = round(epoch_loss / len(data), 4)
        final_loss = round(epoch_loss / len(data), 4)

    test_tokens = ["3700", "ohara", "st", "pittsburgh", "pa", "15261"]
    test_ids = torch.tensor([word_to_ix.get(w, 1) for w in test_tokens], dtype=torch.long, device=device)
    score, pred_ids = model.decode(test_ids)
    pred_tags = [model.ix_to_tag[i] for i in pred_ids]
    gold_tags = data[0][1]
    return {
        "device": str(device),
        "epochs": epochs,
        "initial_avg_nll": initial_loss,
        "final_avg_nll": final_loss,
        "sample_tokens": test_tokens,
        "predicted_tags": pred_tags,
        "gold_tags": gold_tags,
        "exact_match": pred_tags == gold_tags,
        "viterbi_score": round(score, 4),
    }
