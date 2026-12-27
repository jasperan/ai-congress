"""
Voting Engine - counts weighted votes over model answers.
"""
import logging
import time
from typing import Dict, List, Optional, Sequence, Tuple

from .ballot import contradicts, decision_key, extract_decision, group_decisions

logger = logging.getLogger(__name__)

# Similarity needed before two answers without a readable ballot are pooled.
# The lexical fallback needs a much lower bar than embeddings to pool anything.
_EMBEDDING_THRESHOLD = 0.72
_LEXICAL_THRESHOLD = 0.35


class VotingEngine:
    """Ensemble voting algorithms for LLM swarm decisions"""

    MAX_HISTORY = 1000

    def __init__(self, semantic_grouping: bool = True):
        """
        Args:
            semantic_grouping: When True (default), answers are pooled by the
                decision they reach, and answers without a readable decision by
                similarity. When False, only identical text pools.
        """
        self.semantic_grouping = semantic_grouping
        self.voting_history = []

    def group(self, responses: Sequence[str]) -> List[List[int]]:
        """Partition answers into voting blocs, as lists of indexes.

        Decisions are compared, not prose. Only when an answer states no
        decision does similarity decide, and then never across a contradiction.
        """
        if not self.semantic_grouping:
            blocs: Dict[str, List[int]] = {}
            for i, text in enumerate(responses):
                blocs.setdefault((text or "").strip().lower(), []).append(i)
            return list(blocs.values())

        decisions = [extract_decision(r) for r in responses]
        groups = group_decisions(decisions)
        merged: List[List[int]] = []
        for group in groups:
            home = next((g for g in merged if self._paraphrase(responses, decisions, g[0], group[0])), None)
            if home is None:
                merged.append(list(group))
            else:
                home.extend(group)
        return merged

    @staticmethod
    def _paraphrase(responses, decisions, i: int, j: int) -> bool:
        if decisions[i] is not None and decisions[j] is not None:
            return False  # both voted, and group_decisions kept them apart
        a, b = (responses[i] or "").strip(), (responses[j] or "").strip()
        if not a or not b:
            return a == b
        if a.lower() == b.lower():
            return True
        if contradicts(a, b):
            return False
        from ..utils.semantic import embedding_available, text_similarity

        threshold = _EMBEDDING_THRESHOLD if embedding_available() else _LEXICAL_THRESHOLD
        return text_similarity(a, b) >= threshold

    def weighted_majority_vote(
        self,
        responses: List[str],
        weights: List[float],
        model_names: Optional[List[str]] = None,
        groups: Optional[List[List[int]]] = None,
    ) -> Tuple[str, float, Dict]:
        """
        Count one weighted vote per answer.

        Args:
            responses: List of model responses
            weights: List of model weights (same length as responses)
            model_names: Optional list of model names for tracking
            groups: Blocs already decided by the caller; default :meth:`group`

        Returns:
            (winning_response, share_of_the_vote, vote_breakdown)

        The share is agreement, not a probability of being right.
        """
        if len(responses) != len(weights):
            raise ValueError("Responses and weights must have same length")

        breakdown: Dict[str, Dict] = {}
        for group in groups if groups is not None else self.group(responses):
            # The bloc speaks through its heaviest member.
            speaker = max(group, key=lambda i: weights[i])
            # Its decision is named with the wording most of its members used.
            wordings = [d for d in (extract_decision(responses[i]) for i in [speaker, *group]) if d]
            keys = [decision_key(d) for d in wordings]
            decision = wordings[keys.index(max(keys, key=keys.count))] if wordings else None
            key = decision_key(decision) if decision else (responses[speaker] or "").strip().lower()
            while key in breakdown:
                key += " "  # the caller kept two blocs with one wording apart
            breakdown[key] = {
                "original": responses[speaker],
                "original_weight": weights[speaker],
                "decision": decision,
                "weight": sum(weights[i] for i in group),
                "votes": [weights[i] for i in group],
                "models": [model_names[i] for i in group if model_names and i < len(model_names) and model_names[i]],
            }

        leading = max(breakdown.values(), key=lambda b: b["weight"])
        total_weight = sum(weights)
        share = leading["weight"] / total_weight if total_weight > 0 else 0

        self.voting_history.append({
            "timestamp": time.time(),
            "winner": leading["original"],
            "confidence": share,
            "num_responses": len(responses),
            "algorithm": "weighted_majority",
        })
        if len(self.voting_history) > self.MAX_HISTORY:
            self.voting_history = self.voting_history[-self.MAX_HISTORY:]

        return leading["original"], share, breakdown

    def majority_vote(
        self,
        responses: List[str],
        model_names: List[str] = None
    ) -> Tuple[str, float, Dict]:
        """Simple majority voting - all models have equal weight"""
        equal_weights = [1.0] * len(responses)
        return self.weighted_majority_vote(responses, equal_weights, model_names)

    def confidence_based_vote(
        self,
        responses: List[Dict],  # [{'text': str, 'confidence': float, 'model': str}]
    ) -> Tuple[str, float, Dict]:
        """Vote based on model confidence scores"""
        texts = [r['text'] for r in responses]
        confidences = [r.get('confidence', 0.5) for r in responses]
        models = [r.get('model', f'model_{i}') for i, r in enumerate(responses)]

        return self.weighted_majority_vote(texts, confidences, models)

    def rank_responses(
        self,
        responses: List[str],
        weights: List[float],
        model_names: List[str] = None
    ) -> List[Dict]:
        """
        Rank all unique responses by their weighted votes

        Returns:
            List of dicts with response, total_weight, models, rank
        """
        _, _, vote_details = self.weighted_majority_vote(responses, weights, model_names)

        ranked = sorted(
            vote_details.values(),
            key=lambda x: x['weight'],
            reverse=True
        )

        for i, item in enumerate(ranked):
            item['rank'] = i + 1

        return ranked

    def calculate_consensus_score(
        self,
        responses: List[str],
        weights: List[float]
    ) -> float:
        """
        Calculate consensus score (0-1) based on agreement among models

        Higher score = more agreement
        """
        _, confidence, _ = self.weighted_majority_vote(responses, weights)
        return confidence

    def temperature_ensemble(
        self,
        responses: List[str],
        temperatures: List[float]
    ) -> str:
        """
        Ensemble responses from same model at different temperatures

        Lower temperatures get higher weight
        """
        # Inverse temperature as weight (lower temp = more confident)
        weights = [1.0 / (t + 0.1) for t in temperatures]

        winner, _, _ = self.weighted_majority_vote(responses, weights)
        return winner

    def deliberation_verdict(
        self,
        question: str,
        final_positions: List[Dict],
        restate: Dict = None,
        dissent_report: Dict = None,
        steelman: List[Dict] = None,
        final_answer: str = "",
    ) -> str:
        """Format a deliberation verdict (delegates to the deliberation layer).

        Moved to :mod:`core.deliberation_verdict` (report issue #11); this
        wrapper is kept for backwards compatibility.
        """
        from .deliberation_verdict import format_deliberation_verdict
        return format_deliberation_verdict(
            question=question,
            final_positions=final_positions,
            restate=restate,
            dissent_report=dissent_report,
            steelman=steelman,
            final_answer=final_answer,
        )

    @staticmethod
    def _extract_unresolved(final_positions: List[Dict]) -> List[str]:
        """Compat wrapper for the moved verdict helpers."""
        from .deliberation_verdict import extract_unresolved
        return extract_unresolved(final_positions)

    @staticmethod
    def _extract_next_steps(final_positions: List[Dict]) -> List[str]:
        """Compat wrapper for the moved verdict helpers."""
        from .deliberation_verdict import extract_next_steps
        return extract_next_steps(final_positions)
