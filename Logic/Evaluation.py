import math
from typing import List


class Evaluation:
    def __init__(self, name: str):
        self.name = name

    def _validate(self, actual: List[List[str]], predicted: List[List[str]]):
        if len(actual) != len(predicted):
            raise ValueError("actual and predicted must have the same length")

    def calculate_precision(self, actual: List[List[str]], predicted: List[List[str]]) -> float:
        """
        Calculates macro precision across all queries.
        Precision = (# of relevant retrieved docs) / (total # of retrieved docs)
        for each query, then average.
        """
        self._validate(actual, predicted)
        precisions = []
        for rel_set, pred_list in zip(actual, predicted):
            if not pred_list:
                precisions.append(0.0)
                continue
            retrieved_relevant = sum(1 for doc in pred_list if doc in rel_set)
            precisions.append(retrieved_relevant / len(pred_list))
        return sum(precisions) / len(precisions) if precisions else 0.0

    def calculate_recall(self, actual: List[List[str]], predicted: List[List[str]]) -> float:
        """
        Calculates macro recall across all queries.
        Recall = (# of relevant retrieved docs) / (total # of relevant docs)
        """
        self._validate(actual, predicted)
        recalls = []
        for rel_set, pred_list in zip(actual, predicted):
            if not rel_set:
                # No relevant documents – recall is 1 if no retrieved? Or undefined. We'll treat as 1.0.
                recalls.append(1.0)
                continue
            retrieved_relevant = sum(1 for doc in pred_list if doc in rel_set)
            recalls.append(retrieved_relevant / len(rel_set))
        return sum(recalls) / len(recalls) if recalls else 0.0

    def calculate_F1(self, actual: List[List[str]], predicted: List[List[str]]) -> float:
        """
        Calculates macro F1 score.
        """
        p = self.calculate_precision(actual, predicted)
        r = self.calculate_recall(actual, predicted)
        if p + r == 0:
            return 0.0
        return 2 * p * r / (p + r)

    def _average_precision_single(self, actual: List[str], predicted: List[str]) -> float:
        """
        Average precision for a single query.
        AP = sum_{k=1}^{n} (P@k * rel(k)) / (# relevant docs)
        where P@k = precision at rank k, rel(k)=1 if doc at rank k is relevant.
        """
        if not actual:
            return 0.0  # no relevant docs, AP undefined; return 0
        
        relevant_set = set(actual)
        num_relevant = len(relevant_set)
        if num_relevant == 0:
            return 0.0
        
        total_precision = 0.0
        retrieved_relevant = 0
        for k, doc in enumerate(predicted, start=1):
            if doc in relevant_set:
                retrieved_relevant += 1
                precision_at_k = retrieved_relevant / k
                total_precision += precision_at_k
        return total_precision / num_relevant

    def calculate_AP(self, actual: List[List[str]], predicted: List[List[str]]) -> float:
        """
        Calculates mean AP across all queries.
        """
        self._validate(actual, predicted)
        aps = []
        for rel_set, pred_list in zip(actual, predicted):
            aps.append(self._average_precision_single(rel_set, pred_list))
        return sum(aps) / len(aps) if aps else 0.0

    def calculate_MAP(self, actual: List[List[str]], predicted: List[List[str]]) -> float:
        """
        Calculates MAP (same as mean AP).
        """
        return self.calculate_AP(actual, predicted)

    def _dcg_single(self, actual: List[str], predicted: List[str], use_log: bool = True) -> float:
        """
        Discounted Cumulative Gain for a single query.
        Assumes binary relevance (1 for relevant, 0 otherwise).
        dcg = sum_{i=1}^{n} (rel_i / log2(i+1))
        If use_log = False, use linear gain (for ideal DCG with ranks 1..k).
        For ideal DCG: rel_i = 1 for first k positions where k = number of relevant docs.
        """
        relevant_set = set(actual)
        dcg = 0.0
        for i, doc in enumerate(predicted, start=1):
            rel = 1 if doc in relevant_set else 0
            if use_log:
                dcg += rel / math.log2(i + 1)
            else:
                dcg += rel / i  # linear discount (used for IDCG sometimes, but standard is log)
        return dcg

    def cacluate_DCG(self, actual: List[List[str]], predicted: List[List[str]]) -> float:
        """
        Calculates mean DCG (log discount) across queries.
        """
        self._validate(actual, predicted)
        dcgs = []
        for rel_set, pred_list in zip(actual, predicted):
            dcgs.append(self._dcg_single(rel_set, pred_list, use_log=True))
        return sum(dcgs) / len(dcgs) if dcgs else 0.0

    def cacluate_NDCG(self, actual: List[List[str]], predicted: List[List[str]]) -> float:
        """
        Calculates mean NDCG across queries.
        NDCG = DCG / IDCG (Ideal DCG).
        """
        self._validate(actual, predicted)
        ndcgs = []
        for rel_set, pred_list in zip(actual, predicted):
            dcg = self._dcg_single(rel_set, pred_list, use_log=True)
            # Ideal DCG: sort relevant docs at top, all 1's.
            num_rel = len(rel_set)
            ideal_pred = ['dummy'] * num_rel  # we only care about positions 1..num_rel
            idcg = 0.0
            for i in range(1, num_rel + 1):
                idcg += 1.0 / math.log2(i + 1)
            if idcg == 0:
                ndcgs.append(0.0)
            else:
                ndcgs.append(dcg / idcg)
        return sum(ndcgs) / len(ndcgs) if ndcgs else 0.0

    def cacluate_RR(self, actual: List[List[str]], predicted: List[List[str]]) -> float:
        """
        Calculate reciprocal rank for each query.
        RR = 1 / (rank of first relevant document) or 0 if none.
        """
        self._validate(actual, predicted)
        rrs = []
        for rel_set, pred_list in zip(actual, predicted):
            relevant_set = set(rel_set)
            rank = 1
            found = False
            for doc in pred_list:
                if doc in relevant_set:
                    found = True
                    break
                rank += 1
            if found:
                rrs.append(1.0 / rank)
            else:
                rrs.append(0.0)
        return sum(rrs) / len(rrs) if rrs else 0.0

    def cacluate_MRR(self, actual: List[List[str]], predicted: List[List[str]]) -> float:
        """
        Calculates MRR (same as mean reciprocal rank).
        """
        return self.cacluate_RR(actual, predicted)

    def print_evaluation(self, precision, recall, f1, ap, map, dcg, ndcg, rr, mrr):
        """
        Prints the evaluation metrics.
        """
        print(f"name = {self.name}")
        print(f"Precision = {precision:.6f}")
        print(f"Recall = {recall:.6f}")
        print(f"F1 = {f1:.6f}")
        print(f"AP = {ap:.6f}")
        print(f"MAP = {map:.6f}")
        print(f"DCG = {dcg:.6f}")
        print(f"NDCG = {ndcg:.6f}")
        print(f"RR = {rr:.6f}")
        print(f"MRR = {mrr:.6f}")

    def log_evaluation(self, precision, recall, f1, ap, map, dcg, ndcg, rr, mrr):
        """
        Use Wandb to log the evaluation metrics.
        """
        try:
            import wandb
            if wandb.run is not None:
                wandb.log({
                    'precision': precision,
                    'recall': recall,
                    'f1': f1,
                    'ap': ap,
                    'map': map,
                    'dcg': dcg,
                    'ndcg': ndcg,
                    'rr': rr,
                    'mrr': mrr,
                })
        except Exception:
            pass

    def calculate_evaluation(self, actual: List[List[str]], predicted: List[List[str]]):
        """
        Call all functions to calculate evaluation metrics.
        Returns a tuple with all metrics.
        """
        precision = self.calculate_precision(actual, predicted)
        recall = self.calculate_recall(actual, predicted)
        f1 = self.calculate_F1(actual, predicted)
        ap = self.calculate_AP(actual, predicted)
        map_score = self.calculate_MAP(actual, predicted)
        dcg = self.cacluate_DCG(actual, predicted)
        ndcg = self.cacluate_NDCG(actual, predicted)
        rr = self.cacluate_RR(actual, predicted)
        mrr = self.cacluate_MRR(actual, predicted)
        
        # Optional printing and logging
        self.print_evaluation(precision, recall, f1, ap, map_score, dcg, ndcg, rr, mrr)
        self.log_evaluation(precision, recall, f1, ap, map_score, dcg, ndcg, rr, mrr)
        
        return precision, recall, f1, ap, map_score, dcg, ndcg, rr, mrr