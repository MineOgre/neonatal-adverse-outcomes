"""Evaluation on the validation, training or test children."""
import numpy as np
import torch
from sklearn.metrics import auc, average_precision_score, fbeta_score, precision_recall_curve, roc_auc_score

from batching import evaluation_batches


class Evaluator:
    """Classification metrics. The F2 threshold is chosen on the validation children
    and reused for the other splits evaluated after it."""

    def __init__(self, args):
        self.args = args
        self.f2_threshold = None
        self.last = {}  # split -> (probabilities, labels, child numbers) of the latest evaluate()

    def predict(self, model, dataset, split):
        """Predicted probabilities, labels and child numbers, in evaluation order."""
        model.eval()
        true, pred, children = [], [], []
        for ind in evaluation_batches(dataset.splits[split], dataset.seq_lens, self.args.eval_batch_size,
                                      dataset.max_total_seq_len):
            batch = dataset.get_batch(ind)
            true.append(batch.pop('labels'))
            batch = {k: v.to(self.args.device) for k, v in batch.items()}
            with torch.no_grad():
                pred.append(model(**batch).cpu())
            children.extend(ind)
        return torch.cat(pred).numpy(), torch.cat(true).numpy(), np.array(children)

    def evaluate(self, model, dataset, split, train_step):
        self.args.logger.write('\nEvaluating on split = ' + split)
        pred, true, children = self.predict(model, dataset, split)
        self.last[split] = (pred, true, children)
        precision, recall, thresholds = precision_recall_curve(true, pred)
        result = {
            'auroc': roc_auc_score(true, pred),
            'auprc': auc(recall, precision),  # trapezoid rule; used for model selection
            'minrp': np.minimum(precision, recall).max(),
            'average_precision': average_precision_score(true, pred),
            # largest share of children with one identical score (a collapsed model gives
            # many children the same probability, e.g. 1.0)
            'max_tie_share': float(np.unique(pred, return_counts=True)[1].max() / len(pred)),
        }
        beta = 2.0
        if split == 'val' and thresholds.size > 0:
            p, r = precision[1:], recall[1:]
            f2_curve = ((1 + beta * beta) * p * r) / ((beta * beta) * p + r + 1e-12)
            self.f2_threshold = float(thresholds[int(np.nanargmax(f2_curve))])
        if self.f2_threshold is not None:
            result['f2'] = float(fbeta_score(true, (pred >= self.f2_threshold).astype(int), beta=beta))
            if split == 'val':
                result['f2_threshold'] = self.f2_threshold
        self.args.logger.write(f'Result on {split} split at train step {train_step}: {result}')
        return result


class PretrainEvaluator:
    """Mean squared error on hidden values; each batch is scored with three random maskings."""

    def __init__(self, args):
        self.args = args

    def evaluate(self, model, dataset, split, train_step):
        self.args.logger.write('\nEvaluating on split = ' + split)
        batches = [dataset.get_batch(ind)
                   for ind in evaluation_batches(dataset.splits[split], dataset.seq_lens, self.args.eval_batch_size,
                                                 dataset.max_total_seq_len)
                   for _ in range(3)]
        model.eval()
        loss, count = 0, 0
        for batch in batches:
            batch = {k: v.to(self.args.device) for k, v in batch.items()}
            with torch.no_grad():
                n = batch['forecast_mask'].sum()
                loss += model(**batch) * n
                count += n
        result = {'loss_neg': -(loss / count).item()}
        self.args.logger.write(f'Result on {split} split at train step {train_step}: {result}')
        return result
