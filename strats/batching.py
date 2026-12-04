"""Batches of children for training and evaluation.

A batch takes up to batch_size children, fewer when (children in the batch) x
(longest sequence in the batch)^2 would exceed max_total_seq_len, a budget on
attention memory (data.py sets it to the batch size x the squared 99th
percentile of the training children's sequence lengths, and never below the
longest sequence squared, so one child always fits).
"""
import numpy as np


class BatchCycler:
    """Training batches, reshuffled after each pass over the children.
    At the end of the list the batch continues from the start of it."""

    def __init__(self, indices, batch_size, seq_lens, max_total_seq_len, shuffle=True):
        self.indices = np.array(indices)
        self.num_samples = len(self.indices)
        self.batch_size = batch_size
        self.seq_lens = np.array(seq_lens)
        self.max_total_seq_len = max_total_seq_len
        self.shuffle = shuffle
        self.pointer = 0
        if shuffle:
            np.random.shuffle(self.indices)

    def get_batch_ind(self):
        batch, longest, i = [], 0, self.pointer
        while len(batch) < self.batch_size:
            ind = self.indices[i % self.num_samples]
            longest = max(longest, self.seq_lens[ind])
            if longest ** 2 * (len(batch) + 1) > self.max_total_seq_len:
                break
            batch.append(ind)
            i += 1
        if i % self.num_samples == 0:
            self.pointer = 0
            if self.shuffle:
                np.random.shuffle(self.indices)
        else:
            self.pointer = i % self.num_samples
        return np.array(batch).astype(int)


def evaluation_batches(eval_ind, seq_lens, batch_size, max_total_seq_len):
    """Lists of children for evaluation, in the order of eval_ind; each child once."""
    lens = [seq_lens[i] for i in eval_ind]
    batches, current, longest = [], [], 0
    for ind, n in zip(eval_ind, lens):
        size = max(longest, n) ** 2
        if current and (len(current) == batch_size or size * (len(current) + 1) > max_total_seq_len):
            batches.append(current)
            current, longest = [], 0
        current.append(ind)
        longest = max(longest, n)
    if current:
        batches.append(current)
    return batches
