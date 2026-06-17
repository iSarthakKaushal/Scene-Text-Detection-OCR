def compute_metrics(tp, fp, fn):

    precision = tp / (tp + fp + 1e-6)

    recall = tp / (tp + fn + 1e-6)

    f1 = 2 * precision * recall / (precision + recall + 1e-6)

    return precision, recall, f1