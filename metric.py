# 计算HitRate@K
def hitrate_at_k(y_true, y_pred, k):
    total_users = len(y_pred)
    if total_users == 0:
        return 0.0

    hits = 0
    for true, pred in zip(y_true, y_pred):
        top_k_pred = set(pred[:k])
        actual_items_set = set(true)

        if len(actual_items_set) == 0:
            continue
        if len(top_k_pred.intersection(actual_items_set)) > 0:
            hits += 1
    return hits / total_users

# 计算Recall@K
def recall_at_k(y_true, y_pred, k):
    _, indices = torch.sort(y_pred, descending=True)
    y_sorted = torch.gather(y_true, 1, indices)
    y_top_k = y_sorted[:, :k]

    hits = torch.sum(y_top_k, dim=1)

    num_actual = torch.sum(y_true, dim=1)
    recall_k = torch.where(num_actual > 0, hits / num_actual, torch.tensor(0.0, device=y_pred.device))
    return recall_k

# 计算NDCG@K
def ndcg_at_k(y_true, y_pred, k):
    # dcg
    _, indices = torch.sort(y_pred, dim=1, descending=True)
    y_sorted = torch.gather(y_true, dim=1, index=indices)
    y_sorted_k = y_sorted[:, :k]

    # discount factor
    discount_factor = 1.0 / torch.log2(torch.arange(2, k + 2,
                                        device=y_pred.device,
                                        dtype=torch.float32))
    # dcg
    dcg_k = torch.sum(y_sorted_k * discount_factor, dim=1)

    # idcg
    y_true_sorted, _ = torch.sort(y_true, dim=1, descending=True)
    y_true_sorted_k = y_true_sorted[:, :k]
    idcg_k = torch.sum(y_true_sorted_k * discount_factor, dim=1)

    # ndcg
    ndcg_k = torch.where(idcg > 0, dcg_k / idcg_k, torch.tensor(0.0, device=y_pred.device))
    return dcg_k / idcg_k

    