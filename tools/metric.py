def pr_at_k(scoreList, k, rightOne, weight=False):
    """计算PR@k值
    
    Args:
        scoreList: list of tuple (node, score) - 算法生成的(节点,分数)列表
        k: int - 取前k个节点计算准确率
        rightOne: list - 真实根因节点列表
        weight: bool - 是否使用加权计算
    
    Returns:
        float - PR@k值
    """
    denominator = min(len(rightOne), k)
    cumsum = 0
    for i in range(min(k, len(scoreList))):
        cumsum += scoreList[i][1]
    
    pr_k_sum = 0
    for i in range(min(k, len(scoreList))):
        if scoreList[i][0] in rightOne:
            score = scoreList[i][1] / cumsum if weight else 1. / denominator
            pr_k_sum += score
    return pr_k_sum


def pr_at_all(scoreList, rightOne, k=5, weight=False):
    """
    
    Args:
        scoreList: list of tuple (node, score) - 算法生成的(节点,分数)列表 
        rightOne: list - 真实根因节点列表
        k: int - 最大考虑的k值
        weight: bool - 是否使用加权计算
    
    Returns:
        list - 包含k个PR@k值的列表
    """
    topk_list = range(1, k + 1)
    pr_k_scores = [0] * (len(topk_list))
    avg = 0.0
    for j, k in enumerate(topk_list):
        pr_k_scores[j] += pr_at_k(scoreList, k, rightOne, weight=weight)
        avg += pr_k_scores[j]
    return pr_k_scores


def pr_at_avg(scoreList, rightOne, k=10, weight=False):
    """计算PR@k的平均值
    
    Args:
        scoreList: list of tuple (node, score) - 算法生成的(节点,分数)列表
        rightOne: list - 真实根因节点列表
        k: int - 最大考虑的k值
        weight: bool - 是否使用加权计算
    
    Returns:
        float - PR@k的平均值
    """
    topk_list = range(1, k + 1)
    avg = 0.0
    for j, k in enumerate(topk_list):
        avg += pr_at_k(scoreList, k, rightOne, weight=weight)
    return avg / len(topk_list)


def rank_score(scoreList, rightOne, n=None):
    """计算RankScore
    
    Args:
        scoreList: list of tuple (node, score) - 算法生成的(节点,分数)列表
        rightOne: list - 真实根因节点列表
        n: int - 可选,用于归一化的总节点数
        
    Returns:
        float - RankScore值
    """
    if n is None:
        n = len(scoreList)
    
    ranks = []
    for node in rightOne:
        for i, (cur_node, _) in enumerate(scoreList):
            if cur_node == node:
                ranks.append(i + 1)
                break
    
    if not ranks:
        return 0
    
    rank_sum = sum(ranks)
    num_causes = len(rightOne)
    best_sum = num_causes * (num_causes + 1) / 2
    worst_sum = num_causes * (2 * n - num_causes + 1) / 2
    
    if best_sum == worst_sum:
        return 1
    
    score = (worst_sum - rank_sum) / (worst_sum - best_sum)
    return max(score, 0) 