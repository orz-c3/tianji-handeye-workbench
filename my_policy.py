"""在此实现下一视点策略。返回一个候选视点的整数 id。"""
from handeye.policies import information_view


def select_next(state, rng):
    """state 提供已采观测、候选关节角及法兰位姿、当前 X/Y 估计和剩余预算。"""
    return information_view(state, rng)
