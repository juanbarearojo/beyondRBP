from langgraph.graph import END, START, StateGraph

from .nodes import ClosedFactCheckNodeRunner
from .types import FactCheckClosedState


def build_closed_factcheck_graph(nodes: ClosedFactCheckNodeRunner):
    graph = StateGraph(FactCheckClosedState)
    graph.add_node("proposer", nodes.proposer_node)
    graph.add_node("assign_advocates", nodes.assign_advocate_labels_node)
    graph.add_node("advocate_a", nodes.advocate_a_node)
    graph.add_node("advocate_b", nodes.advocate_b_node)
    graph.add_node("judge", nodes.judge_node)

    graph.add_edge(START, "proposer")
    graph.add_edge("proposer", "assign_advocates")
    graph.add_edge("assign_advocates", "advocate_a")
    graph.add_edge("advocate_a", "advocate_b")
    graph.add_edge("advocate_b", "judge")
    graph.add_edge("judge", END)
    return graph.compile()
