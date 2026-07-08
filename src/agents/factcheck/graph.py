from langgraph.graph import END, START, StateGraph

from .nodes import FactCheckNodeRunner
from .types import FactCheckState


def build_factcheck_graph(nodes: FactCheckNodeRunner):
    """
    Build and compile the modular fact-checking LangGraph pipeline (v2).

    Flow:
    START -> proposer -> claim_normalizer -> grounder -> decider -> calibrator
    decider_router:
      if need_search: web_search -> grounder -> decider -> calibrator (loop, bounded by max_iter)
      else: critic -> judge -> END
    """
    graph = StateGraph(FactCheckState)
    graph.add_node("proposer", nodes.proposer_node)
    graph.add_node("claim_normalizer", nodes.claim_normalizer_node)
    graph.add_node("web_search", nodes.web_search_node)
    graph.add_node("grounder", nodes.grounder_node)
    graph.add_node("decider", nodes.decider_node)
    graph.add_node("calibrator", nodes.calibrator_node)
    graph.add_node("critic", nodes.critic_node)
    graph.add_node("judge", nodes.judge_node)

    graph.add_edge(START, "proposer")
    graph.add_edge("proposer", "claim_normalizer")
    # First pass always uses local evidence before any web retrieval.
    graph.add_edge("claim_normalizer", "grounder")
    graph.add_edge("web_search", "grounder")
    graph.add_edge("grounder", "decider")
    graph.add_edge("decider", "calibrator")
    graph.add_conditional_edges(
        "calibrator",
        nodes.route_after_decider,
        {
            "web_search": "web_search",
            "critic": "critic",
        },
    )
    graph.add_edge("critic", "judge")
    graph.add_edge("judge", END)
    return graph.compile()
