from langgraph.graph import StateGraph, START, END
from .agents import *

def compiler():
    # Build workflow
    agent_builder = StateGraph(State)

    # Add nodes
    agent_builder.add_node("agent1", agent1)
    agent_builder.add_node("agent2", agent2)
    agent_builder.add_node("checker", checker)
    agent_builder.add_node("agent3", agent3)
    agent_builder.add_node("agent4", agent4)
    agent_builder.add_node("agent5", agent5)
    agent_builder.add_node("agent6", agent6)
    agent_builder.add_node("agent7", agent7)

    agent_builder.add_edge(START, "agent1")
    agent_builder.add_conditional_edges("agent1", route_based_on_condition, {
        "end": END,
        "next_agent": "agent2"})
    #agent_builder.add_edge("agent1", "agent2")
    agent_builder.add_edge("agent2", "checker")
    agent_builder.add_edge("checker", "agent3")
    agent_builder.add_edge("agent3", "agent4")
    agent_builder.add_edge("agent4", "agent5")
    agent_builder.add_edge("agent5", "agent6")
    agent_builder.add_edge("agent6", "agent7")
    agent_builder.add_edge("agent7", END)

    # Compile the agent
    agentic_analyzer = agent_builder.compile()
    return agentic_analyzer