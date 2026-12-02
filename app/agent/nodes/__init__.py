"""Graph nodes. Each node is a small async function: state in, partial state update out.

Nodes that need dependencies are built by `make_*` factories so the graph can be assembled
with real clients in production and fakes in tests.
"""

from app.agent.nodes.extract import make_extract_facts
from app.agent.nodes.fetch import make_fetch_countries
from app.agent.nodes.grounding import verify_grounding
from app.agent.nodes.intent import make_identify_intent
from app.agent.nodes.respond import respond_directly
from app.agent.nodes.synthesize import make_synthesize_answer
from app.agent.nodes.validate import make_validate_input

__all__ = [
    "make_extract_facts",
    "make_fetch_countries",
    "make_identify_intent",
    "make_synthesize_answer",
    "make_validate_input",
    "respond_directly",
    "verify_grounding",
]
