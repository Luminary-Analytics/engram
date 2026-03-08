# WorldModel

A multi-context hierarchical embedding engine that models how humans organize knowledge.

## The Core Idea

Humans don't store knowledge in a flat list. The concept "red" means different things depending on what you're thinking about:

- **Traffic**: red = stop, danger, warning signal
- **Food**: red = tomato, pepper, ripe
- **Biology**: red = blood, hemoglobin, oxygenated
- **Emotions**: red = anger, passion, intensity

Traditional vector databases give each concept a single fixed position. WorldModel makes concept position **context-dependent** -- the same concept occupies different regions of embedding space depending on which domain (scope) you're viewing it from.

This mirrors how human cognition works: our "world model" is not one flat index, but a set of nested, overlapping scopes where relationships between ideas shift based on the frame of reference you're operating in.

## How It Works

The key mechanism is **context-conditioned re-embedding**.

When you query "red" in the traffic domain, the engine doesn't just embed `"red"` -- it embeds `"In the context of road traffic, driving, vehicles, traffic signals, and road safety: red"`. This leverages the semantic understanding already present in the sentence-transformer model to shift the concept's position in vector space.

For hierarchical domains (e.g., Science > Biology > Genetics), the context accumulates: `"In the context of science, specifically biology, specifically genetics: red"`. Each zoom level progressively narrows the semantic space.

### Architecture Overview

```
WorldModel (orchestrator)
    |
    +-- EmbeddingProvider      sentence-transformers wrapper
    |       embed(text)            raw embedding
    |       embed_in_context()     context-conditioned embedding
    |
    +-- VectorStore             multi-layer in-memory vector store
    |       __base__ layer         global embeddings
    |       domain:X layers        per-domain conditioned embeddings
    |
    +-- Domain hierarchy        tree of scope/context frames
    |       context_string()       builds "parent, specifically child" chain
    |
    +-- Concepts                knowledge items with cached per-domain embeddings
```

## Quick Start

### Install

```bash
pip install sentence-transformers numpy
```

(First run downloads the `all-MiniLM-L6-v2` model, ~80MB.)

### Basic Usage

```python
from worldmodel import WorldModel

wm = WorldModel()

# Define scopes (domains)
wm.add_domain("traffic", "road traffic, driving, vehicles, and road safety")
wm.add_domain("food", "food, cooking, ingredients, and cuisine")

# Add concepts with domain memberships
wm.add_concept("red", "the color red", domains=["traffic", "food"])
wm.add_concept("stop", "cease movement", domains=["traffic"])
wm.add_concept("tomato", "a red round fruit", domains=["food"])

# Query -- same word, different results per domain
traffic_results = wm.query("red", domain="traffic", top_k=3)
food_results = wm.query("red", domain="food", top_k=3)

# Compare -- similarity shifts with context
wm.compare("red", "stop")                    # low globally
wm.compare("red", "stop", domain="traffic")  # much higher
```

### Hierarchical Domains

```python
wm.add_domain("science", "scientific disciplines and research")
wm.add_domain("biology", "living organisms and life sciences", parent="science")
wm.add_domain("genetics", "genes, DNA, and heredity", parent="biology")

# Zooming narrows the context progressively
view = wm.zoom("biology")
results = view.query("mutation", top_k=5)  # scoped to biology

# Zoom deeper
genetics_view = view.zoom("genetics")
results = genetics_view.query("mutation", top_k=5)  # even narrower scope
```

### Auto-Integration

```python
# Let the engine decide which domains a new concept belongs to
concept = wm.integrate(
    "ambulance",
    "emergency vehicle for transporting injured people",
    similarity_threshold=0.25,
)
print(concept.domain_names)  # auto-assigned based on embedding similarity
```

### Scoped Views

```python
# Get a restricted view -- all operations scoped automatically
bio = wm.zoom("biology")
bio.query("organ")          # only searches biology concepts
bio.compare("heart", "cell")  # similarity in biology context
```

### Domain Inference

```python
# Auto-detect which domains a text activates (no manual scoping needed)
activations = wm.infer_domains("I saw a red light while driving home")
# -> traffic=0.86, emotions=0.07, biology=0.03

# Blended query across multiple auto-detected domains
results = wm.blended_query("My heart is racing")
# Combines biology (heart=organ) + emotions (racing=excitement)
```

### Temporal Drift Tracking

```python
# Update a concept and track how its meaning shifts
wm.update_concept("heart", description="emotional and physical center of a person")

# See how far it moved
reports = wm.drift_report("heart")
print(reports[0].total_drift)       # cumulative movement
print(wm.concept_stability("heart"))  # 0-1 stability score
```

### Cross-Domain Analysis

```python
# Compare structural similarity between domains
sim = wm.domain_similarity("biology", "emotions")
print(sim.structural_correlation)  # how similarly they organize shared concepts

# Find analogies across domains
analogies = wm.find_analogies("biology", "emotions", top_k=3)
# "danger is to heart in biology as danger is to love in emotions"

# Detect concepts that seem out of place
anomalies = wm.detect_anomalies("motor oil in my salad", stated_domain="food")
```

### Persistence

```python
# Save to disk
wm.save("./my_world_model")

# Load (vectors are pre-computed, works without re-embedding)
wm2 = WorldModel.load("./my_world_model")
```

## MemoryEngine: Contextual AI Memory Layer

The `MemoryEngine` is a product-ready layer built on top of WorldModel. It provides **persistent, context-dependent memory for AI agents** -- the same query returns different memories depending on the current conversational context.

```python
from worldmodel.memory_engine import MemoryEngine

engine = MemoryEngine()
engine.define_domain("work", "professional work, projects, colleagues")
engine.define_domain("personal", "personal life, family, hobbies")

# Ingest memories (domains auto-detected)
engine.ingest("John leads the backend team at work")
engine.ingest("John loves hiking on weekends")

# Same query, different context -> different memories
engine.recall("Tell me about John", context="code review at work")
# -> "John leads the backend team at work"

engine.recall("Tell me about John", context="weekend plans")
# -> "John loves hiking on weekends"
```

### Five Core Operations

| Operation | Description |
|-----------|-------------|
| `ingest(content, source, domains)` | Absorb information, auto-detect domains, store with contextual embeddings |
| `recall(query, context, top_k)` | Retrieve memories shaped by current conversational context |
| `consolidate()` | Strengthen frequently-accessed memories, decay unused ones |
| `forget(key)` | Explicitly remove a memory |
| `reflect()` | Analyze memory structure for connections, gaps, and patterns |

### What Makes It Different

Current AI memory solutions (Mem0, Zep, LangChain) store flat key-value memories. They can't understand that "John" means different things in work vs. personal contexts. WorldModel's MemoryEngine stores *structured, context-dependent* knowledge where:

- **Same fact, different recall** -- context determines which memories surface
- **Memory strength** -- frequently accessed memories rank higher, unused ones decay
- **Cross-domain insights** -- `reflect()` finds connections across contexts
- **Drift tracking** -- see how understanding evolves as new information arrives
- **Persistence** -- save/load entire memory state across sessions

## Run the Demos

```bash
python examples/demo.py            # Core: context-dependent similarity
python examples/demo_advanced.py   # Advanced: inference, drift, analysis, persistence
python examples/demo_memory.py     # Product: contextual AI memory layer
```

## API Reference

### WorldModel

| Method | Description |
|--------|-------------|
| `add_domain(name, description, parent=None)` | Register a domain (scope/context frame) |
| `add_concept(name, description, domains=[])` | Add a concept with domain memberships |
| `update_concept(name, description, add/remove_domains)` | Update concept with drift tracking |
| `query(text, domain=None, top_k=5, exclude=[])` | Find similar concepts, optionally scoped |
| `compare(name_a, name_b, domain=None)` | Pairwise similarity, optionally in context |
| `zoom(domain)` | Get a `ScopedView` restricted to a domain |
| `integrate(name, description, threshold=0.3)` | Add concept, auto-assign to matching domains |
| `infer_domains(text, top_k=None)` | Auto-detect which domains text activates |
| `blended_query(text, top_k=5)` | Multi-domain query weighted by activation |
| `domain_similarity(domain_a, domain_b)` | Structural correlation between domains |
| `find_analogies(domain_a, domain_b, top_k=5)` | Cross-domain structural analogies |
| `detect_anomalies(text, domain, threshold)` | Find out-of-place concepts |
| `drift_report(concept=None)` | Drift history for one or all concepts |
| `concept_stability(concept)` | 0-1 stability score |
| `save(path)` | Serialize to disk |
| `WorldModel.load(path)` | Deserialize from disk (class method) |
| `get_concept(name)` | Retrieve a Concept by name |
| `get_domain(name)` | Retrieve a Domain by name |

### ScopedView

| Method | Description |
|--------|-------------|
| `query(text, top_k=5)` | Query within this domain's scope |
| `compare(name_a, name_b)` | Compare two concepts in this domain's context |
| `zoom(child_domain)` | Zoom deeper into a child domain |
| `concepts` | List all concepts in this domain (property) |
| `domain` | The underlying Domain object (property) |

### Concept

| Field | Description |
|-------|-------------|
| `name` | Identifier |
| `description` | Human-readable description |
| `base_embedding` | Context-free embedding vector |
| `domain_names` | List of domains this concept belongs to |
| `metadata` | Arbitrary key-value metadata |
| `get_context_embedding(domain)` | Cached embedding for a specific domain |

### Domain

| Field / Method | Description |
|----------------|-------------|
| `name` | Identifier |
| `description` | Used in context-conditioning strings |
| `parent` | Parent domain (or None for root) |
| `children` | Child domains |
| `context_string()` | Full hierarchical context string |
| `all_concept_names()` | All concepts in this domain and descendants |

## Engram: Product Layer

Engram is the product layer built on WorldModel, providing integrations for AI agent frameworks.

### REST API Server

```bash
pip install fastapi uvicorn
python -m engram.server
# -> http://localhost:8420/docs
```

Endpoints: `POST /ingest`, `POST /recall`, `POST /consolidate`, `DELETE /memories/{key}`, `GET /reflect`, `GET /stats`, `POST /save`, `POST /load`

### AI Agent Integrations

```python
# OpenAI function calling
from engram.integrations.openai_tools import engram_tools, handle_tool_call

# Claude tool use
from engram.integrations.claude_tools import engram_tools, handle_tool_use

# LangChain memory backend
from engram.integrations.langchain_memory import EngramMemory
memory = EngramMemory(engine=engine, context_key="context")
```

### Domain Packages

Pre-built domain hierarchies for specific verticals:

```python
from engram.domains.software_engineering import create_swe_engine

engine = create_swe_engine()  # 14 domains, 22 seed concepts
engine.ingest("The auth service is throwing 401 errors")
engine.recall("What's broken?", context="debugging session")
# -> returns debugging-relevant memories

engine.recall("What's broken?", context="deployment review")
# -> returns devops/infrastructure-relevant memories
```

## Project Structure

```
worldmodel/
    __init__.py        Public API exports
    model.py           WorldModel orchestrator, ScopedView, QueryResult
    concept.py         Concept dataclass
    domain.py          Domain hierarchy with context string building
    embeddings.py      Sentence-transformers wrapper
    store.py           Multi-layer vector store with scoped search
    persistence.py     Save/load to JSON + compressed numpy
    drift.py           Temporal drift tracking and stability scoring
    inference.py       Auto domain detection and blended queries
    analysis.py        Cross-domain similarity, analogies, anomaly detection
    memory_engine.py   Product layer: contextual AI memory for agents
engram/
    __init__.py        Engram product package (re-exports MemoryEngine)
    server.py          FastAPI REST API server
    integrations/
        openai_tools.py      OpenAI function calling adapter
        claude_tools.py      Claude tool use adapter
        langchain_memory.py  LangChain BaseMemory backend
    domains/
        software_engineering.py  SWE domain pack (14 domains, 22 seeds)
examples/
    demo.py            Core demonstration (context-dependent similarity)
    demo_advanced.py   Advanced features (inference, drift, analysis, persistence)
    demo_memory.py     Product demo: contextual AI memory layer
```

## Dependencies

- `sentence-transformers` >= 2.2.0 (and its transitive dep `torch`)
- `numpy` >= 1.24.0
- Python >= 3.10

## Future Directions

See [ARCHITECTURE.md](ARCHITECTURE.md) for the theoretical background, design rationale, and roadmap for improvements including:

- Hyperbolic embeddings for more natural hierarchy representation
- Learned projection matrices instead of prompt-based conditioning
- Multi-modal input (vision, audio) for experiential learning
- Contextual prediction (next-concept prediction scoped by active domain)
