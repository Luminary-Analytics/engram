# Architecture & Design Rationale

## The Problem

Current AI retrieval systems (RAG, vector search) treat knowledge as a flat embedding space. Every concept gets one fixed position. When you search for "red", you get the same nearest neighbors regardless of whether you're thinking about traffic safety or Italian cooking.

Humans don't work this way. Our internal world model is organized hierarchically with overlapping scopes. The same concept participates in many different contexts, and its relationships to other concepts change depending on which scope is active. "Red" sits near "stop" when you're driving, near "tomato" when you're cooking, and near "anger" when you're thinking about emotions.

This project explores how to build an embedding engine that captures this context-dependent, hierarchical structure.

## Theoretical Foundations

### Conceptual Spaces (Peter Gardenfors)

Gardenfors proposed that knowledge is organized in geometric spaces with "quality dimensions" (color, shape, taste, etc.). Concepts are regions in these spaces. Different "domains" activate different subsets of dimensions.

WorldModel implements a version of this: domains are the activated subsets, and context-conditioned re-embedding shifts which dimensions are salient.

### Hierarchical Temporal Memory (Jeff Hawkins)

HTM models the neocortex as a hierarchy of pattern recognizers. Context changes which patterns are active, effectively repositioning concepts in similarity space. Our hierarchical domain zoom mirrors this -- deeper zoom levels produce more specific context conditioning.

### Hyperbolic Geometry

Hyperbolic spaces naturally represent trees and hierarchies. Points near the center are general; points near the boundary are specific. This maps well to domain hierarchies, though our current implementation uses Euclidean embeddings with context conditioning rather than native hyperbolic geometry.

## How Context-Conditioned Re-Embedding Works

This is the core mechanism. Instead of storing one vector per concept, we produce different vectors for the same concept in different contexts.

### The Process

1. **Base embedding**: `embed("red: the color red")` -- a single point in 384-dimensional space

2. **Traffic embedding**: `embed("In the context of road traffic, driving, vehicles, traffic signals, and road safety: red: the color red")` -- a *different* point in the same space

3. **Food embedding**: `embed("In the context of food, cooking, ingredients, recipes, and cuisine: red: the color red")` -- yet another point

The sentence-transformer model already understands that context changes meaning. By prepending the domain description, we leverage this existing capability to produce context-appropriate vectors without any fine-tuning.

### Why This Works

Sentence-transformers are trained on natural language where context determines meaning. The phrase "In the context of traffic: red" activates the model's understanding of traffic-related meanings of red. The resulting embedding naturally clusters with traffic concepts (stop, signal, danger) rather than food concepts (tomato, pepper).

This is a form of prompt engineering applied to embeddings rather than text generation.

### Hierarchical Context Accumulation

For nested domains, context strings chain together:

```
Domain: Science > Biology > Genetics

Context string: "scientific disciplines and research, specifically
living organisms and life sciences, specifically genes, DNA, and heredity"
```

Each level adds specificity. A concept embedded under "genetics" will be more narrowly positioned than under "biology", which is more narrow than under "science".

## Component Design

### VectorStore Layers

The VectorStore maintains parallel "layers" of vectors:

```
__base__           { "red": vec_0, "stop": vec_1, "tomato": vec_2, ... }
domain:traffic     { "red": vec_3, "stop": vec_4, "green": vec_5, ... }
domain:food        { "red": vec_6, "tomato": vec_7, "pepper": vec_8, ... }
domain:biology     { "red": vec_9, "blood": vec_10, "cell": vec_11, ... }
```

The same concept name maps to *different* vectors in different layers. When you query within a domain, both the query and the stored concepts use their domain-conditioned embeddings. This ensures apples-to-apples comparison within the right semantic subspace.

### Lazy Computation

Domain layers are computed on first access. When you call `query("red", domain="traffic")` for the first time:

1. The engine checks if the `domain:traffic` layer exists
2. If not, it re-embeds *every* concept in the traffic domain with the traffic context string
3. Results are cached in both the VectorStore layer and the Concept object
4. Subsequent queries use the cached vectors

This avoids upfront cost when many domains exist but only a few are actively queried.

### Domain Hierarchy

Domains form a tree. Each domain knows its parent and children:

```
Science
  +-- Biology
  |     +-- Genetics
  |     +-- Medicine
  +-- Physics
        +-- Quantum
```

Key behaviors:
- `domain.context_string()` walks up to root, producing "science, specifically biology, specifically genetics"
- `domain.all_concept_names()` includes the domain's own concepts plus all descendant concepts
- `ScopedView.zoom()` navigates down the tree to child domains

### ScopedView

A ScopedView wraps a WorldModel + Domain pair and automatically applies domain scoping to all operations. It enforces the "zoom" metaphor -- once you zoom into a domain, everything operates within that frame.

```python
view = wm.zoom("biology")
view.query("organ")           # only biology concepts, biology context
view.compare("heart", "cell") # similarity in biology context
deeper = view.zoom("genetics") # zoom deeper
```

### Auto-Integration

The `integrate()` method simulates how humans place new knowledge into their world model. When you encounter a new concept:

1. Embed it
2. Compare against each domain's description embedding
3. Assign it to domains where similarity exceeds a threshold

This is a simplified version of what humans do: "ambulance... that's related to traffic, and maybe medicine."

## Design Decisions

### Why Sentence-Transformers Instead of OpenAI/Anthropic Embeddings?

- **Local execution**: no API calls, no rate limits, no cost per query
- **Reproducibility**: same model always produces same vectors
- **Speed**: `all-MiniLM-L6-v2` is fast enough for interactive use
- **Sufficient quality**: for demonstrating the architecture, a smaller model captures enough semantic structure

The `EmbeddingProvider` class is a clean abstraction -- swapping in a different model or API-based embeddings requires changing only one class.

### Why Context Strings Instead of Learned Projections?

Two approaches to context-dependent embeddings:

1. **Context strings** (what we do): prepend domain description, re-embed. Simple, no training needed, leverages existing model knowledge.

2. **Learned projection matrices**: train a matrix per domain that transforms base embeddings. More powerful, but requires labeled training data and an optimization loop.

We chose context strings because they work immediately with zero training and already produce strong results (see demo output). Learned projections are a natural next step.

### Why In-Memory Instead of FAISS/ChromaDB?

- **Simplicity**: numpy matrix multiply is sufficient for hundreds to low thousands of concepts
- **No external dependencies**: no database server, no index files
- **Full control**: the layered store design is non-standard and would require custom wrapping around any existing vector DB
- **Upgrade path**: the `VectorStore.search()` interface is simple enough to swap in FAISS when scale demands it

## Verified Behavior

From the demo run, context conditioning produces clear differentiation:

| Concept Pair | Global Similarity | In Relevant Domain |
|---|---|---|
| red <-> stop | 0.13 | 0.53 (traffic) |
| red <-> tomato | 0.40 | 0.65 (food) |
| red <-> blood | 0.50 | 0.70 (biology) |
| red <-> anger | 0.16 | 0.60 (emotions) |
| heart <-> love | 0.28 | 0.57 (emotions) |

Every pair shows significantly higher similarity when viewed through the relevant domain scope. The architecture successfully models context-dependent concept positioning.

## Limitations of Current Implementation

1. **Static domain assignment**: concepts must be explicitly assigned to domains (or use the threshold-based `integrate()`). Humans dynamically recognize relevance.

2. **No cross-domain transfer**: the engine doesn't detect that "red is dangerous in traffic" might inform "red peppers are hot" -- no analogical reasoning across domains.

3. **Context string quality matters**: the domain description directly affects embedding quality. Vague descriptions produce weak context conditioning.

4. **No temporal dynamics**: human world models evolve over time with reinforcement. This is a static snapshot.

5. **Euclidean space**: hyperbolic geometry would more naturally represent the hierarchical structure.

## Roadmap

### Near-Term

- **Persistence**: serialize/deserialize world models (JSON + numpy arrays)
- **Batch embedding**: use `embed_batch()` when computing domain layers for speed
- **Domain similarity map**: visualize how domains relate to each other

### Medium-Term

- **Cross-domain analogies**: detect structural similarities across domain subgraphs
- **Dynamic domain inference**: given a query, automatically determine the most relevant domain without explicit scoping
- **Weighted multi-domain queries**: blend multiple domain contexts with adjustable weights

### Long-Term

- **Hyperbolic embeddings**: represent the hierarchy in native hyperbolic space
- **Learned projections**: train per-domain transformation matrices from usage patterns
- **Temporal integration**: model how concept positions shift as new knowledge is added over time
- **Sparse distributed representations**: explore HTM-style binary representations alongside dense embeddings
