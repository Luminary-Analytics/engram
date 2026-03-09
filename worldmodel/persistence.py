from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .model import WorldModel
    from .embeddings import EmbeddingProvider


def _get_model_name(embedder: EmbeddingProvider) -> str:
    """Extract the model name from the embedding provider."""
    model = embedder._model
    # Try the model card data first
    if hasattr(model, "model_card_data") and hasattr(model.model_card_data, "model_name"):
        name = model.model_card_data.model_name
        if name:
            return name
    # Try the model_name_or_path from the first module
    if hasattr(model, "_modules"):
        for mod in model._modules.values():
            if hasattr(mod, "config") and hasattr(mod.config, "_name_or_path"):
                return mod.config._name_or_path
    return "all-MiniLM-L6-v2"


def save(world_model: WorldModel, path: str | Path) -> Path:
    """Serialize a WorldModel to disk.

    Creates a directory containing:
        manifest.json  -- domains, concepts, hierarchy, metadata
        embeddings.npz -- all vectors (base + per-domain layers)
        drift.json     -- temporal drift history (if any)

    The saved model can be loaded without the embedding model if
    no new concepts or queries need embedding.  This makes it
    possible to ship a pre-built world model as a standalone artifact.

    Args:
        world_model: The WorldModel instance to save.
        path: Directory path to save into (created if needed).

    Returns:
        The resolved Path that was written to.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    # -- Build manifest (JSON-serializable metadata) --
    manifest: dict = {
        "version": 2,
        "saved_at": time.time(),
        "model_name": _get_model_name(world_model._embedder),
    }

    # Domains (serialize hierarchy by recording parent names)
    domains_data: list[dict] = []
    for name, dom in world_model._domains.items():
        domains_data.append({
            "name": dom.name,
            "description": dom.description,
            "parent": dom.parent.name if dom.parent else None,
            "concept_names": sorted(dom.concept_names),
        })
    manifest["domains"] = domains_data

    # Concepts (everything except the numpy vectors)
    concepts_data: list[dict] = []
    for name, concept in world_model._concepts.items():
        concepts_data.append({
            "name": concept.name,
            "description": concept.description,
            "domain_names": concept.domain_names,
            "metadata": concept.metadata,
        })
    manifest["concepts"] = concepts_data

    # Drift history
    drift_data: list[dict] = []
    if hasattr(world_model, "_drift_history"):
        for record in world_model._drift_history:
            drift_data.append({
                "concept": record["concept"],
                "domain": record["domain"],
                "timestamp": record["timestamp"],
                "magnitude": record["magnitude"],
                "event": record.get("event", ""),
            })
    manifest["drift_history"] = drift_data

    # Write manifest
    with open(path / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # -- Save all vectors to a single .npz file --
    arrays: dict[str, np.ndarray] = {}

    # Base embeddings
    for cname, concept in world_model._concepts.items():
        arrays[f"base:{cname}"] = concept.base_embedding

    # Domain-conditioned embeddings from the store layers
    for layer_key, layer_vecs in world_model._store._layers.items():
        if layer_key == "__base__":
            continue
        for cname, vec in layer_vecs.items():
            arrays[f"{layer_key}:{cname}"] = vec

    np.savez_compressed(path / "embeddings.npz", **arrays)

    return path


def load(path: str | Path, model_name: str | None = None) -> WorldModel:
    """Deserialize a WorldModel from disk.

    Reconstructs domains, concepts, and all cached embeddings from
    the saved files.  The embedding model is loaded if model_name is
    provided or was recorded in the manifest; otherwise a lazy
    placeholder is used (queries that need new embeddings will fail
    until a model is loaded).

    Args:
        path: Directory containing manifest.json and embeddings.npz.
        model_name: Override the embedding model name.  If None, uses
            the model recorded at save time.

    Returns:
        A fully reconstructed WorldModel.
    """
    from .model import WorldModel as WM
    from .concept import Concept
    from .domain import Domain

    path = Path(path)

    with open(path / "manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    # Determine embedding model
    saved_model = manifest.get("model_name", "all-MiniLM-L6-v2")
    effective_model = model_name or saved_model
    wm = WM(model_name=effective_model)

    # Flag when loading with a different model than what was saved
    if model_name and model_name != saved_model:
        wm._needs_reembed = True
        wm._saved_model_name = saved_model

    # Load vectors
    npz = np.load(path / "embeddings.npz")

    # Reconstruct domains (must respect parent ordering)
    # First pass: create all domains without parents
    domain_parents: dict[str, str | None] = {}
    for dd in manifest["domains"]:
        domain_parents[dd["name"]] = dd["parent"]
        dom = Domain(
            name=dd["name"],
            description=dd["description"],
            concept_names=set(dd["concept_names"]),
        )
        wm._domains[dd["name"]] = dom

    # Second pass: wire up parent-child relationships
    for dname, parent_name in domain_parents.items():
        if parent_name is not None:
            parent_dom = wm._domains[parent_name]
            child_dom = wm._domains[dname]
            child_dom.parent = parent_dom
            if child_dom not in parent_dom.children:
                parent_dom.children.append(child_dom)

    # Reconstruct concepts
    for cd in manifest["concepts"]:
        base_key = f"base:{cd['name']}"
        base_vec = npz[base_key] if base_key in npz else None

        if base_vec is None:
            continue

        concept = Concept(
            name=cd["name"],
            description=cd["description"],
            base_embedding=base_vec,
            domain_names=cd["domain_names"],
            metadata=cd.get("metadata", {}),
        )
        wm._concepts[cd["name"]] = concept
        wm._store.add(cd["name"], base_vec, layer="__base__")

    # Reconstruct domain layers in the store
    for key in npz.files:
        if key.startswith("domain:"):
            # key format: "domain:traffic:red"
            parts = key.split(":", 2)  # ["domain", "traffic", "red"]
            if len(parts) == 3:
                layer = f"domain:{parts[1]}"
                cname = parts[2]
                vec = npz[key]
                wm._store.add(cname, vec, layer=layer)
                # Also cache on the concept object
                if cname in wm._concepts:
                    wm._concepts[cname].set_context_embedding(parts[1], vec)

    # Reconstruct drift history
    if manifest.get("drift_history"):
        wm._drift_history = manifest["drift_history"]

    return wm
