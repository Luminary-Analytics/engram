from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Domain:
    """A scope/context frame in the World Model.

    Domains form a hierarchy. "Science > Biology > Genetics" means
    Genetics is a child of Biology which is a child of Science.
    The context string accumulates up the chain so queries get
    progressively narrower context.
    """

    name: str
    description: str
    parent: Domain | None = None
    children: list[Domain] = field(default_factory=list)
    concept_names: set[str] = field(default_factory=set)

    def context_string(self) -> str:
        """Build the hierarchical context string by walking up to root.

        For domain "Genetics" under "Biology" under "Science":
        -> "science, specifically biology, specifically genetics"

        The "specifically" chaining progressively narrows the semantic
        scope.  When this string is prepended to a concept for
        embedding, deeper domains produce more focused vectors.
        This is the mechanism behind hierarchical zoom -- each level
        adds specificity to the context conditioning.
        """
        chain: list[str] = []
        current: Domain | None = self
        while current is not None:
            chain.append(current.description or current.name)
            current = current.parent
        chain.reverse()

        if len(chain) == 1:
            return chain[0]
        return ", specifically ".join(chain)

    def add_child(self, child: Domain) -> None:
        child.parent = self
        self.children.append(child)

    def all_concept_names(self) -> set[str]:
        """All concept names in this domain and all descendants."""
        names = set(self.concept_names)
        for child in self.children:
            names |= child.all_concept_names()
        return names

    @property
    def depth(self) -> int:
        d = 0
        current = self.parent
        while current is not None:
            d += 1
            current = current.parent
        return d

    def __hash__(self) -> int:
        return hash(self.name)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Domain):
            return self.name == other.name
        return NotImplemented
