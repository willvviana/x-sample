"""License evidence for separation models and the publishing policy built on it.

Owner policy (2026-11-05): never assume a model's weights are commercially licensed, never use
research-only or license-uncertain weights in commercial publishing workflows, and keep
research evaluation of such weights segregated from production. A repository's code license
says nothing about its weights, so the two are recorded separately and every claim carries
its evidence.

Rights are three-valued on purpose. `CONFIRMED` needs a primary source (the publisher's own
license text or statement). A mirror's claim, a model-card tag that was later removed, or
silence is `UNRESOLVED`, never `CONFIRMED`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any, Literal


class Rights(StrEnum):
    CONFIRMED = "confirmed"  # granted, by a primary source
    UNRESOLVED = "unresolved"  # silent, contradictory, or only second-hand
    RESTRICTED = "restricted"  # explicitly limited (for example non-commercial)


class Clearance(StrEnum):
    CLEARED = "cleared"  # every aspect confirmed
    UNRESOLVED = "unresolved"  # at least one aspect not confirmed, none restricted
    RESTRICTED = "restricted"  # at least one aspect explicitly restricted


Purpose = Literal["local_edit", "research_eval", "publishing"]


@dataclass(frozen=True)
class LicenseEvidence:
    """What is known about a model's rights, and where that knowledge comes from."""

    model: str
    code_license: str  # "MIT", "none stated", ...
    weights_license: Rights  # is there a grant for the weights themselves?
    commercial_use: Rights
    redistribution: Rights
    training_data: Rights  # are the training data rights known and compatible?
    outputs: Rights  # does the license address generated outputs? (informational)
    checked_on: str  # ISO date of the evidence review
    sources: tuple[str, ...] = ()
    notes: str = ""
    # An explicit, dated owner decision that accepts the remaining risk for one purpose.
    # It never turns an explicit restriction into permission.
    owner_waivers: tuple[str, ...] = field(default=())  # purposes, e.g. ("local_edit",)

    def aspects(self) -> dict[str, Rights]:
        return {
            "weights_license": self.weights_license,
            "commercial_use": self.commercial_use,
            "training_data": self.training_data,
        }

    @property
    def clearance(self) -> Clearance:
        values = self.aspects().values()
        if Rights.RESTRICTED in values:
            return Clearance.RESTRICTED
        if all(v is Rights.CONFIRMED for v in values):
            return Clearance.CLEARED
        return Clearance.UNRESOLVED

    def blockers(self, purpose: Purpose) -> list[str]:
        """Reasons `purpose` is not allowed; an empty list means allowed."""
        if purpose == "publishing":
            return self._publishing_blockers()
        if purpose == "research_eval":
            # Research use of unresolved or non-commercial weights is possible, but it needs a
            # separate, recorded owner approval and must stay out of production.
            if self.clearance is Clearance.CLEARED or "research_eval" in self.owner_waivers:
                return []
            return ["research evaluation needs a recorded owner approval for this model"]
        if purpose == "local_edit":
            if self.clearance is Clearance.CLEARED or "local_edit" in self.owner_waivers:
                return []
            return ["local use of this model needs a recorded owner decision on its license"]
        raise ValueError(f"unknown purpose: {purpose}")

    def _publishing_blockers(self) -> list[str]:
        # Publishing is never waived: only confirmed rights allow it.
        reasons: list[str] = []
        for name, value in self.aspects().items():
            if value is Rights.RESTRICTED:
                reasons.append(f"{name} is restricted")
            elif value is Rights.UNRESOLVED:
                reasons.append(f"{name} is not confirmed")
        if self.outputs is Rights.RESTRICTED:
            reasons.append("the license restricts generated outputs")
        return reasons

    def allows(self, purpose: Purpose) -> bool:
        return not self.blockers(purpose)

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["clearance"] = self.clearance.value
        return data

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> LicenseEvidence:
        return cls(
            model=str(data["model"]),
            code_license=str(data["code_license"]),
            weights_license=Rights(data["weights_license"]),
            commercial_use=Rights(data["commercial_use"]),
            redistribution=Rights(data["redistribution"]),
            training_data=Rights(data["training_data"]),
            outputs=Rights(data["outputs"]),
            checked_on=str(data["checked_on"]),
            sources=tuple(data.get("sources", ())),
            notes=str(data.get("notes", "")),
            owner_waivers=tuple(data.get("owner_waivers", ())),
        )


# Models that ship no weights (our own code, test doubles) have nothing to license.
def no_weights(model: str, checked_on: str) -> LicenseEvidence:
    return LicenseEvidence(
        model=model,
        code_license="project code",
        weights_license=Rights.CONFIRMED,
        commercial_use=Rights.CONFIRMED,
        redistribution=Rights.CONFIRMED,
        training_data=Rights.CONFIRMED,
        outputs=Rights.CONFIRMED,
        checked_on=checked_on,
        notes="no learned weights and no training data",
    )
