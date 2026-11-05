"""Separator registry: models are looked up by id and opened for a stated purpose.

The purpose is checked against the model's license evidence when the model is opened, so the
editor, worker, API and project format never need to know which model is behind an id.
Replacing a model means registering another `Separator`; nothing downstream changes.
"""

from __future__ import annotations

from collections.abc import Callable

from xsample.separation.engine import Separator, SeparatorInfo
from xsample.separation.rights import Purpose


class LicenseBlocked(Exception):
    def __init__(self, model: str, purpose: str, reasons: list[str]) -> None:
        super().__init__(f"{model} cannot be used for {purpose}: " + "; ".join(reasons))
        self.model = model
        self.purpose = purpose
        self.reasons = reasons


class UnknownModel(KeyError):
    pass


class BackendUnsupported(Exception):
    pass


def purpose_blockers(info: SeparatorInfo, purpose: Purpose) -> list[str]:
    """Why `info` may not be used for `purpose`; empty means allowed.

    The license evidence decides, with one extra rule: a test double is not separation and
    is never publishable, even though it ships no weights that could carry a restriction.
    """
    reasons = list(info.license.blockers(purpose))
    if info.test_double and purpose == "publishing":
        reasons.insert(0, "this is a test double, not a separation model")
    return reasons


# A factory builds the model for one backend ("cpu" or "directml"); the registry has already
# checked that the model declares that backend.
Factory = Callable[[str], Separator]


class SeparatorRegistry:
    def __init__(self) -> None:
        self._factories: dict[str, tuple[SeparatorInfo, Factory]] = {}

    def register(self, info: SeparatorInfo, factory: Factory) -> None:
        if info.id in self._factories:
            raise ValueError(f"separator already registered: {info.id}")
        self._factories[info.id] = (info, factory)

    def info(self, model_id: str) -> SeparatorInfo:
        try:
            return self._factories[model_id][0]
        except KeyError:
            raise UnknownModel(model_id) from None

    def listing(self, *, include_test_doubles: bool = False) -> list[SeparatorInfo]:
        infos = [i for i, _ in self._factories.values()]
        return sorted(
            (i for i in infos if include_test_doubles or not i.test_double), key=lambda i: i.id
        )

    def open(self, model_id: str, purpose: Purpose, backend: str = "cpu") -> Separator:
        """Instantiate a model, refusing when its license evidence does not allow `purpose`.

        A backend being available never implies the model runs on it: only backends the model
        declares can be requested, and the caller still verifies the run (adapters.py rules).
        """
        entry = self._factories.get(model_id)
        if entry is None:
            raise UnknownModel(model_id)
        info, factory = entry
        reasons = purpose_blockers(info, purpose)
        if reasons:
            raise LicenseBlocked(model_id, purpose, reasons)
        if backend not in info.backends:
            raise BackendUnsupported(
                f"{model_id} supports {', '.join(info.backends)}, not {backend}"
            )
        return factory(backend)
