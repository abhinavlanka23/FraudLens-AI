"""Centralized module registry for FraudLens AI v1.1.

Owned by Member 3. Maps the five Contract v1.1 intelligence modules in
deterministic registry order to Member 1 and Member 2 adapters.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from backend.schemas import (
    REGISTRY_MODULE_ORDER,
    AnalysisContext,
    ModuleName,
    Submission,
)

AdapterCallable = Callable[[Submission, AnalysisContext], Any]


@dataclass(frozen=True)
class RegisteredModule:
    module_name: ModuleName
    import_path: str
    owner: str
    adapter: Optional[AdapterCallable]
    unavailable_reason: Optional[str] = None

    @property
    def is_available(self) -> bool:
        return self.adapter is not None


_MODULE_SPECS: Dict[ModuleName, tuple[str, str]] = {
    ModuleName.MESSAGE_INTELLIGENCE: ("ml_engine.message_analyzer", "Member 1"),
    ModuleName.SENDER_INTELLIGENCE: ("threat_intelligence.sender_analyzer", "Member 2"),
    ModuleName.TECHNICAL_INTELLIGENCE: ("threat_intelligence.technical_analyzer", "Member 2"),
    ModuleName.BEHAVIOURAL_INTELLIGENCE: ("threat_intelligence.behavioural_analyzer", "Member 2"),
    ModuleName.FINANCIAL_INTELLIGENCE: ("ml_engine.financial_analyzer", "Member 1"),
}


def load_default_registry() -> List[RegisteredModule]:
    """Load all five real intelligence module adapters in deterministic order."""
    registered: List[RegisteredModule] = []
    for mod_name in REGISTRY_MODULE_ORDER:
        import_path, owner = _MODULE_SPECS[mod_name]
        try:
            mod = importlib.import_module(import_path)
            fn = getattr(mod, "analyze", None)
            if not callable(fn):
                registered.append(
                    RegisteredModule(
                        module_name=mod_name,
                        import_path=import_path,
                        owner=owner,
                        adapter=None,
                        unavailable_reason=f"{mod_name.value}: adapter '{import_path}' does not expose callable analyze().",
                    )
                )
            else:
                registered.append(
                    RegisteredModule(
                        module_name=mod_name,
                        import_path=import_path,
                        owner=owner,
                        adapter=fn,
                    )
                )
        except Exception as exc:
            registered.append(
                RegisteredModule(
                    module_name=mod_name,
                    import_path=import_path,
                    owner=owner,
                    adapter=None,
                    unavailable_reason=f"{mod_name.value}: module '{import_path}' unavailable ({type(exc).__name__}).",
                )
            )
    return registered


def build_custom_registry(adapters: Dict[ModuleName, Optional[AdapterCallable]]) -> List[RegisteredModule]:
    """Build a registry from explicit callables (used for isolated testing with stubs)."""
    registered: List[RegisteredModule] = []
    for mod_name in REGISTRY_MODULE_ORDER:
        import_path, owner = _MODULE_SPECS[mod_name]
        fn = adapters.get(mod_name)
        if fn is None:
            registered.append(
                RegisteredModule(
                    module_name=mod_name,
                    import_path=import_path,
                    owner=owner,
                    adapter=None,
                    unavailable_reason=f"{mod_name.value}: implementation unavailable.",
                )
            )
        else:
            registered.append(
                RegisteredModule(
                    module_name=mod_name,
                    import_path=import_path,
                    owner=owner,
                    adapter=fn,
                )
            )
    return registered
