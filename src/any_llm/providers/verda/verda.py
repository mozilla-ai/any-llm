"""Import shim: this provider is a row in the config registry.

It has an ``LLMProvider`` member so the integration matrix runs it, and the
member needs this package; the provider itself is ``any_llm.providers.registry``'s
``verda`` row.
"""

from any_llm.providers.registry import get_registry_provider_class

VerdaProvider = get_registry_provider_class("verda")

__all__ = ["VerdaProvider"]
