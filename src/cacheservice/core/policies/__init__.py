"""Eviction policy registry.

Policies are looked up by name so a namespace's policy is data, not code: it comes
from a config file, an env var or an API call, and can be changed at runtime. Adding a
sixth policy means adding one module and one registry entry — no ``if`` chain in the
store.
"""

from __future__ import annotations

from cacheservice.core.clock import Clock
from cacheservice.core.policies.base import EvictionPolicy, PolicyOptions, PolicyState
from cacheservice.core.policies.frequency import LFUPolicy
from cacheservice.core.policies.random_policy import RandomPolicy
from cacheservice.core.policies.recency import FIFOPolicy, LRUPolicy
from cacheservice.core.policies.ttl_policy import TTLPolicy
from cacheservice.errors import UnknownPolicyError

POLICIES: dict[str, type[EvictionPolicy]] = {
    LRUPolicy.name: LRUPolicy,
    LFUPolicy.name: LFUPolicy,
    FIFOPolicy.name: FIFOPolicy,
    TTLPolicy.name: TTLPolicy,
    RandomPolicy.name: RandomPolicy,
}

POLICY_NAMES: tuple[str, ...] = tuple(POLICIES)


def create_policy(name: str, options: PolicyOptions, clock: Clock) -> EvictionPolicy:
    """Instantiate a policy by name, raising a 422-mapped error for unknown names."""
    try:
        policy_cls = POLICIES[name]
    except KeyError:
        raise UnknownPolicyError(name, POLICY_NAMES) from None
    return policy_cls(options, clock)


__all__ = [
    "POLICIES",
    "POLICY_NAMES",
    "EvictionPolicy",
    "FIFOPolicy",
    "LFUPolicy",
    "LRUPolicy",
    "PolicyOptions",
    "PolicyState",
    "RandomPolicy",
    "TTLPolicy",
    "create_policy",
]
