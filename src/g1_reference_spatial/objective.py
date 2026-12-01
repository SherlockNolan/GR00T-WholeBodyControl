"""Compatibility name for the single active shared GR00T Spatial objective.

The former independent objective is retired. Its separate within/cross-query
loss construction must not be selected by a backbone adapter.
"""

from .rtc_shared.reference import ReferenceSpatialActionHead

CameraSpatialObjective = ReferenceSpatialActionHead
