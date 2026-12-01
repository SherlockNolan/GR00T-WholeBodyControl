"""Exactly the same head class for all vision-language backbones."""

from .rtc_shared.reference import ReferenceSpatialActionHead

NativeSpatialHead = ReferenceSpatialActionHead
Psi0SpatialHead = ReferenceSpatialActionHead
Pi05SpatialHead = ReferenceSpatialActionHead
