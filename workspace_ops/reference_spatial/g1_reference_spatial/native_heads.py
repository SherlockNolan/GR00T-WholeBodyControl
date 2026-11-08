"""Native transformer backbones with the identical admitted RTC forward/loss."""

from .rtc_shared.reference import ReferenceSpatialActionHead


class NativeSpatialHead(ReferenceSpatialActionHead):
    @property
    def native(self):
        return self.model.native

    @property
    def expert(self):
        return self.model.expert

    @property
    def time_mlp_in(self):
        return self.model.time_mlp_in

    @property
    def time_mlp_out(self):
        return self.model.time_mlp_out


class Psi0SpatialHead(NativeSpatialHead):
    pass


class Pi05SpatialHead(NativeSpatialHead):
    pass
