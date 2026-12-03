from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

from ftag.track_selector import TrackSelector


@dataclass(frozen=True)
class VariableConfig:
    variables: dict[str, dict[str, list[str]]]
    global_name: str = "jets"
    keep_all: bool = False
    selectors: dict[str, TrackSelector] | None = None
    max_constituents: dict[str, int] | None = None

    def __post_init__(self):
        for track_vars in self.tracks.values():
            track_vars["inputs"] = list(dict.fromkeys(track_vars["inputs"] + ["valid"]))
        for name, n_max in (self.max_constituents or {}).items():
            if name == self.global_name or name not in self.variables:
                raise ValueError(
                    f"max_constituents can only be set for constituent groups, not '{name}'"
                )
            if isinstance(n_max, bool) or not isinstance(n_max, int) or n_max < 1:
                raise ValueError(
                    f"max_constituents for '{name}' must be a positive integer, got {n_max!r}"
                )

    def truncate(self, batch: dict) -> dict:
        """Keep only the first ``max_constituents`` constituents of each global object.

        The constituents are kept in the order in which they are stored in the input
        file, so this is only meaningful if the input is sorted (e.g. hits sorted by
        dphi to the jet axis in the TDD). Groups without a ``max_constituents`` setting
        are returned unchanged. The returned arrays are views, nothing is copied.

        Parameters
        ----------
        batch : dict
            Dict with the structured arrays of the different groups

        Returns
        -------
        dict
            Dict with the constituent arrays cut to shape (num_objects, max_constituents)
        """
        if not self.max_constituents:
            return batch
        batch = dict(batch)
        for name, n_max in self.max_constituents.items():
            if name in batch and batch[name].ndim > 1:
                batch[name] = batch[name][:, :n_max]
        return batch

    def truncate_shapes(self, shapes: dict) -> dict:
        """Apply ``max_constituents`` to the output dataset shapes.

        Parameters
        ----------
        shapes : dict
            Dict with the shape of each group, as returned by ``H5Reader.shapes``

        Returns
        -------
        dict
            Dict with the constituent dimension set to ``max_constituents``

        Raises
        ------
        ValueError
            If more constituents are requested than are stored in the input.
        """
        if not self.max_constituents:
            return shapes
        shapes = dict(shapes)
        for name, n_max in self.max_constituents.items():
            if name not in shapes or len(shapes[name]) < 2:
                continue
            n_avail = shapes[name][1]
            if n_max > n_avail:
                raise ValueError(
                    f"max_constituents={n_max} requested for '{name}', but the input only"
                    f" stores {n_avail} per object. Lower the cut or use a dump with more."
                )
            shapes[name] = (shapes[name][0], n_max, *shapes[name][2:])
        return shapes

    def combined(self):
        combined = {}
        for name in self.variables:
            if self.keep_all:
                combined[name] = None
            else:
                combined[name] = self[name]["inputs"] + self[name].get("labels", [])
        return combined

    @property
    def global_objects(self):
        return self[self.global_name]

    @property
    def tracks(self):
        return {name: var for name, var in self.variables.items() if name != self.global_name}

    def add_global_vars(self, variables: list[str], kind: str = "inputs") -> VariableConfig:
        """Return a new VariableConfig instance."""
        vc = VariableConfig(
            deepcopy(self.variables),
            self.global_name,
            self.keep_all,
            self.selectors,
            self.max_constituents,
        )
        vc.global_objects[kind] = list(dict.fromkeys(vc.global_objects[kind] + variables))
        return vc

    def items(self):
        return self.variables.items()

    def keys(self):
        return self.variables.keys()

    def __iter__(self):
        yield from self.variables.keys()

    def __getitem__(self, key):
        return self.variables[key]
