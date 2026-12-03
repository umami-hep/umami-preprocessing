from __future__ import annotations

import dataclasses
import functools
import logging as log
import subprocess
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from dotmap import DotMap
from ftag import Cuts, Extended_Flavours, Flavours
from ftag.git_check import get_git_hash
from ftag.labels import LabelContainer
from ftag.track_selector import TrackSelector
from ftag.transform import Transform
from yamlinclude import YamlIncludeConstructor

from upp import __version__
from upp.classes.components import Components
from upp.classes.plotting_config import PlottingConfig
from upp.classes.resampling_config import ResamplingConfig
from upp.classes.reweight_config import ReweightConfig
from upp.classes.variable_config import VariableConfig
from upp.utils.tools import path_append


class IncludeConstructor(YamlIncludeConstructor):
    """Resolve `!include` next to the loaded config first, then in the package config dir."""

    config_dir: Path | None = None

    def load(self, loader: yaml.SafeLoader, pathname: str, *args: Any, **kwargs: Any) -> Any:
        """Load the included file.

        Parameters
        ----------
        loader : yaml.SafeLoader
            Instance of the PyYAML loader class.
        pathname : str
            Path of the included file as given in the config.
        *args : Any
            Further arguments passed to `YamlIncludeConstructor.load`.
        **kwargs : Any
            Further keyword arguments passed to `YamlIncludeConstructor.load`.

        Returns
        -------
        Any
            Content of the included file.
        """
        if self.config_dir is not None and (self.config_dir / pathname).is_file():
            pathname = str((self.config_dir / pathname).resolve())
        return super().load(loader, pathname, *args, **kwargs)


# support inclusion of yaml files next to the config or in the package config dir
INCLUDE_CONSTRUCTOR = IncludeConstructor.add_to_loader_class(
    loader_class=yaml.SafeLoader, base_dir=Path(__file__).parent.parent / "configs"
)


Split = Literal["train", "val", "test"]

# Deprecated config keys mapped to their generalised (object-agnostic) names.
# Old configs keep working: the keys are remapped on load (see from_file).
LEGACY_KEY_MAP = {
    "jets_name": "global_name",
    "num_jets": "num_global_objects",
    "num_jets_val": "num_global_objects_val",
    "num_jets_test": "num_global_objects_test",
    "num_jets_estimate": "num_global_objects_estimate",
    "num_jets_estimate_available": "num_global_objects_estimate_available",
    "num_jets_estimate_hist": "num_global_objects_estimate_hist",
    "num_jets_estimate_norm": "num_global_objects_estimate_norm",
    "num_jets_estimate_plotting": "num_global_objects_estimate_plotting",
    "num_jets_per_output_file": "num_global_objects_per_output_file",
    "num_jets_plotting": "num_global_objects_plotting",
    "show_num_jets": "show_num_global_objects",
    "equal_jets": "equal_global_objects",
    "flavours": "classes",
    "flavour_config": "class_config",
    "flavour_category": "class_category",
}


def _rename_legacy_keys(obj, found: set[str]):
    """Recursively rename deprecated object-named config keys to their new names."""
    if isinstance(obj, dict):
        out = {}
        for key, value in obj.items():
            if key in LEGACY_KEY_MAP:
                found.add(key)
                key = LEGACY_KEY_MAP[key]
            out[key] = _rename_legacy_keys(value, found)
        return out
    if isinstance(obj, list):
        return [_rename_legacy_keys(value, found) for value in obj]
    return obj


@dataclass
class PreprocessingConfig:
    """
    Global options for the preprocessing.

    These options are specified in the config file
    under the `global:` key. They are passed as kwargs to PreprocessingConfig.
    The config file is also copied to the output directory.

    For example:
    ```yaml
    global:
        global_name: objects
        batch_size: 1_000_000
        num_global_objects_estimate: 5_000_000
        base_dir: /my/stuff/
        ntuple_dir: h5-inputs # resolved path: /my/stuff/h5-inputs/
    ```

    Attributes
    ----------
    config_path : Path
        Path to the config yaml file that is used. Does not need to be set in config.
    split : Split
        For which part the preprocessing is run. Either train, val or test. This needs
        to be set as a command line argument when running the programm. Does not need
        to be set in config.
    config : dict
        Dict with the loaded config. Does not need to be set in config.
    base_dir : Path
        Base directory for all other paths.
    ntuple_dir : Path, optional
        Directory containing the input h5 ntuples. If a relative path is given, it is
        interpreted as relative to base_dir. By default Path("ntuples")
    components_dir : Path, optional
        Directory for intermediate component files. If a relative path is given, it is
        interpreted as relative to base_dir. By default Path("components")
    out_dir : Path, optional
        Directory for output files. If a relative path is given, it is interpreted as
        relative to base_dir. By default Path("output")
    out_fname : Path, optional
        Filename stem for the output files. By default Path("pp_output.h5")
    batch_size : int, optional
        Batch size for the preprocessing. For each batch select
        `sampling_fraction*batch_size_after_cuts`. It is recommended to choose high batch sizes
        especially to the `countup` method to achive best agreement of target and resampled
        distributions. By default 100_000
    num_global_objects_estimate : int, optional
        Any of the further four arguments that are not specified will default to this value.
        Is equal to 1_000_000 by default.
    num_global_objects_estimate_available : int | None, optional
        A sabsample taken from the whole sample to estimate the number of objects after the cuts.
        Please keep this number high in order to not get poisson error of more then 5%.
        If time allows you can use -1 to get a precise number of objects and not just an estimate
        although it will be slow for large datasets.
        Is equal to num_global_objects_estimate by default, but never less than 1_000_000.
    num_global_objects_estimate_hist : int | None, optional
        Number of objects of each flavour that are used to construct histograms for probability
        density function estimation. Larger numbers give a better quality estmate of the pdfs.
        Is equal to num_global_objects_estimate by default.
    num_global_objects_estimate_norm : int | None, optional
        Number of objects of each flavour that are used to estimate shifting and scaling during
        normalisation step. Larger numbers give a better quality estmates.
        Is equal to num_global_objects_estimate by default.
    num_global_objects_estimate_plotting : int | None, optional
        Number of objects of each flavour used for plotting the initial and the final resampling
        variable distributions. Larger numbers give a better estimate of the full distributions.
        Is equal to num_global_objects_estimate by default.
    merge_test_samples : bool, optional
        Merge the test samples of the different processes into one file. By default False.
    global_name : str, optional
        Name of the global (per-object) dataset in the input file, e.g. the objects.
        By default "jets".
    class_config : Path | None, optional
        Path to a custom class-definition yaml, used instead of the flavour labels
        bundled with atlas-ftag-tools. This lets the framework classify any object type,
        not just jets. The file is a list of class dicts with keys ``name``, ``label``,
        ``cuts``, ``colour`` and ``category`` (plus an optional ``_px`` probability name);
        the ``classes`` listed per component must match the ``name`` entries here. A
        relative path is resolved against ``base_dir``. Takes precedence over
        ``class_category``. By default None
    class_category : str, optional
        Class categories that are to be used from the atlas-ftag-tools bundled labels.
        By default, the "standard" (non-extended) labels are loaded. The extended labels
        can be used by setting this value to "extended". By default "standard". To use
        this option, class_config must be None.
    num_global_objects_per_output_file : int | None, optional
        Number of objects per final output file. If the number of total objects is larger
        than this number, the final h5 output files are splitted in multiple smaller
        files with this number of objects per file. By default None which produces one
        huge output file.
    skip_checks : bool, optional
        Skip checks for the input files. This is used for grid submission
    skip_config_copy : bool, optional
        Decide, if the config copying is skipped or not. By default False
    skip_auto_counts : bool, optional
        Skip solving the object counts of components which are set to `auto`. This is
        used by the tool which creates the estimate they are solved from. By default False
    vds_dir : Path | None, optional
        Directory name for creation of virtual datasets. By default None
        If none is given, virtual datasets is created next to input ntuples
    """

    config_path: Path
    split: Split
    config: dict
    base_dir: Path
    ntuple_dir: Path = Path("ntuples")
    components_dir: Path = Path("components")
    out_dir: Path = Path("output")
    out_fname: Path = Path("pp_output.h5")
    batch_size: int = 100_000
    num_global_objects_estimate: int = 1_000_000
    num_global_objects_estimate_available: int | None = None
    num_global_objects_estimate_hist: int | None = None
    num_global_objects_estimate_norm: int | None = None
    num_global_objects_estimate_plotting: int | None = None
    merge_test_samples: bool = False
    global_name: str = "jets"
    class_config: Path | None = None
    class_category: str = "standard"
    num_global_objects_per_output_file: int | None = None
    skip_checks: bool = False
    skip_config_copy: bool = False
    skip_auto_counts: bool = False
    vds_dir: Path | None = None

    def __post_init__(self):
        # postprocess paths
        if self.num_global_objects_estimate_available is None:
            self.num_global_objects_estimate_available = max(
                self.num_global_objects_estimate, int(1e6)
            )
        if self.num_global_objects_estimate_hist is None:
            self.num_global_objects_estimate_hist = self.num_global_objects_estimate
        if self.num_global_objects_estimate_norm is None:
            self.num_global_objects_estimate_norm = self.num_global_objects_estimate
        if self.num_global_objects_estimate_plotting is None:
            self.num_global_objects_estimate_plotting = self.num_global_objects_estimate

        # These are numbers of objects to read, so they have to be positive. Only
        # num_global_objects_estimate_available also accepts -1, which counts exactly.
        for name in ("hist", "norm", "plotting"):
            if (num := getattr(self, f"num_global_objects_estimate_{name}")) <= 0:
                raise ValueError(
                    f"num_global_objects_estimate_{name} has to be positive, got {num}. It "
                    "falls back to num_global_objects_estimate, so check that one as well."
                )

        for field in dataclasses.fields(self):
            if field.type == "Path" and field.name != "out_fname" and field.name != "base_dir":
                setattr(self, field.name, self.get_path(Path(getattr(self, field.name))))
        # vds_dir is optional (Path | None), so the loop above skips it; resolve it here
        if self.vds_dir is not None:
            self.vds_dir = self.get_path(Path(self.vds_dir))
        # class_config is optional (Path | None) and also skipped above; resolve it too
        if self.class_config is not None:
            self.class_config = self.get_path(Path(self.class_config))
        if not self.ntuple_dir.exists() and not self.skip_checks:
            raise FileNotFoundError(f"Path {self.ntuple_dir} does not exist")
        self.components_dir = self.components_dir / self.split
        self.out_fname = self.out_dir / path_append(self.out_fname, self.split)
        # Define the content of the flavour label container
        if self.class_config:
            self.flavour_cont = LabelContainer.from_yaml(
                yaml_path=self.class_config,
            )

        elif self.class_category == "standard":
            self.flavour_cont = Flavours

        elif self.class_category == "extended":
            self.flavour_cont = Extended_Flavours

        else:
            raise ValueError(
                f"class_category {self.class_category} is not supported in the default "
                "flavours! If you want to use your own class config yaml file, please "
                "provide class_config!"
            )
        # configure classes
        if sampl_cfg := self.config.get("resampling", None):
            sampl_cfg = copy(sampl_cfg)
            if self.is_test:
                sampl_cfg["method"] = None
            self.sampl_cfg = ResamplingConfig(**sampl_cfg)
        else:
            self.sampl_cfg = None

        self.components = Components.from_config(self)

        # get track selectors and the cut on the number of constituents
        vc = self.config["variables"]
        selectors = {}
        max_constituents = {}
        for name, groups in vc.items():
            if selection := groups.get("selection", None):
                selectors[name] = TrackSelector(Cuts.from_list(selection))
            if (n_max := groups.get("max_constituents", None)) is not None:
                max_constituents[name] = n_max
                log.info(f"Keeping only the first {n_max} constituents per object for '{name}'")

        # configure variables
        self.variables = VariableConfig(
            self.config["variables"],
            self.global_name,
            self.is_test,
            selectors,
            max_constituents,
        )
        if self.sampl_cfg is not None and self.sampl_cfg.variables:
            self.variables = self.variables.add_global_vars(
                list(self.config["resampling"]["variables"].keys()), "labels"
            )
        self.transform = (
            Transform(**self.config["transform"]) if "transform" in self.config else None
        )

        self.rw_config = (
            ReweightConfig(
                **self.config["reweighting"],
            )
            if "reweighting" in self.config
            else None
        )
        self.plotting = PlottingConfig(**self.config.get("plotting", {}))
        if self.plotting.num_global_objects_plotting is None:
            self.plotting.num_global_objects_plotting = self.num_global_objects_estimate_plotting

        # reproducibility
        try:
            self.git_hash = get_git_hash(Path(__file__).parent)
        except (OSError, subprocess.CalledProcessError):
            log.warning(
                "Could not determine the git hash (is git installed and on PATH?); "
                "using the UPP version for reproducibility metadata instead."
            )
            self.git_hash = None
        if self.git_hash is None:
            self.git_hash = __version__
        self.config["upp_hash"] = self.git_hash

        # copy config
        if not self.skip_config_copy:
            self.copy_config()

    @classmethod
    def from_file(
        cls,
        config_path: Path,
        split: Split,
        skip_checks: bool = False,
        skip_config_copy: bool = False,
        skip_auto_counts: bool = False,
    ):
        if not config_path.exists():
            raise FileNotFoundError(f"{config_path} does not exist - check your --config arg")
        INCLUDE_CONSTRUCTOR.config_dir = config_path.parent
        with open(config_path) as file:
            config = yaml.safe_load(file)
            legacy: set[str] = set()
            config = _rename_legacy_keys(config, legacy)
            if legacy:
                log.warning(
                    "Deprecated object-named config keys %s were remapped to their "
                    "global-object names; please update your config.",
                    sorted(legacy),
                )
            return cls(
                config_path=config_path,
                split=split,
                config=config,
                skip_config_copy=skip_config_copy,
                skip_auto_counts=skip_auto_counts,
                **config["global"],
                skip_checks=skip_checks,
            )

    def get_path(self, path: Path):
        return path if path.is_absolute() else (self.base_dir / path).absolute()

    @property
    def is_test(self):
        return self.split == "test"

    @property
    def skip_resampling(self) -> bool:
        """Return whether resampling is disabled (no block, or method none).

        Returns
        -------
        bool
            ``True`` if resampling should be skipped.
        """
        return self.sampl_cfg is None or self.sampl_cfg.method in (None, "none")

    @property
    def resampling_method(self) -> str:
        """Resampling method recorded in the output metadata ("none" if skipped).

        Returns
        -------
        str
            The resampling method (e.g. ``"pdf"``/``"countup"``), or ``"none"``.
        """
        if self.skip_resampling:
            return "none"
        return self.sampl_cfg.method

    @functools.cached_property
    def global_cuts(self):
        cuts_list = self.config["global_cuts"].get("common", [])
        cuts_list += self.config["global_cuts"][self.split]
        if not self.is_test and self.config.get("resampling", None) is not None:
            for resampling_var, cfg in self.config["resampling"].get("variables", {}).items():
                cuts_list.append([resampling_var, ">", cfg["bins"][0][0]])
                cuts_list.append([resampling_var, "<", cfg["bins"][-1][1]])
        return Cuts.from_list(cuts_list)

    def copy_config(self, suffix: str | None = None, out_dir: str | Path | None = None) -> None:
        """Copy the configuration file to a new location with an optional suffix and out directory.

        Parameters
        ----------
        suffix : str | None, optional
            A suffix to append to the configuration file name. If None, the current
            `self.split` value will be used as the suffix (default is None).

        out_dir : str | Path | None, optional
            The output directory where the copied configuration file will be saved.
            If None, the current `self.out_dir` value will be used as the output directory
            (default is None).
        """
        if suffix is None:
            suffix = self.split
        if out_dir is None:
            out_dir = self.out_dir
        copy_config_path = out_dir / path_append(Path(self.config_path.name), suffix)
        log.info(f"Copying config to {copy_config_path}")
        copy_config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(copy_config_path, "w") as file:
            yaml.dump(self.config, file, sort_keys=False)

    def get_umami_general(self) -> DotMap:
        """
        Return the arguments to be fed into GeneralSettings class in umami.

        Notes
        -----
        This function provides a workaround to avoid importing 'umami' in 'upp'.
        Instead, all 'umami' class initialization is
        performed in 'umami' code, and the resulting objects are passed to 'upp' if needed.

        Returns
        -------
        DotMap
            An instance of 'umami.preprocessing_tools.configuration.GeneralSettings'
            class configured with the
            necessary parameters.
        """
        self.config["umami"]["general"].update({"outfile_name": str(self.out_fname)})
        return DotMap(
            self.config["umami"]["general"],
            _dynamic=False,
        )

    def mimic_umami_config(self, general: Any) -> PreprocessingConfig:
        """Make the config mimic the umami config structure and behaviour.

        Parameters
        ----------
        general : Any
            first initialised in umami.preprocessing_tools.configuration.Configuration
            class in umami using get_umami_general() for arguments
            then feed it into mimic_umami_config() to get the rest of the config
            mimiking the umami config structure and behaviour

        Returns
        -------
        PreprocessingConfig
            Mimicing PreprocessingConfig instance
        """
        self.general = general
        self.sampling = DotMap(self.config["umami"]["sampling"], _dynamic=False)
        self.sampling.class_labels = [flav.name for flav in self.components.flavours]
        if self.config["umami"].get("parameters", None) is not None:
            self.parameters = self.config["umami"]["parameters"]
        else:
            self.parameters = {}
            self.parameters[""] = self.out_dir
            self.parameters[""] = self.out_dir
        if self.config["umami"].get("convert_to_tfrecord", None) is not None:
            self.general.convert_to_tfrecord = self.config["umami"]["convert_to_tfrecord"]
        return self

    def get_file_name(self, option: str) -> Path | str:
        """Mimics the 'get_file_name()' function in PreprocessingConfig class in umami.

        Parameters
        ----------
        option : str
            The option specifying the desired file name:
            - 'resampled': Returns the current output file name.
            - 'resampled_scaled_shuffled': Returns a modified file name based on the
            original output file name with '_resampled_scaled_shuffled' appended.
            This option is used to create a new file name.

        Returns
        -------
        Path | str
            The resulting file name based on the specified 'option'.

        Raises
        ------
        ValueError
            If the option value is not supported
        """
        if option == "resampled":
            return self.out_fname
        elif option == "resampled_scaled_shuffled":
            return (
                str(self.out_fname.parent)
                + "/"
                + self.out_fname.stem
                + "_resampled_scaled_shuffled"
                + self.out_fname.suffix
            )
        else:
            raise ValueError(
                f"Option value {option} is not supported! "
                "Only resampled and resampled_scaled_shuffled are."
            )

    # Static because otherwise config paths end up getting messed up
    @staticmethod
    def get_input_files_with_split_components(config_path):
        """Return a nested dictionary of the form.

        {
            "container_1" : {
                "train_bjets" : list[str] : -> which are cuts
                "test_bjets" : list[str] : -> which are cuts
                ...
                "test_cjets" : list[str] : -> which are cuts

            },
            "container_2" : ...
        }
        which represents all splits and components to be run for each input container
        """
        containers_with_splits = {}

        for split in ["train", "val", "test"]:
            split_config = PreprocessingConfig.from_file(
                config_path, split, skip_checks=True, skip_auto_counts=True
            )

            for component in split_config.components.components:
                for container in component.sample.pattern:
                    if container not in containers_with_splits:
                        containers_with_splits[container] = {}
                    component_cuts = component.cuts
                    containers_with_splits[container][f"{split}_{component.name}"] = component_cuts

        return containers_with_splits
