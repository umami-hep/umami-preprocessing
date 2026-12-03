from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml
from ftag import get_mock_file

from upp.main import main

this_dir = Path(__file__).parent


class TestClass:
    def generate_mock(self, out_file, N=100_000):
        _, f = get_mock_file(num_jets=N, fname=out_file)
        f.close()

    def setup_method(self, method):
        os.makedirs("tmp/upp-tests/integration/temp_workspace/ntuples", exist_ok=True)
        self.generate_mock("tmp/upp-tests/integration/temp_workspace/ntuples/data1.h5")
        self.generate_mock("tmp/upp-tests/integration/temp_workspace/ntuples/data2.h5")
        print(f"setup_method, method: {method.__name__}")

    def teardown_method(self, method):
        subprocess.run(["rm", "-r", "tmp"], check=True)
        print(f"teardown_method, method: {method.__name__}")

    def test_run_prep_lowpt_ttbar_bjets(self):
        args = [
            "--config",
            str(Path(this_dir / "fixtures/test_config_countup.yaml")),
            "--no-resample",
            "--no-merge",
            "--no-norm",
            "--no-plot",
            "--split",
            "train",
            "--component",
            "lowpt_ttbar_ujets",
        ]
        main(args)

    def test_run_prep_error(self):
        args = [
            "--config",
            str(Path(this_dir / "fixtures/test_config_countup.yaml")),
            "--no-resample",
            "--no-merge",
            "--no-norm",
            "--no-plot",
            "--split",
            "train",
            "--component",
            "fail",
        ]

        with pytest.raises(ValueError):
            main(args)

    def test_run_pdf_auto(self):
        args = [
            "--config",
            str(Path(this_dir / "fixtures/test_config_pdf_auto.yaml")),
            "--split",
            "train",
        ]
        main(args)
        args = [
            "--config",
            str(Path(this_dir / "fixtures/test_config_pdf_auto.yaml")),
            "--split",
            "val",
        ]
        main(args)
        args = [
            "--config",
            str(Path(this_dir / "fixtures/test_config_pdf_auto.yaml")),
            "--split",
            "test",
        ]
        main(args)

    def test_run_pdf_upscale(self):
        args = [
            "--config",
            str(Path(this_dir / "fixtures/test_config_pdf_upscaled.yaml")),
            "--no-merge",
            "--no-norm",
            "--no-plot",
            "--split",
            "train",
        ]
        main(args)

    def test_run_countup(self):
        args = [
            "--config",
            str(Path(this_dir / "fixtures/test_config_countup.yaml")),
            "--split",
            "train",
        ]
        main(args)

    def test_run_no_resample(self):
        args = [
            "--config",
            str(Path(this_dir / "fixtures/test_config_no_resample.yaml")),
            "--split",
            "train",
        ]
        main(args)

        fname = "tmp/upp-tests/integration/temp_workspace/test_out/pp_output_train.h5"
        assert os.path.exists(fname)
        with h5py.File(fname, "r") as f:
            jets = f["jets"][:]
            jets_counts = json.loads(f.attrs["jets_counts"])
            assert f.attrs["resampling_method"] == "none"

        # capped components write exactly num_jets; -1 writes all its objects
        assert jets_counts["lowpt_ttbar_bjets"]["num_jets"] == 1_000
        assert jets_counts["lowpt_ttbar_cjets"]["num_jets"] == 1_000
        assert jets_counts["lowpt_ttbar_ujets"]["num_jets"] > 1_000
        assert jets_counts["total"]["num_jets"] == len(jets)

    def test_run_method_none(self):
        args = [
            "--config",
            str(Path(this_dir / "fixtures/test_config_method_none.yaml")),
            "--split",
            "train",
        ]
        main(args)

        fname = "tmp/upp-tests/integration/temp_workspace/test_out/pp_output_train.h5"
        assert os.path.exists(fname)
        with h5py.File(fname, "r") as f:
            jets = f["jets"][:]
            assert f.attrs["resampling_method"] == "none"
        assert len(jets) == 1_000 + 2_000 + 3_000

    def test_run_max_constituents(self):
        config = str(Path(this_dir / "fixtures/test_config_max_constituents.yaml"))
        for split in ["train", "test"]:
            main(["--config", config, "--no-plot", "--split", split])

        ws = Path("tmp/upp-tests/integration/temp_workspace")
        with h5py.File(ws / "ntuples/data1.h5", "r") as f:
            num_in = f["tracks"].shape[1]
        assert num_in > 10

        # train: component files and merged output are cut to the first 10 tracks
        with h5py.File(ws / "components/train/lowpt_ttbar_bjets.h5", "r") as f:
            assert f["tracks"].shape[1:] == (10,)
        with h5py.File(ws / "test_out/pp_output_train.h5", "r") as f:
            assert f["tracks"].shape == (len(f["jets"]), 10)

        # test: all variables are kept, but the cut is still applied
        with h5py.File(ws / "test_out/pp_output_test_ttbar.h5", "r") as f:
            assert f["tracks"].shape == (len(f["jets"]), 10)

    def test_run_max_constituents_too_many(self):
        config = yaml.safe_load(
            Path(this_dir / "fixtures/test_config_max_constituents.yaml").read_text()
        )
        config["variables"]["tracks"]["max_constituents"] = 10_000
        path = Path("tmp/upp-tests/integration/temp_workspace/too_many.yaml")
        path.write_text(yaml.dump(config))
        with pytest.raises(ValueError, match="max_constituents=10000"):
            main(["--config", str(path), "--no-plot", "--split", "train"])

    def test_run_track_selector(self):
        args = [
            "--config",
            str(Path(this_dir / "fixtures/test_config_track_selection.yaml")),
            "--no-plot",
            "--split",
            "train",
        ]
        main(args)

        fname = "tmp/upp-tests/integration/temp_workspace/test_out/pp_output_train.h5"
        assert os.path.exists(fname)
        with h5py.File(fname, "r") as f:
            tracks = f["tracks"][:]
            assert f.attrs["resampling_method"] == "countup"
        assert np.all(tracks[tracks["valid"]]["d0"] < 3.5)

    def test_run_countup_region_lowpt(self):
        args = [
            "--config",
            str(Path(this_dir / "fixtures/test_config_countup.yaml")),
            "--no-merge",
            "--no-norm",
            "--no-plot",
            "--split",
            "train",
            "--region",
            "lowpt",
        ]
        main(args)

    def test_run_countup_component_lowpt_ttbar_cjets(self):
        prep_args = [
            "--config",
            str(Path(this_dir / "fixtures/test_config_countup.yaml")),
            "--no-resample",
            "--no-merge",
            "--no-norm",
            "--no-plot",
            "--split",
            "train",
            "--component",
            "lowpt_ttbar_bjets",
        ]
        main(prep_args)
        resample_args = [
            "--config",
            str(Path(this_dir / "fixtures/test_config_countup.yaml")),
            "--no-merge",
            "--no-norm",
            "--no-plot",
            "--split",
            "train",
            "--region",
            "lowpt",
            "--component",
            "lowpt_ttbar_cjets",
        ]
        main(resample_args)

    def test_run_countup_component_error(self):
        args = [
            "--config",
            str(Path(this_dir / "fixtures/test_config_countup.yaml")),
            "--no-merge",
            "--no-norm",
            "--no-plot",
            "--split",
            "train",
            "--component",
            "lowpt_ttbar_cjets",
        ]

        with pytest.raises(ValueError):
            main(args)

    def test_run_countup_region_error(self):
        args = [
            "--config",
            str(Path(this_dir / "fixtures/test_config_countup.yaml")),
            "--no-merge",
            "--no-norm",
            "--no-plot",
            "--split",
            "train",
            "--region",
            "fail",
        ]

        with pytest.raises(ValueError):
            main(args)

    def test_run_countup_upscaled_error(self):
        args = [
            "--config",
            str(Path(this_dir / "fixtures/test_config_countup_upscaled.yaml")),
            "--no-plot",
            "--split",
            "train",
        ]

        with pytest.raises(ValueError):
            main(args)
