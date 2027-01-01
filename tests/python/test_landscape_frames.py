"""Representative trajectory indices survive both CSV subsampling and analysis cuts."""

import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import _paths
from landscape_cv import export_cv
from landscape_frames import export_frames, main

SAMPLE = _paths.TOOLS_DIR / "examples" / "landscape"


@unittest.skipUnless(find_spec("MDAnalysis") and find_spec("mdtraj"), "install MDAnalysis and MDTraj")
class LandscapeFrameTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pdb = SAMPLE / "rotors.pdb"
        self.xtc = SAMPLE / "rotors.xtc"
        self.profile = self.root / "landscape.json"
        self.out = self.root / "representatives"

    def write(self, meta, axis, regions):
        doc = dict(
            schema="particle-landscape/1",
            sha256=meta["csv_sha256"],
            metadata=meta,
            selection=dict(first_row=1, last_row=3, first_frame=2, last_frame=6, stride=2),
            surface=dict(count=3, x=axis, y=axis),
            regions=regions,
        )
        self.profile.write_text(json.dumps(doc))
        return doc

    def rotor(self):
        csv = self.root / "strided.csv"
        if not csv.exists():
            export_cv(
                topology=self.pdb,
                trajectory=self.xtc,
                x="1,2,3,4",
                y="2,3,4,5",
                frame_ps=1,
                output=csv,
                stride=2,
                stop=8,
            )
        meta = json.loads((self.root / "strided.csv.json").read_bytes())
        axis = dict(min=-180, max=180, bins=36, periodic=True)
        regions = dict(
            a=dict(x_start=33, x_end=2, y_start=9, y_end=14),
            b=dict(x_start=33, x_end=2, y_start=28, y_end=33),
            frames=dict(a=2, b=4),
            comparison=dict(a={"representative": 0}, b={"representative": 1}),
        )
        return self.write(meta, axis, regions)

    def test_selected_wrapped_rotors_and_untouched_trajectory(self):
        import mdtraj as md

        self.rotor()
        main(
            [
                "--topology",
                str(self.pdb),
                "--trajectory",
                str(self.xtc),
                "--profile",
                str(self.profile),
                "--out",
                str(self.out),
            ]
        )
        report = json.loads((self.out / "frames.json").read_bytes())
        trajectory = md.load_xtc(self.xtc, top=self.pdb)
        for name, index in (("a", 2), ("b", 4)):
            result = report["frames"][name]
            self.assertEqual(result["frame"], index)
            snapshot = md.load_pdb(self.out / result["pdb"])
            self.assertEqual(snapshot.n_atoms, 5)
            self.assertEqual(snapshot.top.n_bonds, 4)
            np.testing.assert_allclose(snapshot.xyz[0], trajectory.xyz[index], rtol=0, atol=0.000051)
        with self.assertRaises(FileExistsError):
            export_frames(self.pdb, self.xtc, self.profile, self.out)

    def test_outside_region_failed_identity_and_missing_frame(self):
        doc = self.rotor()
        doc["regions"]["b"] = doc["regions"]["a"]
        self.profile.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "outside recorded region"):
            export_frames(self.pdb, self.xtc, self.profile, self.out)
        self.assertFalse(self.out.exists())
        doc = self.rotor()
        for index, reason in ((None, "representative"), (5, "does not map")):
            doc["regions"]["frames"]["a"] = index
            self.profile.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, reason):
                export_frames(self.pdb, self.xtc, self.profile, self.out)
            self.assertFalse(self.out.exists())
        for name in ("topology", "trajectory"):
            doc = self.rotor()
            doc["metadata"][name + "_sha256"] = "0" * 64
            self.profile.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, name + " hash"):
                export_frames(self.pdb, self.xtc, self.profile, self.out)

    def test_dcd_trr_minimum_image_and_raw_pdb_positions(self):
        import mdtraj as md

        topology = md.load_pdb(self.pdb).top
        xyz = np.zeros((8, 5, 3))
        xyz[:, 0, 0] = 0.1
        xyz[:, 1, 0] = 1.9
        xyz[:, 2, 0] = 0.3
        xyz[4:, 1, 0] = 0.5
        trajectory = md.Trajectory(
            xyz, topology, unitcell_lengths=np.full((8, 3), 2.0), unitcell_angles=np.full((8, 3), 90.0)
        )
        for suffix in ("trr", "dcd"):
            path = self.root / ("data." + suffix)
            trajectory.save(path)
            meta = export_cv(
                topology=self.pdb,
                trajectory=path,
                x="1,2",
                y="1,3",
                frame_ps=2.0,
                output=self.root / (suffix + ".csv"),
                pbc=True,
                stride=2,
            )
            regions = dict(
                a=dict(x_start=0, x_end=0, y_start=0, y_end=1),
                b=dict(x_start=1, x_end=1, y_start=0, y_end=1),
                frames=dict(a=2, b=6),
                comparison=dict(a={"representative": 0}, b={"representative": 2}),
            )
            self.write(meta, dict(min=0, max=0.6, bins=2, periodic=False), regions)
            out = self.root / suffix
            report = export_frames(self.pdb, path, self.profile, out)
            self.assertAlmostEqual(report["frames"]["a"]["x"], 0.2, places=5)
            self.assertAlmostEqual(report["frames"]["b"]["x"], 0.4, places=5)
            snapshot = md.load_pdb(out / "A.pdb")
            self.assertAlmostEqual(float(snapshot.xyz[0, 1, 0]), 1.9, places=5)
            np.testing.assert_allclose(snapshot.unitcell_lengths[0], 2.0, atol=1e-5)
            self.assertFalse(any("offsets" in p.name for p in self.root.iterdir()))

    def test_single_region_and_single_cell_export_with_extended_xyz(self):
        self.rotor()
        out_a = self.root / "only_a"
        rep_a = export_frames(self.pdb, self.xtc, self.profile, out_a, target="a")
        self.assertEqual(set(rep_a["frames"]), {"a"})
        self.assertTrue((out_a / "A.pdb").is_file())
        self.assertTrue((out_a / "A.xyz").is_file())
        self.assertFalse((out_a / "B.pdb").exists())
        xyz_lines = (out_a / "A.xyz").read_text(encoding="ascii").splitlines()
        self.assertEqual(xyz_lines[0], "5")
        self.assertIn("Properties=species:S:1:pos:R:3", xyz_lines[1])

        out_b = self.root / "only_b"
        rep_b = export_frames(self.pdb, self.xtc, self.profile, out_b, target="b")
        self.assertEqual(set(rep_b["frames"]), {"b"})
        self.assertTrue((out_b / "B.xyz").is_file())

        # Single-cell export verified against recomputed CV bin
        from landscape_frames import _bin

        axis = dict(min=-180, max=180, bins=36, periodic=True)
        cx = _bin(rep_a["frames"]["a"]["x"], axis)
        cy = _bin(rep_a["frames"]["a"]["y"], axis)
        out_cell = self.root / "cell_export"
        rep_cell = export_frames(
            self.pdb,
            self.xtc,
            self.profile,
            out_cell,
            target="cell",
            cell_x=cx,
            cell_y=cy,
            cell_frame=2,
        )
        self.assertEqual(set(rep_cell["frames"]), {"cell"})
        self.assertEqual(rep_cell["frames"]["cell"]["frame"], 2)
        self.assertTrue((out_cell / f"cell_{cx}_{cy}.xyz").is_file())
        with self.assertRaisesRegex(ValueError, "outside recorded region"):
            export_frames(
                self.pdb,
                self.xtc,
                self.profile,
                self.root / "wrong_cell",
                target="cell",
                cell_x=(cx + 10) % 36,
                cell_y=cy,
                cell_frame=2,
            )


class LandscapeXyzUnitTests(unittest.TestCase):
    def test_xyz_writer_formats_species_and_lattice(self):
        from landscape_frames import _xyz

        lines = [
            "ATOM      1  C1  ROT A   1      -0.577   1.428   0.000  1.00  0.00           C  ",
            "ATOM      2  O1  ROT A   1       0.000   0.000   0.000  1.00  0.00           O  ",
        ]
        xyz = np.array([[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]])
        box = np.array([[2.0, 3.0, 4.0]])
        text = _xyz(lines, xyz, box, 7).decode("ascii").splitlines()
        self.assertEqual(text[0], "2")
        self.assertIn(
            'Lattice="20.000000 0.000000 0.000000 0.000000 30.000000 0.000000 0.000000 0.000000 40.000000"',
            text[1],
        )
        self.assertIn('pbc="T T T" frame=7', text[1])
        self.assertTrue(text[2].startswith("C 1.000000 2.000000 3.000000"))
        self.assertTrue(text[3].startswith("O 4.000000 5.000000 6.000000"))
