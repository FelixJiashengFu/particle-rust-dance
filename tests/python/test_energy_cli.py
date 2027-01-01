"""Standalone and packaged entry points, file safety, offline rendering and integrity."""

import csv
import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import _paths
from energy_lab.cli import OUTPUT_FILES, study, verify

EXAMPLES = _paths.TOOLS_DIR / "examples" / "energy"


class EnergyCliTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_four_modes_from_another_directory(self):
        for mode, extra in (
            ("hydrogen", ["--cells", "1"]),
            ("her", []),
            ("battery", ["--project"]),
            ("transport", ["--start", "1", "--stop", "4"]),
        ):
            with self.subTest(mode=mode):
                src = EXAMPLES / f"{mode}.csv"
                out = self.root / mode
                cmd = [sys.executable, str(_paths.TOOLS_DIR / "energy.py"), mode, str(src), "--out", str(out)]
                subprocess.run([*cmd, "--lang", "zh", *extra], cwd=self.root, check=True, capture_output=True)
                verify(out, src)
                result = json.loads((out / "results.json").read_text(encoding="utf-8"))
                self.assertEqual((result["mode"], result["lang"]), (mode, "zh"))
                self.assertTrue(result["synthetic"])
                self.assertEqual({p.name for p in out.iterdir()}, {*OUTPUT_FILES, "SHA256SUMS.txt"})
                text = (out / "index.html").read_text(encoding="utf-8")
                self.assertNotIn("__ENERGY_DATA__", text)
                embedded = text.split('type="application/json">')[1].split("</script>")[0]
                self.assertEqual(json.loads(embedded), result)
                self.assertNotIn("<script src=", text)

    def test_csv_and_html_treat_labels_as_data(self):
        hostile = "=1+2</script><script>alert(1)</script>"
        source = self.root / "测量.csv"
        source.write_text(
            "condition,cell_id,cycle,discharge_ah\n" + f"{hostile},α,1,2\n{hostile},α,2,1.9\n",
            encoding="utf-8-sig",
        )
        out = self.root / "new"
        data = study("battery", source, out)
        self.assertEqual(data["cells"][0]["condition"], hostile)
        self.assertNotIn(hostile, (out / "index.html").read_text(encoding="utf-8"))
        with (out / "summary.csv").open(encoding="utf-8-sig") as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(row["condition"], "'" + hostile)
        self.assertEqual(row["eol_cycle"], "")

    def test_fail_closed_for_ambiguous_input(self):
        header = "condition,cell_id,cycle,discharge_ah"
        for data in (header + ",cycle\n", header + "\nA,B,1\n", header + "\nA,B,1,2,3\n", header + "\n\n"):
            source = self.root / "source.csv"
            source.write_text(data, encoding="utf-8")
            with self.assertRaises(ValueError):
                study("battery", source, self.root / "absent")
            self.assertFalse((self.root / "absent").exists())

    def test_verify_and_no_overwrite(self):
        source = EXAMPLES / "battery.csv"
        out = self.root / "new"
        study("battery", source, out)
        with self.assertRaisesRegex(ValueError, "new output"):
            study("battery", source, out)
        with self.assertRaisesRegex(ValueError, "Input checksum"):
            verify(out, EXAMPLES / "hydrogen.csv")
        (out / "summary.csv").write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Study checksum"):
            verify(out)

    def test_verify_accepts_and_checks_hive_study_metadata(self):
        source = EXAMPLES / "battery.csv"
        out = self.root / "bundled"
        study("battery", source, out)
        (out / "manifest.json").write_text('{"schema":"hive-study/2"}\n', encoding="utf-8")
        (out / "ro-crate-metadata.json").write_text("{}\n", encoding="utf-8")
        # Re-seal in sorted order matching native seal_bundle output.
        all_files = sorted((*OUTPUT_FILES, "manifest.json", "ro-crate-metadata.json"))
        lines = [f"{hashlib.sha256((out / name).read_bytes()).hexdigest()}  {name}\n" for name in all_files]
        (out / "SHA256SUMS.txt").write_text("".join(lines), encoding="utf-8")
        verify(out, source)
        (out / "manifest.json").write_text('{"schema":"tampered"}\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Study checksum"):
            verify(out, source)
        (out / "ro-crate-metadata.json").unlink()
        with self.assertRaisesRegex(ValueError, "Missing or unsafe"):
            verify(out, source)

    def test_copied_example_and_new_measurement_are_distinguished(self):
        source = self.root / "examples" / "energy" / "copy.csv"
        source.parent.mkdir(parents=True)
        csv_text = (EXAMPLES / "hydrogen.csv").read_text(encoding="utf-8")
        source.write_text(csv_text, encoding="utf-8-sig", newline="\r\n")
        self.assertTrue(study("hydrogen", source, self.root / "copy")["synthetic"])
        source.write_text(csv_text.replace("Steady", "Trial"), encoding="utf-8")
        self.assertFalse(study("hydrogen", source, self.root / "trial")["synthetic"])

    def test_native_metadata_lines(self):
        source = self.root / "charge.csv"
        source.write_bytes(b"# run 1\n# seed 42\n" + (EXAMPLES / "transport.csv").read_bytes())
        data = study("transport", source, self.root / "report", start=1, stop=4)
        self.assertAlmostEqual(data["fits"][0]["sigma"], 0.4)

    def test_exported_report_html_accessibility_contract(self):
        out = self.root / "a11y"
        study("battery", EXAMPLES / "battery.csv", out)
        html = (out / "index.html").read_text(encoding="utf-8")
        self.assertIn("default-src 'none'", html)
        self.assertIn("border:1px solid #6a8289", html)
        self.assertIn("border-color:#7fa1ab", html)
        self.assertIn(".scroll:focus-visible", html)
        for title in ("detailTitle", "groupTitle"):
            self.assertIn(f'tabindex="0" role="region" aria-labelledby="{title}"', html)
        self.assertIn("#237ac4", html)
        self.assertIn("#ffd37d", html)
        self.assertLess(html.index("</main>"), html.index('<footer id="foot">'))
        self.assertIn('setAttribute("scope","col")', html)
        self.assertIn('setAttribute("aria-labelledby",titleId)', html)
        self.assertIn('<label id="conditionLabel" for="condition">', html)
        self.assertIn('<label id="metricLabel" for="metric">', html)
        self.assertIn('setAttribute("role","status")', html)
        self.assertIn('setAttribute("aria-live","polite")', html)
        self.assertIn('tabindex:"0"', html)
        self.assertIn("chart.onkeydown=", html)
        self.assertIn('langBtn.lang=zh?"en":"zh-CN"', html)
