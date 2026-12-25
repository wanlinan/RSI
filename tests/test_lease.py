"""Verify wln leases without acquiring devices."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from graph_rsi.devices import lease, quick_devices


class LeaseTest(unittest.TestCase):
    def test_small_allocations_do_not_reserve_the_full_machine(self):
        with tempfile.TemporaryDirectory() as directory, (
            patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="8,9,10,11,12,13,14,15",
                       RSI_WLN_DIES_PER_BOARD="2", RSI_ABBA_WAIT_SECONDS="0")
        ), patch("graph_rsi.devices.Path", side_effect=lambda s: Path(directory) / Path(s).name), (
            patch("graph_rsi.devices.subprocess.check_output",
                  return_value="No running processes found in NPU 4 \nNo running processes found in NPU 5 ")
        ):
            with lease(quick_devices(4)):
                self.assertEqual(len(list(Path(directory).iterdir())), 4)
                with self.assertRaisesRegex(RuntimeError, "设备 8"):
                    with lease(quick_devices(2)):
                        self.fail("duplicate reservation")
            with self.assertRaisesRegex(RuntimeError, "NPU 6"):
                with lease():
                    self.fail("full benchmark must wait for other devices")
            with lease(quick_devices(2)):
                pass

    def test_wait_for_abba_releases_partial_locks(self):
        states = ["NPU busy", "".join(f"No running processes found in NPU {i} \n" for i in range(4, 8))]
        with (tempfile.TemporaryDirectory() as directory,
              patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="8,9,10,11,12,13,14,15",
                         RSI_WLN_DIES_PER_BOARD="2", RSI_ABBA_WAIT_SECONDS="300"),
              patch("graph_rsi.devices.Path", side_effect=lambda s: Path(directory) / Path(s).name),
              patch("graph_rsi.devices.subprocess.check_output", side_effect=states),
              patch("graph_rsi.devices.time.sleep") as delay):
            with lease():
                delay.assert_called_once_with(30)

    def test_external_scheduler_does_not_probe_other_allocations(self):
        with patch.dict(os.environ, RSI_WLN_DIES_PER_BOARD=""), patch(
                "graph_rsi.devices.subprocess.check_output") as call, lease():
            call.assert_not_called()
