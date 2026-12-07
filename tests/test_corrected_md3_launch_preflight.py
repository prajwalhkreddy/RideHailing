"""Bounded launch-blocker reproductions; no model construction or training."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace

class LaunchCompatibilityTests(unittest.TestCase):
    def test_corrected_checkpoint_supports_explicit_multipass_contract(self):
        # Supersedes the reproduced preflight blocker; old migration remains guarded.
        from src.simulation.distance_pricing_checkpoint import restore_hierarchy
        from src.routing.multipass_exposure import MultipassHierarchy
        expected={'online_provenance_sha256':'fixture', 'exposure_version':'MULTIPASS_TRAINING_EXPOSURE_V1'}
        restored=SimpleNamespace(contract=lambda:expected)
        with patch.object(MultipassHierarchy,'restore',return_value=restored) as loader:
            snapshot={'online_provenance':{},'exposure_version':'MULTIPASS_TRAINING_EXPOSURE_V1'}
            self.assertIs(restore_hierarchy(snapshot,expected),restored)
            loader.assert_called_once_with(snapshot)

    def test_current_multipass_initialization_requires_episode_two(self):
        from src.routing.multipass_exposure import MultipassHierarchy
        from src.routing.online_provenance import OnlineHierarchy
        fresh=object.__new__(OnlineHierarchy);fresh.round=0
        with self.assertRaisesRegex(ValueError,'Episode 2 migration'):
            MultipassHierarchy.migrate(fresh)

    def test_legacy_sensitivity_identity_rejected(self):
        from src.pricing.distance_pricing import require_sensitivity_identity
        with self.assertRaisesRegex(ValueError,'Incompatible sensitivity'):
            require_sensitivity_identity({})
