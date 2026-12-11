import unittest
from unittest.mock import patch

from pokezero.serving_gc import freeze_after_warmup


class ServingGCTests(unittest.TestCase):
    def test_only_a_successfully_warmed_process_freezes(self):
        events = []
        value = object()

        @freeze_after_warmup
        def warm(ready):
            events.append('warm')
            if not ready:
                raise ValueError('warmup failed')
            return value

        with patch('pokezero.serving_gc.gc.collect', side_effect=lambda: events.append('collect')), \
             patch('pokezero.serving_gc.gc.freeze', side_effect=lambda: events.append('freeze')):
            with self.assertRaisesRegex(ValueError, 'warmup failed'):
                warm(False)
            self.assertIs(warm(True), value)
        self.assertEqual(events, ['warm', 'warm', 'collect', 'freeze'])
