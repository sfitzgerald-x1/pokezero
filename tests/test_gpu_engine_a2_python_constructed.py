"""p_constructed: what the Python view's constructor produced, and the dex it actually consumed (nightly)."""
from types import SimpleNamespace
import unittest


def owner(source=None):
    from pokezero.category_vocab import CategoryVocabulary
    from pokezero.observation import ObservationFeatureMasks
    vocab = CategoryVocabulary(('species:snorlax', 'move:rest'), 4, ())
    env = SimpleNamespace(_belief_set_source=source,
                          config=SimpleNamespace(category_vocab=vocab, feature_masks=ObservationFeatureMasks(),
                                                 node_binary='node'))
    return SimpleNamespace(backend=SimpleNamespace(env=env))


class ConstructedTests(unittest.TestCase):
    def test_fixed_names_nulls_and_refusals_without_a_source_or_a_consumed_dex(self):
        from gpu_engine import a2_python_constructed as C
        record = C.p_constructed(owner())
        self.assertEqual(tuple(record['digests']), C.NAMES)
        for name in ('reader_tables', 'catalog', 'adapter', 'hostfold_law', 'tail', 'pressure_species', 'cb_whitelist'):
            self.assertIsNone(record['digests'][name], name)
        for name in ('vocabulary_rows', 'vocabulary_aliases', 'masks', 'belief_constants'):
            self.assertRegex(record['digests'][name], '^[0-9a-f]{64}$', name)
        self.assertEqual(record['vocabulary_binding']['verdict'], 'REFUSE_VOCABULARY_BINDING')
        self.assertIs(record['vocabulary_verified'], False)
        self.assertEqual(record['dex_root']['verdict'], 'REFUSE_DEX_ROOT')
        self.assertEqual(record['total'], C.p_constructed(owner())['total'])

    def test_the_vocabulary_values_are_the_shared_definitions(self):
        from gpu_engine import a2_digest as D, a2_python_constructed as C
        o = owner()
        record = C.p_constructed(o)
        vocab = o.backend.env.config.category_vocab
        self.assertEqual(record['vocabulary_sha256'], D.vocabulary_sha256(vocab))
        self.assertEqual(record['vocabulary_aliases_sha256'], D.vocabulary_aliases_sha256(vocab))
        self.assertEqual(record['digests']['vocabulary_rows'],
                         D.digest('vocabulary_rows', dict(tokens=tuple(vocab.tokens), extension=None)))

    def test_the_dex_is_recorded_where_it_is_consumed(self):
        from tests._showdown_root import engine_showdown_root   # fails closed without the December checkout
        from gpu_engine import a2_python_constructed as C
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from pokezero import local_showdown as ls
        root = engine_showdown_root()
        C.install_dex_probe()
        o = owner()
        with C.consuming(o):
            dex = ls.load_showdown_dex_cached(root)
        record = C.dex_root(o, registered_root=root)
        self.assertEqual(record['consumption'][0]['id'], id(dex))
        self.assertEqual(record['roots'][0]['path'], str(root.resolve()))
        self.assertEqual(record['roots'][0]['head'], ENGINE_MECHANICS_REVISION)
        self.assertEqual(record['verdict'], 'ok')
        self.assertEqual(C.dex_root(o, registered_root='/nonexistent')['verdict'], 'REFUSE_DEX_ROOT')
        ls.load_showdown_dex_cached(root)                      # outside the owner's context: not attributed
        self.assertEqual(len(C.dex_consumption(o)), 1)


if __name__ == '__main__':
    unittest.main()
