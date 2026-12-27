import inspect
import unittest

import main


class BlindTransferTests(unittest.TestCase):
    def test_learning_transition_has_no_goal_fields(self):
        self.assertEqual(
            tuple(main.Transition.__dataclass_fields__),
            ("before", "action", "after"),
        )
        forbidden = {"goal", "reward", "distance", "solved", "success", "failure"}
        parameters = set(inspect.signature(main.learn_mdl_vocabulary).parameters)
        self.assertTrue(parameters.isdisjoint(forbidden))

    def test_dynamics_only_binding_recovers_permutation(self):
        source = main.make_domain("source", main.SOURCE_ACTION_NAMES, 1)
        target = main.make_domain("target", main.TARGET_ACTION_NAMES, 2)
        binding = main.infer_binding(source, target)
        self.assertEqual(binding.accuracy, 1.0)
        self.assertTrue(set(source.actions).isdisjoint(target.actions))

    def test_mdl_compression_charges_dictionary(self):
        motif = (0, 1, 2, 1, 0)
        sequences = tuple(motif * 8 for _ in range(20))
        vocabulary = main.learn_mdl_vocabulary(sequences)
        self.assertGreater(vocabulary.dictionary_tokens, 0)
        self.assertGreater(vocabulary.saved_tokens, 0)

    def test_generated_holdout_is_distinct_and_longer(self):
        source = main.make_domain("source", main.SOURCE_ACTION_NAMES, 3)
        target = main.make_domain("target", main.TARGET_ACTION_NAMES, 4)
        binding = main.infer_binding(source, target)
        traces = main.generate_unlabeled_corpus(source, 5)
        corpus = main.canonicalize_traces(traces, binding.source_action_to_role)
        _, calibration = main.generate_tasks(target, 6, 5, 3, corpus, "cal")
        _, holdout = main.generate_tasks(
            target, 7, 5, 4, tuple(corpus) + tuple(calibration), "hold"
        )
        self.assertTrue(main.validate_integrity(source, target, corpus, calibration, holdout))

    def test_oracle_has_search_headroom(self):
        source = main.make_domain("source", main.SOURCE_ACTION_NAMES, 8)
        target = main.make_domain("target", main.TARGET_ACTION_NAMES, 9)
        binding = main.infer_binding(source, target)
        tasks, _ = main.generate_tasks(target, 10, 4, 4, tuple(), "hold")
        oracle = main.make_oracle_vocabulary(0)
        result = main.evaluate_suite(tasks, binding, oracle)
        self.assertEqual(result.solved, result.total)


if __name__ == "__main__":
    unittest.main()
