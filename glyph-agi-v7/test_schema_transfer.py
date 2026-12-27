import inspect
import unittest

import schema_transfer as schema


class SchemaTransferTests(unittest.TestCase):
    def test_learning_api_has_no_goal_fields(self):
        self.assertEqual(
            tuple(schema.Transition.__dataclass_fields__),
            ("before", "action", "after"),
        )
        forbidden = {"goal", "reward", "distance", "solved", "success", "failure"}
        self.assertTrue(
            set(inspect.signature(schema.learn_schemas).parameters).isdisjoint(forbidden)
        )

    def test_dynamics_binding_recovers_opaque_permutation(self):
        source = schema.make_domain("source", schema.SOURCE_NAMES, 1)
        target = schema.make_domain("target", schema.TARGET_NAMES, 2)
        binding = schema.infer_binding(source, target)
        self.assertEqual(binding.accuracy, 1.0)
        self.assertTrue(set(source.actions).isdisjoint(target.actions))

    def test_canonical_pattern_removes_concrete_roles(self):
        left = (0, 1, 2, 3, 2, 1, 0)
        right = (8, 6, 11, 9, 11, 6, 8)
        self.assertEqual(schema.canonical_pattern(left), schema.canonical_pattern(right))

    def test_source_target_have_no_exact_trigram_overlap(self):
        source = schema.make_domain("source", schema.SOURCE_NAMES, 3)
        target = schema.make_domain("target", schema.TARGET_NAMES, 4)
        binding = schema.infer_binding(source, target)
        traces = schema.generate_source_traces(source, 5)
        source_sequences = schema.canonicalize_traces(traces, binding.source_action_to_role)
        _, targets = schema.generate_tasks(target, 6, 8, 4, source_sequences, "holdout")
        self.assertLess(schema.maximum_exact_overlap(source_sequences, targets), 3)

    def test_oracle_schemas_have_search_headroom(self):
        source = schema.make_domain("source", schema.SOURCE_NAMES, 7)
        target = schema.make_domain("target", schema.TARGET_NAMES, 8)
        binding = schema.infer_binding(source, target)
        tasks, _ = schema.generate_tasks(target, 9, 3, 4, tuple(), "holdout")
        result = schema.evaluate_suite(tasks, binding, schema.oracle_schemas())
        self.assertEqual(result.solved, result.total)

    def test_context_independence_penalizes_boundary_artifact(self):
        source = schema.make_domain("source", schema.SOURCE_NAMES, 10_000)
        target = schema.make_domain("target", schema.TARGET_NAMES, 20_000)
        binding = schema.infer_binding(source, target)
        traces = schema.generate_source_traces(source, 30_000)
        sequences = schema.canonicalize_traces(traces, binding.source_action_to_role)
        counts, boundaries = schema.schema_statistics(sequences)
        artifact = (0, 1, 2, 3, 1, 0, 2)
        true_entropies = [schema.entropy(boundaries[p]) for p in schema.SCHEMA_TEMPLATES]
        self.assertLess(schema.entropy(boundaries[artifact]), min(true_entropies))

    def test_two_part_mdl_miner_reduces_bit_cost(self):
        source = schema.make_domain("source", schema.SOURCE_NAMES, 10_000)
        target = schema.make_domain("target", schema.TARGET_NAMES, 20_000)
        binding = schema.infer_binding(source, target)
        traces = schema.generate_source_traces(source, 30_000)
        sequences = schema.canonicalize_traces(traces, binding.source_action_to_role)
        vocab = schema.learn_two_part_mdl_schemas(sequences)
        self.assertGreater(vocab.saved_tokens, 0)
        self.assertEqual(len(vocab.patterns), schema.SCHEMA_COUNT)


if __name__ == "__main__":
    unittest.main()
