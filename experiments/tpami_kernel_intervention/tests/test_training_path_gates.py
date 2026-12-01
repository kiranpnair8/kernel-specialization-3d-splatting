import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires CPU PyTorch")
class TrainingPathGateTests(unittest.TestCase):
    def test_report_distinguishes_scheduled_from_actual_topology_change(self):
        from gpu_bounded_training_smoke import passed_topology, topology_counts

        event = dict(iteration=4, before=4, after=4, operations=[])
        self.assertFalse(passed_topology(event, [{"iteration": 5, "changed": True}]))
        event.update(operations=[dict(phase="clone", added=1, removed=0),
                                 dict(phase="split", added=2, removed=1),
                                 dict(phase="final_prune", added=0, removed=1)], after=5)
        self.assertEqual(topology_counts(event), dict(cloned=1, split_children=2, split_parents=1, pruned=1))
        self.assertFalse(passed_topology(event, [{"iteration": 4, "changed": True}]))
        self.assertTrue(passed_topology(event, [{"iteration": 5, "changed": True}]))
        event["after"] = 6
        self.assertFalse(passed_topology(event, [{"iteration": 5, "changed": True}]))

    def test_reference_individual_screen_gradients_on_overlap(self):
        import torch
        from gpu_training_path_validation import activate, gradients, inputs_for_case, training_fixture
        from stage3b_reference import fixed_support_render, projected_terms, radial_alpha

        for beta in (1, 2, 4):
            cfg, initial, target, weights = training_fixture(0)
            cfg = {k: v.double() if torch.is_tensor(v) else v for k, v in cfg.items()}
            cfg["kernel_beta"] = beta
            raw = inputs_for_case(initial, torch.float64, "cpu")
            active_inputs = activate(raw)
            q, opacity, z, _ = projected_terms(cfg, active_inputs)
            mask = radial_alpha(q, opacity, beta) >= 1/255
            self.assertTrue(bool((mask.sum(0) >= 2).any()))
            order = tuple(z.argsort().tolist())

            def shade(args, settings):
                # CPU harness check only. GPU execution uses the real SH evaluator.
                return args["shs"][:, 0] + .5

            def loss(image, target, reference):
                return (image - target).abs().mean()

            output = fixed_support_render(cfg, active_inputs, mask, order, shade)
            results, _ = gradients(output, raw, target, weights, loss, reference=True)
            self.assertTrue(bool((results["rgb"]["means2D"][:, :2].norm(dim=1) > 0).all()))
            self.assertEqual(int(results["depth"]["shs"].count_nonzero()), 0)
            # Perturb just one projected center, keeping projection-dependent
            # covariance and view-depth terms on the original graph.
            shift = torch.zeros_like(raw["means2D"])
            shift[1, 0] = 1e-6
            with torch.no_grad():
                def view_at(screen):
                    return fixed_support_render(cfg, dict(active_inputs, means2D=screen), mask, order, shade)[0]
                numerical = ((view_at(raw["means2D"] + shift) - view_at(raw["means2D"] - shift))
                             * weights[0]).sum() / 2e-6
            torch.testing.assert_close(results["rgb"]["means2D"][1, 0], numerical, atol=1e-6, rtol=1e-5)
