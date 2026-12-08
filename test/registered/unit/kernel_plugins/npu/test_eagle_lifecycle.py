import ast
import pathlib
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import sglang
from sglang.srt.speculative import eagle_megakernel
from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
    EAGLEDraftCudaGraphRunner,
)
from sglang.srt.speculative.eagle_megakernel import init_eagle_draft_runtime
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


class TestEagleLifecycle(unittest.TestCase):
    def test_nextn_binding_provides_the_draft_runtime(self):
        runtime = object()
        npu_binding = NS(role="nextn", draft_runtime=Mock(return_value=runtime))
        worker = NS(draft_runner=NS(npu_binding=npu_binding))
        self.assertIs(init_eagle_draft_runtime(draft_worker=worker), runtime)
        npu_binding.draft_runtime.assert_called_once_with(worker)

    def test_stock_and_nvidia_keep_their_strategy(self):
        worker = NS(draft_runner=NS())
        nvidia = object.__new__(eagle_megakernel.EagleMegakernel)
        for specialized in (None, nvidia):
            with patch.object(
                eagle_megakernel, "init_eagle_megakernel", return_value=specialized
            ) as resolve:
                runtime = init_eagle_draft_runtime(draft_worker=worker)
                resolve.assert_called_once_with(draft_worker=worker)
            self.assertIs(
                runtime, specialized or eagle_megakernel.STOCK_EAGLE_DRAFT_RUNTIME
            )
            self.assertIsNone(
                runtime.replay_draft_graph(
                    runner=Mock(),
                    batch=Mock(),
                    forward_batch=Mock(),
                    can_run_graph=True,
                )
            )

    def test_the_draft_slots_default_to_the_host(self):
        worker = NS(draft_runner=NS())
        nvidia = object.__new__(eagle_megakernel.EagleMegakernel)
        for runtime in (eagle_megakernel.STOCK_EAGLE_DRAFT_RUNTIME, nvidia):
            with self.subTest(runtime=type(runtime).__name__):
                self.assertFalse(
                    runtime.owns_draft_round(
                        runner=Mock(), forward_batch=Mock()
                    )
                )
                stock = Mock(return_value="stock")
                self.assertEqual(
                    runtime.run_draft_step(
                        runner=Mock(), forward_batch=Mock(), stock=stock
                    ),
                    "stock",
                )
                stock.assert_called_once()

    def test_draft_runner_declines_its_graph_for_a_provider_owned_round(self):
        runner = object.__new__(EAGLEDraftCudaGraphRunner)
        forward_batch = Mock()
        runner.draft_runtime = NS(owns_draft_round=Mock(return_value=True))
        self.assertFalse(runner.can_run_graph(forward_batch))
        runner.draft_runtime.owns_draft_round.assert_called_once_with(
            runner=runner, forward_batch=forward_batch
        )

    def test_draft_forward_runs_every_step_through_the_slot(self):
        """draft_forward must reach the model only through run_draft_step's stock."""
        source = (
            pathlib.Path(sglang.__file__).resolve().parent
            / "srt/speculative/eagle_worker_v2.py"
        ).read_text(encoding="utf-8")
        tree = ast.parse(source)
        forward = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "draft_forward"
        )
        parents = {
            child: parent
            for parent in ast.walk(forward)
            for child in ast.iter_child_nodes(parent)
        }
        slot_calls = [
            node
            for node in ast.walk(forward)
            if isinstance(node, ast.Call)
            and ast.unparse(node.func) == "self.draft_runtime.run_draft_step"
        ]
        self.assertEqual(len(slot_calls), 1, "draft_forward must call the step slot")
        stocks = [
            keyword.value
            for call in slot_calls
            for keyword in call.keywords
            if keyword.arg == "stock"
        ]
        self.assertEqual(len(stocks), 1)
        model_calls = [
            node
            for node in ast.walk(forward)
            if isinstance(node, ast.Call)
            and ast.unparse(node.func) == "self.draft_runner.forward"
        ]
        # The only model forward left is the slot's own fallback.
        self.assertEqual(len(model_calls), 1)
        enclosing = model_calls[0]
        while not isinstance(enclosing, ast.Lambda):
            self.assertIsNotNone(parents.get(enclosing), "the forward is not in stock")
            enclosing = parents[enclosing]
        self.assertIs(enclosing, stocks[0])


if __name__ == "__main__":
    unittest.main()
