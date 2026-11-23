import unittest
from qwen_bench import metrics


class MetricsTest(unittest.TestCase):
    def test_failed_partial_stream_has_no_decode_rate(self):
        result=self.measure(events=[{'t':1.,'kind':'content'},{'t':2.,'kind':'content'}],ready_s=0.,dispatch_s=0.,terminal_s=3.,usage={'completion_tokens':8},success=False)
        self.assertIsNone(result['decode_tok_s'])
    def measure(self, **kwargs):
        self.assertTrue(callable(getattr(metrics, "measure", None)), "stream metric implementation missing")
        return metrics.measure(**kwargs)

    def test_decode_uses_content_window_and_excludes_first_token(self):
        result = self.measure(events=[{"t": 1., "kind": "content"}, {"t": 3., "kind": "content"}], ready_s=0., dispatch_s=0., terminal_s=8., usage={"completion_tokens": 8}, success=True)
        self.assertEqual(result["decode_tok_s"], 3.5)
        self.assertEqual(result["content_latency_s"], 3.)
        self.assertEqual(result["terminal_latency_s"], 8.)

    def test_client_wait_is_in_queue_inclusive_ttft(self):
        result = self.measure(events=[{"t": 3., "kind": "reasoning"}, {"t": 4., "kind": "content"}], ready_s=0., dispatch_s=2., terminal_s=6., usage={}, success=True)
        self.assertEqual(result["ttft_generated_s"], 1.)
        self.assertEqual(result["ttft_visible_s"], 2.)
        self.assertEqual(result["ready_to_first_visible_s"], 4.)
        self.assertEqual(result["client_queue_s"], 2.)
        self.assertIsNone(result["decode_tok_s"])

    def test_no_content_or_single_chunk_does_not_invent_decode_rate(self):
        for events in [[], [{"t": 2., "kind": "content"}]]:
            result = self.measure(events=events, ready_s=0., dispatch_s=0., terminal_s=3., usage={"completion_tokens": 100}, success=False)
            self.assertIsNone(result["decode_tok_s"])
            self.assertFalse(result["success"])


if __name__ == "__main__":
    unittest.main()
