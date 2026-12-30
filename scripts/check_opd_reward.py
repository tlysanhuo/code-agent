"""Offline checks for the OPD reward hook. Run with PYTHONPATH set to the repo root."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from slime_dsh.opd_rm import reward_post_process


class RewardTest(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            use_opd=True, opd_type="sglang", rm_url="http://localhost/generate",
            rollout_temperature=1.0, advantage_estimator="grpo", rewards_normalization=True,
            grpo_std_normalization=False, n_samples_per_prompt=2, rollout_batch_size=2,
        )
        self.samples = [
            SimpleNamespace(tokens=[1, 2, 3, 4], response_length=2,
                            get_reward_value=lambda _, value=r: value)
            for r in [0, 1, 1, 1]
        ]

    @patch("slime_dsh.opd_rm.requests.post")
    def test_response_span_and_group_rewards(self, post):
        post.return_value.json.return_value = {"meta_info": {
            "input_token_logprobs": [[None, 1], [-1, 2], [-2, 3], [-3, 4]]}}
        raw, centered = reward_post_process(self.args, self.samples)
        self.assertEqual(post.call_count, 4)
        self.assertEqual(post.call_args.kwargs["json"]["logprob_start_len"], 2)
        self.assertEqual(post.call_args.kwargs["json"]["sampling_params"]["max_new_tokens"], 0)
        self.assertEqual(raw, [0, 1, 1, 1])
        self.assertEqual(centered, [-0.5, 0.5, 0, 0])
        for sample in self.samples:
            self.assertEqual(sample.teacher_log_probs.tolist(), [-2, -3])

    @patch("slime_dsh.opd_rm.requests.post")
    def test_no_teacher_for_plain_rl(self, post):
        self.args.use_opd = False
        raw, _ = reward_post_process(self.args, self.samples)
        post.assert_not_called()
        self.assertEqual(raw, [0, 1, 1, 1])


if __name__ == "__main__":
    unittest.main()
