"""Test suite for the discharge-agent project.

Layout:
  tests/
    conftest.py                  -- shared fixtures
    test_merger.py               -- tools/merger.py
    test_conflict_detector.py    -- tools/conflict_detector.py
    test_med_reconciler.py       -- tools/med_reconciler.py
    test_drug_lookup.py          -- tools/drug_lookup.py
    test_escalation.py           -- tools/escalation.py
    test_trace.py                -- output/trace.py
    test_formatter.py            -- output/formatter.py
    test_bandit.py               -- part2/learning_loop.py
    test_reward_signal.py        -- part2/reward_signal.py
    test_simulated_reviewer.py   -- part2/simulated_reviewer.py
    test_evaluation.py           -- part2/evaluation.py
    test_ground_truth.py         -- discharge_agent/learning/ground_truth.py
    test_llm_client.py           -- discharge_agent/utils/llm_client.py
    test_main_cli.py             -- main.py --help parsing
"""
