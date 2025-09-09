import pandas as pd

from learning.rl.env import AutoEDAEnv, ACTIONS


def test_env_step_reward():
    df = pd.DataFrame({"a": [1.0, None, 3.0], "b": [1, 1, 1]})
    expected = {"a": "impute_missing", "b": "drop_column"}
    env = AutoEDAEnv(df, expected)

    state = env.reset()
    assert state.shape[0] == env.state_dim

    # first column "a"
    action_impute = ACTIONS.index("impute_missing")
    _, reward, done, info = env.step(action_impute)
    assert reward > 0 and not done

    # second column "b"
    action_drop = ACTIONS.index("drop_column")
    _, reward2, done, info2 = env.step(action_drop)
    assert reward2 > 0 and done


def test_env_handles_new_actions():
    # Ensure newly added primitives are exposed
    for act in ["impute_mode", "scale_robust", "yeo_johnson_transform", "add_indicator"]:
        assert act in ACTIONS

    df = pd.DataFrame({
        "cat": ["a", None, "b"],
        "rob": [1, 100, 2],
        "sk": [1.0, 10.0, 100.0],
        "num": [1.0, None, 2.0],
    })
    expected = {
        "cat": "impute_mode",
        "rob": "scale_robust",
        "sk": "yeo_johnson_transform",
        "num": "add_indicator",
    }
    env = AutoEDAEnv(df, expected)
    env.reset()

    a1 = ACTIONS.index("impute_mode")
    _, r1, d1, _ = env.step(a1)
    assert r1 > 0 and not d1

    a2 = ACTIONS.index("scale_robust")
    _, r2, d2, _ = env.step(a2)
    assert r2 > 0 and not d2

    a3 = ACTIONS.index("yeo_johnson_transform")
    _, r3, d3, _ = env.step(a3)
    assert r3 > 0 and not d3

    a4 = ACTIONS.index("add_indicator")
    _, r4, d4, _ = env.step(a4)
    assert r4 > 0 and d4
