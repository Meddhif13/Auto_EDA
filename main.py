from metadata.metadata_extractor import MetadataExtractor
from thinker.rule_engine import ThinkerRuleEngine
from worker.action_executor import ActionExecutor
from logs.logger import EDALogger

import pandas as pd
import json
from pprint import pprint

# -------------------------
#  Sample DataFrame
# -------------------------
df = pd.DataFrame({
    "income":      [1000,  5000, 3000, 80000],   # Skewed → should trigger log-transform
    "bonus":       [   0,     0,    0,     0],   # Constant → should be dropped
    "missing_col": [ None,  None,    1,  None],  # >30% missing → should be dropped
    "gender":      ["M",   "F",   "M",  "F"]
})

# -------------------------
#  Step 1: Extract Metadata
# -------------------------
extractor = MetadataExtractor(df, target=None)
metadata = extractor.extract()

print("Initial Metadata:")
print(json.dumps(metadata, indent=2))

# -------------------------
#  Step 2: Thinker decides actions
# -------------------------
thinker = ThinkerRuleEngine()
print(f"Using ruleset version: {thinker.version}")
actions = thinker.decide(metadata)

print("\nProposed Actions:")
pprint(actions)

# -------------------------
#  Step 3: Execute actions & log each one
# -------------------------
executor = ActionExecutor()
logger = EDALogger(rule_version=thinker.version)

df_current = df.copy()
step = 1
for action in actions:
    metadata_before = MetadataExtractor(df_current, target=None).extract()
    df_current = executor.apply_actions(df_current, [action])
    metadata_after = MetadataExtractor(df_current, target=None).extract()

    logger.log_step(
        step=step,
        metadata_before=metadata_before,
        action=action,
        result="success",
        metadata_after=metadata_after
    )
    step += 1

logger.save()

# -------------------------
#  Final Output
# -------------------------
print("\nLog file saved.") # This contains the session details and actions taken
print("\nFinal Transformed DataFrame:")
print(df_current)
