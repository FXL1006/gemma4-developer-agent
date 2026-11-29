# Gemma 4 31B: code repair pilot

The local fixture utility contains eight training and four held-out examples
from disjoint defect families. No competition patches or hidden tests are
used. Every faulty function fails at least one check, and its reference repair
passes all checks. The evaluator restricts candidate syntax and builtins.

## Executed pilot

Kaggle ran 12 LoRA optimizer updates on the official non-quantized Gemma 4
31B instruction checkpoint: rank 8, alpha 16, learning rate 1e-4. The
2,091,008 trainable parameters changed. The saved adapter SHA-256 is
4f7766d9004268a66342356ebf69de37a21d7aee504cda44cc3fa7a80f969a01.

That run is only an adapter plumbing check, not valid code-repair training:
the training prompt builder accidentally included the reference old and new
source strings. The model was shown each answer while learning to emit its
edit call.

On four held-out toy functions, the base and LoRA each produced four exact
edits that passed the supplied checks. This pilot therefore measured no
improvement. The adapter's target module names were found in the competition's
quantized checkpoint, but a vLLM load and repository-level competition run
were not completed. Do not package or submit this adapter. The original 0.08
submission remains the only submitted candidate.

Kaggle saved the adapter and run files under
/kaggle/working/repair-pilot/; the result archive is
/kaggle/working/repair-pilot-results.zip. The current in-app browser could
not download that archive, so the adapter is not present in this local
workspace. Run the local fixture self-test with
PYTHONDONTWRITEBYTECODE=1 python3 repair-pilot/fixtures.py.
