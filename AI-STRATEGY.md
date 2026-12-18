# AI priorities for Têmpera

The following priorities guide future changes. They do not assert that each capability has shipped.

| Priority | First use case |
| --- | --- |
| AI-Enhanced | Explain machine recommendations with estimated cost and memory. |
| AI-Native | Select training configurations within an explicit experiment budget. |
| AI-Frontier | Compare adaptive search policies on fixed datasets and seeds. |

## Decisions for each change

Start from a reproducible baseline. Describe what remains under user control and
which inputs may leave the deployment. Keep provider adapters replaceable and
avoid requiring another portfolio product. Preserve a local test path.

Keep the original dataset and checkpoint. Reject invalid cost inputs and stop at the configured budget.

## Evaluation and release

Track validation quality, total spend and recovery success. Record model revision, dataset version,
latency and cost per completed task. Choose acceptance limits before evaluation.
Test missing providers, malformed responses and denied permissions.
Run frontier experiments only by explicit opt-in, with external effects disabled.
Document regressions and the rollback procedure before enabling a new default.
