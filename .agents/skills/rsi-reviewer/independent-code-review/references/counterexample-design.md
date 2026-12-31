# Designing discriminating tests

Start with an executable prediction. Name the assumption, the smallest legal
setup, the operation, the expected observation, and what would refute it.
Choose the experiment that best separates competing explanations.

| Assumption | Candidate probe | What to observe |
|---|---|---|
| A new route preserves setup | Choose a downstream operation that actually reads the skipped metadata | Final output and the metadata seen at first use |
| Options compose | Run the ordinary and alternate paths with the dependent option off and on where valid | Which combination changes the predicted effect |
| A summary preserves all relevant information | Different inputs yielding the same summary | Output and downstream state |
| Grouping has no effect | Split, combine or reorder equivalent work if permitted | Values, order, counts, identity |
| A cache remains correct | Change one dependency while keeping the key stable | Warm result vs a fresh evaluation |
| A failure is harmless | Interrupt just before and after the observable commit, then retry | Duplicate effects, persisted state, cleanup |
| One owner controls a resource | Add an alias, second consumer or overlapping operation | Premature release, duplicate writes |
| A threshold is enforced | Exercise the nearest legal values below, at and above the transition | Selected path and rejection semantics |
| Cost follows active work | Fix active work and increase total capacity, then reverse | Peak resource use and growth slope |

## Follow a change across boundaries

Pick the relevant transitions from the cumulative diff. Start with the most
consequential silent change or first-use failure. Use a legal caller from the
project and a control that differs in one decision. Avoid a full product of options.

| Changed behavior | Discriminating probe |
|---|---|
| Splitting, ordering or indexing | Find callers that persist a cursor or pending work. Save partway through a source on the baseline and resume on the candidate. Choose equal counts with different item identities or offsets. Compare replay with uninterrupted execution through the next source boundary. If state is incompatible, check that rejection precedes any progress and the documented migration works. |
| Emitted field or type | Trace the producer, schema, transport and consumer. Compare the first item through the real transport with a direct call. Check keys, types, structure and values with the field present and absent where legal. |
| Alternate dispatch | Find a supported option that bypasses the edited helper. Confirm which implementation ran and compare its result with a simple reference. When state is reused, cross a dispatch threshold in both directions on the same instance and check the next operation. |
| Shared default or preprocessing | Compare versions with the same user configuration. Where modes share this logic, compare modes separately. Pass through the real configuration parser with one option omitted, then set it explicitly. Choose an input where that choice matters. Check downstream effects even when the primary result matches. |

In a read-only review, derive the expected and actual observations from source
when execution is unavailable. Distinguish a new regression, an existing gap in
requested coverage, an intentional migration and an unmeasured risk. A missing
test alone does not establish a defect.

## Separate a stale decision from a bad implementation

Suppose a document renderer starts pooling formatters. Render the same value
in locale A twice, then in locale B with the same pool, then B with a fresh
pool. Use a value whose formatting must differ under the two locales. Check
the saved document as well as the preview. If only warm B fails, examine
pool keys and invalidation. If both B cases fail, check locale selection
and serialization. If the API fixes the locale at creation, use its supported
reconfiguration boundary or verify the documented rejection.

## Choose the oracle

- For regression claims, run the same minimal case on base and target. Confirm
  that the base behavior is required and that any change was unintentional.
- For new behavior, derive expected results from a specification, independent
  implementation or hand calculation. Avoid an oracle that calls the changed code.
- For metamorphic checks, state why the transformation preserves meaning.
  Reordering, repeated calls and partitioning can legitimately change outcomes.
- For randomized cases, record the seed and shrink the first failure. Preserve
  the essential triggering conditions while eliminating incidental complexity.

## Inspect the test itself

Ask which plausible defect the test would catch. Consider a removed guard,
incorrect boundary, stale state, repeated operation, skipped cleanup or wrong
unit. Predict which assertion fails. If none would fail, add the discriminating
case to the review recommendation. Test doubles should preserve behavior that
can decide the outcome. Where possible include a negative control that should
succeed and an independent check that would detect a broken result.
