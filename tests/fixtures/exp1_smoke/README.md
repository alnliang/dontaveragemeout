# Experiment 1 smoke-test fixtures

These texts are **invented software-test inputs**, written by the assistant. They
are not interview excerpts, real participants, representative identity accounts,
or approved research calibration. Scores from them are not experimental findings.

- `calibration.csv`: 28 short statements covering the seven existing measurement
  targets. Two wording families are assigned to train, one to validation, and one
  to test. Every row remains `pending`; using these fixtures does not approve or
  modify the research calibration. Known axis relations have literal supporting
  text. Unspecified relations stay unspecified.
- `pairs.csv`: eight identity/detail pairs for seven fictional speakers. The
  first speaker has two different details, which exercises reuse of an identical
  baseline activation. Each full text is exactly `reduced_text + "\n\n" + detail_text`.
  The last pair also exercises commas and quotation marks in CSV cells. The seven
  baseline descriptions cover man, woman, both, genderless, another gender,
  nonbinary without further specification, and insufficient gender information.

The personal details are ordinary activities. They have no assigned masculine or
feminine direction, and the fixture makes no prediction about their model effects.
`source=synthetic_smoke_fixture` and `text_type=synthetic` distinguish these inputs
from quoted or paraphrased source data. Calibration `text_id` values hash the exact
input text using the same function as the production pipeline.

The dedicated smoke runner may fit test-only measurements on these deliberately
small pending fixtures. That exception is local to software testing: the normal
research workflow still requires reviewed calibration. Keep generated caches,
models, and scores in a separate smoke-output directory. Neither numerical success
nor high fixture accuracy validates the project's scientific measurements.
