# Recurrence, learning-progress and one-off importance policies

Token simulation; external feedback is read only by learning_progress_importance.

| Condition | Policy | Permanent admissions | False admissions | Repeat recognition | Unresolved coverage | Feedback response count | Feedback latency | Immediate attention |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| unchanged | recurrence | 0.00 | 0.00 | — | — | 0.00 | — | 0.00 |
| unchanged | learning_progress | 0.00 | 0.00 | — | — | 0.00 | — | 0.00 |
| unchanged | learning_progress_importance | 0.00 | 0.00 | — | — | 0.00 | — | 0.00 |
| recurring_useful | recurrence | 1.00 | 0.00 | 1.00 | 0.00 | 0.00 | — | 5.00 |
| recurring_useful | learning_progress | 1.00 | 0.00 | 1.00 | 0.92 | 0.00 | — | 12.00 |
| recurring_useful | learning_progress_importance | 1.00 | 0.00 | 1.00 | 0.92 | 8.00 | 1.00 | 12.00 |
| recurring_nuisance | recurrence | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | — | 3.00 |
| recurring_nuisance | learning_progress | 0.00 | 0.00 | — | 1.00 | 0.00 | — | 16.80 |
| recurring_nuisance | learning_progress_importance | 0.00 | 0.00 | — | 1.00 | 0.00 | — | 16.80 |
| random_distractors | recurrence | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | — | 2.50 |
| random_distractors | learning_progress | 0.00 | 0.00 | — | 1.00 | 0.00 | — | 7.60 |
| random_distractors | learning_progress_importance | 0.00 | 0.00 | — | 1.00 | 0.00 | — | 7.60 |
| one_off_foreground | recurrence | 0.00 | 0.00 | — | 0.00 | 0.00 | — | 1.00 |
| one_off_foreground | learning_progress | 0.00 | 0.00 | — | 1.00 | 0.00 | — | 1.00 |
| one_off_foreground | learning_progress_importance | 0.00 | 0.00 | — | 1.00 | 1.00 | 1.00 | 1.00 |

Paired seed bootstrap over evaluation seeds, 10,000 draws; conditional on synthetic schedules
