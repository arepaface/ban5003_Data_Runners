SELECT
    PrimaryKey,
    Priority,
    InitialCaseTypeGroup,
    CallReceivedType,
    OccurrenceHour,
    OccurrenceWeekday,
    OccurrenceMonth,
    Zone
FROM train_calls
WHERE Priority IS NOT NULL
  AND InitialCaseTypeGroup IS NOT NULL
  AND CallReceivedType IS NOT NULL
  AND OccurrenceHour IS NOT NULL
  AND OccurrenceWeekday IS NOT NULL
  AND OccurrenceMonth IS NOT NULL
  AND Zone IS NOT NULL;