"""Which of several records about one target counts."""


def deciding(records) -> dict:
    """(kind, target) -> record: the latest abnormal one, else near the limit, else with a value, else any.

    An abnormal finding, or one to be checked, is for a person to clear. No later look may hide it, whether it failed or found nothing.
    """
    counts = {}
    for record in records:
        key = (record.kind, record.target)
        if record.kind != "photo" and (key not in counts or _weight(record) >= _weight(counts[key])):
            counts[key] = record
    return counts


def _weight(record) -> tuple[bool, bool, bool]:
    return record.abnormal, record.near, record.value is not None
