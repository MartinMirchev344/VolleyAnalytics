"""HTTP API and web interface for matches, point review, touch checking and box scores.

Every route acts for one organization (a club account), from `deps.current_organization`,
and only ever sees that organization's records.
"""
