-- Non-destructive migration: add idempotency key CLIENT_EVENT_ID to DROWSINESS_EVENTS
-- Safe for existing rows (CLIENT_EVENT_ID defaults to NULL).
-- Uses an Oracle function-based unique index so multiple legacy rows with NULL CLIENT_EVENT_ID
-- remain valid while (SESSION_ID, CLIENT_EVENT_ID) is strictly unique when non-NULL.

ALTER TABLE DROWSINESS_EVENTS
    ADD (CLIENT_EVENT_ID VARCHAR2(128));

CREATE UNIQUE INDEX UX_DROWSINESS_EVENTS_CLIENT_ID
    ON DROWSINESS_EVENTS (
        CASE WHEN CLIENT_EVENT_ID IS NOT NULL THEN SESSION_ID END,
        CASE WHEN CLIENT_EVENT_ID IS NOT NULL THEN CLIENT_EVENT_ID END
    );
