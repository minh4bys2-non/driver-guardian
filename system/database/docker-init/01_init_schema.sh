#!/bin/bash
set -euo pipefail

# Runs automatically on first Oracle container initialization via /container-entrypoint-initdb.d/
# Uses APP_USER / APP_USER_PASSWORD provisioned by gvenzl/oracle-free inside FREEPDB1.

DB_USER="${APP_USER:-driver_guardian}"
DB_PASS="${APP_USER_PASSWORD:-DriverGuardianDev123}"
DB_CONN="${DB_USER}/${DB_PASS}@//localhost:1521/FREEPDB1"
SQL_ROOT="/opt/driver-guardian/sql"

run_sql() {
    local sql_file="$1"
    local on_error="${2:-EXIT SQL.SQLCODE}"
    echo "[driver-guardian-init] Applying ${sql_file}..."
    sqlplus -s "${DB_CONN}" <<EOF
WHENEVER SQLERROR ${on_error}
SET ECHO OFF
SET FEEDBACK ON
SET DEFINE OFF
SET SQLBLANKLINES ON
@${sql_file}
EXIT
EOF
}

run_sql "${SQL_ROOT}/schema/001_driver_guardian_schema.sql"
# 002_auth_schema.sql defines CREATE INDEX on columns already indexed by UNIQUE constraints (ORA-01408).
# Allow CONTINUE so all tables and non-unique indexes (IDX_USERS_DRIVER_ID, IDX_REFRESH_USER_ID) are created cleanly.
run_sql "${SQL_ROOT}/schema/002_auth_schema.sql" "CONTINUE"
run_sql "${SQL_ROOT}/schema/002_add_client_event_id.sql"

if [ "${LOAD_DEMO_SEED:-true}" = "true" ]; then
    echo "[driver-guardian-init] Loading demo seed data (LOAD_DEMO_SEED=true)..."
    run_sql "${SQL_ROOT}/seed/001_reference_data.sql"
    run_sql "${SQL_ROOT}/seed/002_completed_session.sql"
    run_sql "${SQL_ROOT}/seed/003_auth_users.sql"
fi

# Run 003 after seed so existing reference vehicle (51A-12345) is linked to DRV001
# and DRIVER_CODE_SEQ starts cleanly past DRV001.
run_sql "${SQL_ROOT}/schema/003_driver_onboarding_and_vehicles.sql"

echo "[driver-guardian-init] Oracle schema initialization complete."
