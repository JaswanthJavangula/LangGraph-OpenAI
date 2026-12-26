-- Rebuilt from scratch on every PostgresSetup.sh run: drops and recreates the
-- schema so stale ownership/permissions from earlier runs never linger.
DROP SCHEMA IF EXISTS hr CASCADE;

CREATE SCHEMA hr;

CREATE TABLE hr.employee (
    employee_id SERIAL PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    dob DATE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
