-- Grooming centre database (SQLite). All data is synthetic.
-- Writes run in BEGIN IMMEDIATE transactions; the constraints below are the last line of defence
-- against double bookings: a slot holds one booking, and a pet has one active booking per day.

CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    phone       TEXT NOT NULL,
    email       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pets (
    pet_id      TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers (customer_id),
    name        TEXT NOT NULL,
    species     TEXT NOT NULL CHECK (species IN ('dog', 'cat')),
    breed       TEXT NOT NULL,
    size        TEXT NOT NULL CHECK (size IN ('small', 'medium', 'large')),
    coat        TEXT NOT NULL DEFAULT '',
    temperament TEXT NOT NULL DEFAULT '',
    vaccinated  INTEGER NOT NULL DEFAULT 1 CHECK (vaccinated IN (0, 1))
);
CREATE INDEX IF NOT EXISTS ix_pets_customer ON pets (customer_id);

CREATE TABLE IF NOT EXISTS services (
    service_type     TEXT NOT NULL,
    pet_size         TEXT NOT NULL CHECK (pet_size IN ('small', 'medium', 'large')),
    name             TEXT NOT NULL,
    price            INTEGER NOT NULL CHECK (price > 0),
    currency         TEXT NOT NULL,
    duration_minutes INTEGER NOT NULL CHECK (duration_minutes > 0),
    PRIMARY KEY (service_type, pet_size)
);

CREATE TABLE IF NOT EXISTS groomers (
    name TEXT PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS slots (
    slot_id    TEXT PRIMARY KEY,
    date       TEXT NOT NULL,
    start      TEXT NOT NULL,
    groomer    TEXT NOT NULL REFERENCES groomers (name),
    booking_id TEXT UNIQUE
);
CREATE INDEX IF NOT EXISTS ix_slots_date ON slots (date, start);

CREATE TABLE IF NOT EXISTS bookings (
    booking_id   TEXT PRIMARY KEY,
    customer_id  TEXT NOT NULL REFERENCES customers (customer_id),
    pet_id       TEXT NOT NULL REFERENCES pets (pet_id),
    pet_name     TEXT NOT NULL,
    service_type TEXT NOT NULL,
    slot_id      TEXT NOT NULL REFERENCES slots (slot_id),
    date         TEXT NOT NULL,
    start        TEXT NOT NULL,
    groomer      TEXT NOT NULL,
    status       TEXT NOT NULL CHECK (status IN ('booked', 'cancelled')),
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_bookings_customer ON bookings (customer_id, date);
CREATE UNIQUE INDEX IF NOT EXISTS ux_booking_pet_day ON bookings (pet_id, date) WHERE status = 'booked';
CREATE UNIQUE INDEX IF NOT EXISTS ux_booking_slot ON bookings (slot_id) WHERE status = 'booked';

-- A pending action waits for the customer's explicit yes; the token is bound to customer, tool and arguments.
CREATE TABLE IF NOT EXISTS pending_actions (
    id          TEXT PRIMARY KEY,
    token       TEXT NOT NULL UNIQUE,
    tool        TEXT NOT NULL,
    args_json   TEXT NOT NULL,
    customer_id TEXT NOT NULL,
    summary     TEXT NOT NULL,
    expires_at  TEXT NOT NULL,
    status      TEXT NOT NULL CHECK (status IN ('awaiting', 'done', 'failed', 'expired')),
    created_at  TEXT NOT NULL
);

-- One row per executed confirmation: sha256 of customer, tool, canonical arguments and token.
CREATE TABLE IF NOT EXISTS idempotency (
    idem_key    TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    tool        TEXT NOT NULL,
    result_json TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS counters (
    name  TEXT PRIMARY KEY,
    value INTEGER NOT NULL
);
