# Business rules and data of the grooming centre

All rules and data are synthetic (assumption A18). The code is the source of truth:
`src/servicemate/db/catalog.py` (prices, durations, hours), `src/servicemate/tools/grooming.py` (checks) and
`src/servicemate/db/schema.sql` (constraints). The fake tools in `testing/fakes.py` use the same
constants, and `tests/contract/test_tool_registry_contract.py` runs the same tests against both.

## The centre

- Open Monday to Saturday, 09:00 to 17:00. Closed on Sunday. Currency INR.
- Two groomers, Asha and Ravi. Slots start every full hour from 09:00 to 16:00, one slot per groomer.
- The calendar holds 2 November 2026 to 31 January 2027. The simulated "today" is passed in by the session.
- A visit has to end by 17:00: a 120-minute full groom for a large pet cannot start at 16:00.

## Services (price in INR, minutes)

| Service | `service_type` | Small | Medium | Large |
|---|---|---|---|---|
| Bath and dry | `bath` | 500, 45 | 700, 60 | 900, 75 |
| Full groom | `full_groom` | 800, 60 | 1100, 90 | 1500, 120 |
| Nail trim | `nail_trim` | 300, 20 | 300, 20 | 300, 20 |
| De-shedding | `de_shedding` | 600, 45 | 800, 60 | 1000, 75 |

The price and the duration depend on the pet size (`small`, `medium`, `large`), which is stored on the pet.

## Rules the tools enforce

A rule is checked when a change is proposed and again, inside the same database transaction, when the
customer confirms. The first rule that fails decides the error.

| Order | Rule | Error code | Applies to |
|---|---|---|---|
| 1 | The pet exists | `PET_NOT_FOUND` | book, check slots |
| 2 | The pet or booking belongs to the signed-in customer | `NOT_OWNED` | all tools |
| 3 | The pet has a vaccination record | `VACCINATION_REQUIRED` | book |
| 4 | The date is not before today | `PAST_DATE` | check slots, book, reschedule |
| 5 | The centre is open that day | `CLOSED_DAY` | check slots |
| 6 | The service ends by 17:00 | `DURATION_MISMATCH` | book, reschedule |
| 7 | The slot is free | `SLOT_TAKEN` | book, reschedule |
| 8 | The pet has no other active booking that day | `ONE_BOOKING_PER_PET_DAY` | book, reschedule |
| 9 | The booking exists | `BOOKING_NOT_FOUND` | cancel, reschedule |
| 10 | The booking is upcoming and not cancelled | `NOT_UPCOMING` | cancel, reschedule |

Other errors: `INVALID_ARGS` (missing or malformed arguments), `UNKNOWN_TOOL`, `CONFIRM_INVALID` (no pending
action matches the token, the arguments or the customer), `CONFIRM_EXPIRED` (older than 10 minutes),
`TIMEOUT` and `DB_LOCKED` (retried once by the manager), `INTERNAL`.

## Changes need a confirmation

1. The first call of `book_grooming`, `cancel_booking` or `reschedule_booking` changes nothing. It checks the
   rules, stores a pending action and returns `pending_confirmation` with a one-line summary and a token.
2. The customer says yes. The manager calls the same tool with the token.
3. In one `BEGIN IMMEDIATE` transaction the tool finds the pending action, re-checks the rules, writes the
   change and stores the result under an idempotency key (a hash of customer, tool, arguments and token).
4. The manager reads the data back with a read tool before it says "done".

The token is an HMAC over customer, tool, arguments and the pending action id, valid for 10 minutes. After a
successful change, a second call with the same token returns `already_done` with the stored result, so a
repeated yes, a retry after a lost reply and a retry after a crash never write twice.

## Database constraints (the last line of defence)

| Constraint | Effect |
|---|---|
| `slots.booking_id UNIQUE` | one booking per slot |
| unique index on `bookings (slot_id)` where `status = 'booked'` | two active bookings cannot share a slot |
| unique index on `bookings (pet_id, date)` where `status = 'booked'` | one active booking per pet and day |
| `CHECK` on species, size, vaccinated, status | no invalid values |

If a check is missed and a constraint fires, the tool maps it to `SLOT_TAKEN` or `ONE_BOOKING_PER_PET_DAY`
instead of failing with a database error. A busy database becomes `DB_LOCKED`.

## Seed data

`open_database(path)` creates the tables and, in an empty database, inserts the same data every time
(random seed 2026): 10 customers, their pets, the calendar, and a few past bookings of customers
C-103 to C-106. Phone numbers use `+91 00000 xxxxx` and e-mail addresses end in `example.test`.

| Customer | Pets | Use |
|---|---|---|
| C-101 Anita Rao | P-1 Bruno (beagle, medium), P-2 Luna (persian cat, small) | main test customer, no bookings |
| C-102 Vikram Shah | P-3 Max (labrador, large), P-4 Coco (poodle, small, not vaccinated) | second customer: ownership and vaccination cases |

Slot ids look like `S-20261212-0900-A` (date, start, first letter of the groomer).

## Using the database

```bash
python -m servicemate chat --customer C-101 --session-date 2026-12-07 --db data/grooming.db
```

The file is created and seeded when it does not exist. Delete it to start again. `SERVICEMATE_CONFIRM_SECRET`
(see `.env.example`) is the key of the confirmation tokens; keep it the same between restarts, otherwise tokens
issued before a restart are rejected.
