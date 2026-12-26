# VahanRakshak — Project Brief

## Problem hypothesis
Vehicle maintenance teams may benefit from a single view of selected telemetry readings, consistent review flags, and an auditable record for technician follow-up. This is a hypothesis to validate with maintenance stakeholders, not an established claim about any specific force or fleet.

## Proposed prototype
VahanRakshak organises a small set of vehicle telemetry fields and highlights readings that cross configurable demonstration thresholds. A synthetic-data machine-learning component is included only to demonstrate a possible future workflow.

## Human oversight
The system does not issue maintenance orders, declare a vehicle safe or unsafe, or replace an inspection. Qualified technicians must verify readings, consult OEM guidance, and make all decisions.

## Validation plan
- Select one subsystem and one use case with a maintenance partner.
- Obtain approvals and de-identified data with documented provenance.
- Establish engineering-approved thresholds and ground truth.
- Run offline evaluation before any supervised pilot.
- Track false positives, false negatives, calibration, data quality, and technician workload.
- Stop the pilot if data quality or safety concerns arise.

## Risks and mitigations
- Synthetic-data bias: label every synthetic result and do not claim field performance.
- Sensor drift or missing values: validate sensor quality and reject incomplete rows.
- False alerts: require human verification and record outcomes.
- Sensitive operational data: use only authorised, minimised, de-identified datasets in controlled environments.
- Overreliance: prohibit autonomous maintenance or readiness decisions.
