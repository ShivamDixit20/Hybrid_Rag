# Acme API Troubleshooting & Incident Runbook

## Authentication Errors (ERR-401)

Error code `ERR-401` indicates an invalid, expired, or missing bearer token on an API request.

Troubleshooting checklist for `ERR-401`:
1. Confirm the `Authorization` header uses the exact format `Bearer <token>`.
2. Check whether the API key was rotated in the Developer Console under Settings > Keys.
3. Verify the key environment prefix: staging keys start with `ak_test_`, while production keys start with `ak_live_`. Mixing them triggers `ERR-401`.
4. Ensure the host clock is synchronized via NTP if using short-lived JWT tokens (clock skew tolerance is 60 seconds).

## Rate Limit Errors (ERR-429)

Error code `ERR-429` occurs when a workspace exceeds its per-minute quota (600 requests/minute on Pro, 3,000 requests/minute on Enterprise). Inspect the `Retry-After` response header and apply exponential backoff with jitter starting at 500 ms.

## Incident Severity and Response SLAs

- **SEV-1 (Critical Outage)**: Complete service unavailability or confirmed data loss affecting >10% of production tenants. Initial engineering acknowledgment SLA is **15 minutes**, status page update every **30 minutes**, and post-incident review (PIR) published within **48 hours**.
- **SEV-2 (Major Degradation)**: Core workflow degraded without workaround or elevated 5xx rate (>2% for 10 minutes). Acknowledgment SLA is **30 minutes**, status update every **60 minutes**, and PIR within **5 business days**.
- **SEV-3 (Minor Issue)**: Non-critical bug with an available workaround. Triaged during standard business hours with a **1 business day** acknowledgment target.

## On-Call Escalation Path

Primary on-call engineer is paged via PagerDuty. If unacknowledged after 10 minutes for a SEV-1 incident, the alert escalates automatically to the secondary on-call engineer, and after 20 minutes to the VP of Engineering.
