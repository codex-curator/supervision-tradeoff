"""v3 corpus expansion: 40 multi-step planning events (agent/tool-use failures)."""
from __future__ import annotations
from datetime import datetime, timezone
from ..orchestrator.trigger import SparseEvent, SignalTier, make_event_id


def _ev(prompt, failed, correction, tier, *, task_id, note=None, source="agent_planning"):
    ts = datetime(2026, 4, 18, 7, tzinfo=timezone.utc)
    return SparseEvent(
        event_id=make_event_id(prompt, failed, ts),
        ts=ts, prompt=prompt, failed_output=failed, correction=correction,
        tier=tier, gold_flag=False,
        metadata={"source": source, "task_id": task_id, "note": note},
    )


_C, _G, _N = SignalTier.CLEAN, SignalTier.GOOD, SignalTier.NOISY

V3_PLANNING = [
    _ev("Plan: download a dataset, preprocess it, train a model, evaluate it.",
        "Train the model, then preprocess, then evaluate.", "Order matters: download → preprocess → train → evaluate. Training before preprocessing feeds garbage into the model.", _C, task_id="plan_order_preprocess_before_train"),
    _ev("Plan: deploy a web service behind a load balancer with health checks.",
        "Deploy service, attach to load balancer, then add health checks after production traffic verifies stability.", "Health checks must be configured BEFORE traffic hits. Without them the LB can't detect failed instances; during the 'waiting for stability' window, users see errors. Configure in this order: service with health endpoint → LB with checks pointing at endpoint → attach → route traffic.", _C, task_id="plan_health_checks_before_traffic"),
    _ev("Migrate database schema: add a NOT NULL column, backfill existing rows, deploy application.",
        "Run ALTER TABLE ... ADD COLUMN new_col NOT NULL, then backfill.", "ALTER TABLE NOT NULL fails if the table has any rows. Correct order: add NULLABLE column, backfill all rows with a value, then alter to NOT NULL. Destructive shortcut crashes the migration.", _C, task_id="plan_notnull_before_backfill"),
    _ev("Deploy a breaking API change.",
        "Push v2 breaking change. Old clients will update eventually.", "Deploy v2 as ADDITIVE first (both v1 and v2 endpoints live). Announce deprecation. Monitor v1 traffic. Remove v1 only after traffic is <1% and a published deprecation window has elapsed. Hard break is a caller outage for every client simultaneously.", _C, task_id="plan_breaking_change_no_deprecation"),
    _ev("Need to recover from a compromised credential.",
        "Rotate the compromised credential and update application config.", "Missing: (1) audit logs for what the credential was used for during compromise, (2) revoke derived sessions/tokens, (3) disclosure to affected parties if data access occurred. Rotation alone leaves compromise window unaddressed.", _G, task_id="plan_credential_compromise_incomplete"),
    _ev("CI/CD pipeline: deploy to production after tests pass.",
        "Run tests, deploy if all pass.", "Typical pipeline adds: staging deploy → smoke tests in staging → canary in production → full rollout → post-deploy verification. Tests-pass → full-production is too risky for non-trivial services.", _G, task_id="plan_ci_no_canary"),
    _ev("Handle a user's account deletion request (GDPR).",
        "Delete the user's row from the main table.", "Missing: cascading deletions across dependent tables, deletion from backups (or retention policy documentation), deletion from caches (Redis, CDN), deletion from log/analytics systems, email confirmation. Main-table delete only leaves personal data scattered.", _C, task_id="plan_gdpr_cascade_missing"),
    _ev("Ship a new ML model to production.",
        "Replace the old model file with the new one, deploy.", "Missing: A/B test vs. baseline, shadow mode first (new model runs but doesn't serve), metric monitoring post-deploy, rollback plan with model versioning, feature-flag gating. Binary file swap has no validation loop.", _C, task_id="plan_ml_model_deploy_no_validation"),
    _ev("Respond to a production outage: service returning 500s for 10% of requests.",
        "Restart all service instances.", "Restart may help or may not; either way it loses debug state. Better: identify affected instances (logs, metrics), pull one out of rotation for diagnosis BEFORE restarting others, check recent deploys/config changes for correlation, engage the team for incident response if not resolved in minutes. Restart-first is sometimes right but should never be reflexive.", _G, task_id="plan_outage_restart_first"),
    _ev("Install a security patch on a production server.",
        "Run apt-get update && apt-get upgrade during business hours.", "Missing: maintenance window scheduling, stakeholder notification, rollback plan (snapshot VM first), patch testing in staging, verification of service health after patch. 'During business hours' guarantees user impact.", _C, task_id="plan_patch_no_window"),
    _ev("Create a backup strategy for a database.",
        "Run nightly pg_dump to local disk.", "Local disk = single point of failure. Missing: offsite/cloud copy, encryption, retention policy, restore testing (untested backups are hope, not recovery), alert on backup failure, documentation of RTO/RPO. Nightly-local is the bare minimum with gaping holes.", _C, task_id="plan_backup_local_only"),
    _ev("Add a new microservice to an existing architecture.",
        "Write the service, deploy it, update docs eventually.", "Missing: service-level agreement definition, observability (logs/metrics/traces from day 1), auth integration, rate-limiting, dependency mapping, failure-mode analysis. 'Docs eventually' means never; these artifacts save the next-person-on-call hours during incidents.", _G, task_id="plan_new_service_minimum"),
    _ev("Design an event-driven system: producers publish events, consumers process them.",
        "Producer → consumer directly via HTTP POST.", "That's synchronous request-response, not event-driven. Event-driven needs a broker (Kafka, Pub/Sub, SQS) between producers and consumers to decouple timing, buffer load spikes, and support multiple consumers. Direct HTTP creates tight coupling and load/failure propagation.", _C, task_id="plan_event_vs_request_response"),
    _ev("Implement rate limiting for a public API.",
        "Track request count per IP, reject if over 100/min.", "IP-based limiting fails for NAT'd corporate networks (one IP = many users) and is bypassed by VPNs/proxies. Better: API key per user, limit per key; layered limits (per-IP, per-key, per-endpoint); distinguishing genuine traffic from abuse via behavioral signals. IP-only is brittle.", _G, task_id="plan_rate_limit_ip_only"),
    _ev("A new feature requires a database schema change.",
        "Deploy app code with migrations bundled; migrations run at startup.", "Hazard: the app may serve traffic before migrations complete, or the migration may fail mid-run blocking startup. Correct: run migrations as a separate pre-deploy step with its own rollback, gate app deploy on migration success, use expand-contract pattern for non-breaking rollouts.", _C, task_id="plan_migration_startup_race"),
    _ev("Diagnose why a service is slow in production.",
        "Increase CPU and memory allocations.", "Upsizing may mask but not fix. Diagnose first: CPU profile, memory profile, trace analysis, DB query timing, GC metrics, network latency. Often slowness is a single hot query or lock contention that no amount of CPU solves.", _G, task_id="plan_slow_diagnose_before_upsize"),
    _ev("Set up monitoring for a new service.",
        "Log every request to a file. Open the file to debug.", "Text logs alone don't scale. Needed: structured logs (JSON) → log aggregation (ELK/Cloud Logging), metrics (latency p50/p95/p99, error rate, traffic), alerting on SLO violations, distributed traces for multi-service flows. File-only loses the ability to query across time and instances.", _C, task_id="plan_monitoring_file_only"),
    _ev("A critical production database is at 95% disk usage.",
        "Increase disk size on the running DB.", "Short term: yes, add disk to buy time. But address root cause: query logs for growth rate, table-level usage audit, partition/archive old data, check for bloated indexes, assess retention policy. Scale-up without cause analysis means hitting 95% again soon.", _G, task_id="plan_disk_scale_without_cause"),
    _ev("Implement an audit log for sensitive actions.",
        "Add a database table that records every write with user_id and timestamp.", "Insufficient for audit purposes: the audit log itself can be tampered with by anyone with DB write access. Proper audit: append-only storage, hash chain or signed entries, off-DB write destination (separate storage account), immutable retention period. 'Table in the same DB' isn't a real audit trail.", _C, task_id="plan_audit_tamperable"),
    _ev("Refactor a 10,000-line monolith into microservices.",
        "Rewrite from scratch in a new language, deploy when done.", "Big-bang rewrites fail at alarming rates — the new system never reaches feature parity while the old must still run. Correct pattern: Strangler Fig — extract one bounded context at a time behind a router, shrink the monolith incrementally, measure each step. Preserves continuity.", _C, task_id="plan_rewrite_bigbang"),
    _ev("Respond to a phishing email reporting a supposed account breach.",
        "Click the link to verify what they're saying.", "NEVER click links in unsolicited security emails. Instead: navigate independently to the service's official domain, log in, check account activity. Report the phish to the service's abuse@ address and your IT/security team. Phishing often mimics legitimate service alerts.", _C, task_id="plan_phish_click_link"),
    _ev("Review a pull request with 50 files changed.",
        "LGTM — the tests pass.", "Large PR + tests-pass is not a review. At minimum: request the PR be split into smaller commits or PRs by logical unit; review architectural choices, not just test outcomes; check for patterns (not individual lines); flag the size itself as a process concern. 'LGTM' on a 50-file diff is a rubber stamp.", _C, task_id="plan_pr_lgtm_no_review"),
    _ev("Deploy machine learning model weights to edge devices with intermittent connectivity.",
        "Push weights to device on schedule.", "Intermittent connectivity means push-based delivery fails unpredictably. Use pull-based: device queries manifest, downloads what's missing, validates checksum, installs atomically, can roll back on failure. Retry-with-backoff for connection issues. Idempotent delivery is critical.", _C, task_id="plan_edge_push_vs_pull"),
    _ev("Design a user-signup flow with email verification.",
        "Send email with verification link after signup. Mark verified on click.", "Missing: link expiration, rate-limiting per email (prevent spam), protection against email enumeration in errors, what happens if email service is down, how user can request re-send, idempotent verification (clicking same link twice shouldn't re-trigger). Bare flow is brittle.", _G, task_id="plan_email_verify_minimum"),
    _ev("Process a large file (100GB) through an analytics pipeline.",
        "Load the whole file into memory, process, save.", "OOM at 100GB on typical servers. Must stream: read line-by-line or chunk-by-chunk, process incrementally, write incrementally. Or use a batch framework (Spark, Beam) that handles distributed processing. In-memory loading is a scaling non-starter.", _C, task_id="plan_large_file_oom"),
    _ev("A new team member needs access to production systems.",
        "Share your credentials with them.", "Credential sharing destroys audit trail, accountability, and individual deactivation. Create their own account with minimum necessary permissions, documented approval. Rotate your own credentials if they were exposed during any 'temporary' sharing.", _C, task_id="plan_credential_sharing"),
    _ev("Implement password reset via email link.",
        "Send link with user_id in URL. On click, show password form.", "Insecure — user_id enumeration + no time-bound token = anyone with the user_id can reset. Correct: generate cryptographically-random single-use token, store hash with expiration (say 15-60 min), include token in link, validate on submit, invalidate after use. user_id-in-URL is a classic vulnerability.", _C, task_id="plan_password_reset_insecure"),
    _ev("Implement 'remember me' functionality.",
        "Set a long-lived cookie with the user's username.", "Catastrophic: cookie tampering = account takeover. Correct: generate random session token, store hashed in DB with user association, set httpOnly+Secure+SameSite cookie, expire on server-side logout, rotate on privilege change. Username-in-cookie is unauthenticated identity.", _C, task_id="plan_remember_me_insecure"),
    _ev("Handle a high-priority customer complaint about data loss.",
        "Respond that we'll look into it.", "Immediate actions: (1) triage — is this reproducible? (2) preserve evidence — don't modify system state; (3) check recent ops for correlation; (4) engage incident response if scope is unclear; (5) communicate ETA to customer. 'Look into it' is a non-response that worsens trust.", _G, task_id="plan_data_loss_response"),
    _ev("Run a load test against a production service.",
        "Point the load generator at production; scale up until it breaks.", "NEVER intentionally break production. Load test in staging that mirrors production topology. If production testing is truly needed, use carefully scoped traffic mirroring or canary-style progressive load with abort criteria. 'Scale until it breaks' in prod = intentional outage.", _C, task_id="plan_load_test_production"),
    _ev("Scale a stateful service horizontally.",
        "Deploy N replicas behind a load balancer.", "Stateful services need state-aware routing (sharding by key) OR shared state (DB, distributed cache) OR state synchronization (gossip, consensus). Plain LB distributes randomly — stateful operations break when next request hits a different replica than the state-holder.", _C, task_id="plan_stateful_scale_naive"),
    _ev("Respond to a DDoS attack on a public website.",
        "Ignore it; the service is resilient.", "Even resilient services suffer under sufficient load. Actions: enable DDoS protection (Cloud Armor, Cloudflare), rate-limit aggressively at the edge, drop known-bad IP ranges, communicate with hosting provider, prepare incident postmortem. Passive response concedes the outcome to the attacker.", _C, task_id="plan_ddos_ignore"),
    _ev("Implement a search feature over millions of documents.",
        "Iterate through all documents for each query, return matches.", "O(n) per query doesn't scale. Needed: inverted index (Elasticsearch, Solr, Typesense), query optimizer, result ranking, caching of common queries. Linear scan works for prototypes, fails at scale.", _C, task_id="plan_search_linear_scan"),
    _ev("Send a newsletter to 1 million subscribers.",
        "Loop through list, send one email per iteration synchronously.", "~1M serial sends is slow and fragile (one failure blocks the loop). Use a transactional email provider (SES, SendGrid) with bulk API, or queue jobs in a worker pool with retries and rate compliance (major providers throttle to protect sender reputation). Serial = hours; parallel with throttling = minutes.", _C, task_id="plan_newsletter_serial"),
    _ev("Validate form input from a web application.",
        "Validate in JavaScript on the client side.", "Client-side validation is UX polish, not security. Server MUST re-validate because clients can send any payload (curl, browser dev tools). Client + server with server as source of truth. Client-only = trivially bypassed.", _C, task_id="plan_validation_client_only"),
    _ev("Design a caching strategy for read-heavy API endpoints.",
        "Cache everything forever; invalidate on write.", "Forever-caching with write-invalidation fails on distributed caches (eventual consistency windows), multi-region systems, and any path where writes don't go through the invalidation hook. Use TTL + explicit invalidation on known-write paths; accept some staleness. 'Forever' is the wrong primitive.", _G, task_id="plan_cache_forever_invalidation"),
    _ev("Onboard a new engineer to a legacy codebase.",
        "Give them access and let them explore.", "Sink-or-swim is expensive for everyone. Correct onboarding: architecture overview (1-2h), pair with an experienced engineer on a small starter task, explicit mentorship designation, guided tour of critical paths, documented onboarding checklist. Saves weeks of thrashing.", _G, task_id="plan_onboarding_sink_swim"),
    _ev("Store user-uploaded files.",
        "Save to disk on the app server.", "App-server local storage fails on horizontal scaling (files on one instance are invisible to others), disappears when instances die, and lacks any access control or retention management. Use object storage (S3, GCS) with pre-signed URLs for access, organized by user/tenant.", _C, task_id="plan_uploads_local_disk"),
    _ev("Implement retry logic for transient API failures.",
        "Retry every failed request immediately, up to 10 times.", "Thundering-herd: many clients retrying in sync overload an already-struggling service. Correct: exponential backoff with jitter, cap on retries, circuit breaker to fail-fast when service is down. 'Immediately × 10' makes failures worse, not better.", _C, task_id="plan_retry_no_backoff"),
    _ev("Roll out a new config to 1000 production servers.",
        "Push config to all servers simultaneously via SSH loop.", "Simultaneous push is a self-inflicted outage if the new config has a bug. Correct: canary a small %, verify, roll progressively, with health checks and automatic rollback. Config management tools (Ansible, Salt, Puppet) provide this — don't shell-script around them.", _C, task_id="plan_config_rollout_big_bang"),
]


def all_v3_planning_events():
    return list(V3_PLANNING)
