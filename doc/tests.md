


<details>
<summary>Gate tests </summary> 

1. Allows assigned patients and logs ALLOW.
2. Blocks unassigned patients and logs DENY.
3. Blocks over-quota requests and logs RATE_LIMITED.
4. Fails closed if the usage RPC errors out.
5. Marks session expired=True if both token validation and refresh fail.
6. Silently refreshes an expired access_token using refresh_token and re-authenticates PostgREST.
7. Blocks an otherwise allowed request (AuditError) if writing to audit_log fails.
8. Fails closed if the care_team lookup throws an error.

</details>


<details>
<summary>Sign-in error</summary> 

9. Returns a generic "Invalid email or password."

</details>

<details>
<summary>Access keys testing</summary> 

10. Rejects privileged admin keys (service_role JWTs and sb_secret_...).
11. Accepts public client keys (anon JWTs and sb_publishable_...).

</details>

<details>
<summary>Redaction tests </summary> 

12. Scrubs JWTs, secret keys, and emails from logs/traces.
13. When ```n``` threads initialize the redactor simultaneously, ensure a half-built list never lets a patient name slip through unredacted.




<details>

<summary> RPC (Remote Procedure Call) </summary> 

- ```threading.Lock``` in ```safety.py``` coordinates threads inside one Python process

- If Posit Connect Cloud runs multiple worker processes, then we would need a database-level RPC transaction lock (```pg_advisory_xact_lock```) to serialize quota checks globally across all ```Streamlit``` workers.

</details>


</details>
