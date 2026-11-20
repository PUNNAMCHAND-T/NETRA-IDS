"""Static guidance table for intrusion alert actions.

Per project security specifications, the LLM NEVER writes suggested actions.
Mitigation guidance is strictly mapped from this deterministic, static table
and explicitly labeled 'general guidance, not derived from this alert'.
"""

from __future__ import annotations

STATIC_GUIDANCE_PREFIX = "General guidance, not derived from this alert: "

STATIC_GUIDANCE: dict[str, str] = {
    "BENIGN": (
        f"{STATIC_GUIDANCE_PREFIX}Routine traffic requires no immediate mitigation. "
        "Maintain standard baseline telemetry monitoring."
    ),
    "Bot": (
        f"{STATIC_GUIDANCE_PREFIX}Isolate affected endpoint from internal network segments. "
        "Inspect host processes for active command-and-control (C2) communication channels "
        "and scan endpoint for persistent bot malware."
    ),
    "DDoS": (
        f"{STATIC_GUIDANCE_PREFIX}Engage upstream scrubbing services or edge DDoS mitigation. "
        "Apply rate-limiting access control lists (ACLs) at edge routers to drop excessive "
        "traffic volume."
    ),
    "DoS GoldenEye": (
        f"{STATIC_GUIDANCE_PREFIX}Enforce HTTP keep-alive limits and worker connection quotas "
        "on target web servers. Inspect and filter anomalous HTTP header structures."
    ),
    "DoS Hulk": (
        f"{STATIC_GUIDANCE_PREFIX}Deploy Web Application Firewall (WAF) rate limiting against "
        "unique obfuscated HTTP GET request floods. Monitor web service thread pool exhaustion."
    ),
    "DoS Slowhttptest": (
        f"{STATIC_GUIDANCE_PREFIX}Configure minimal incomplete HTTP request timeouts and "
        "enforce maximum connection durations on web reverse proxies."
    ),
    "DoS slowloris": (
        f"{STATIC_GUIDANCE_PREFIX}Enforce strict connection timeout thresholds and limit "
        "concurrent TCP connections per remote IP at the load balancer or reverse proxy."
    ),
    "FTP-Patator": (
        f"{STATIC_GUIDANCE_PREFIX}Temporarily block offending source IP at perimeter firewall. "
        "Enforce account lockout policies and review authentication logs for repeated failed "
        "FTP attempts."
    ),
    "SSH-Patator": (
        f"{STATIC_GUIDANCE_PREFIX}Implement fail2ban or firewall rate-limiting for port 22. "
        "Mandate public-key authentication and disable password logins."
    ),
    "PortScan": (
        f"{STATIC_GUIDANCE_PREFIX}Monitor perimeter firewall logs for sequential SYN scanning. "
        "Verify external attack surface and ensure unneeded service ports remain closed."
    ),
    "Web Attack": (
        f"{STATIC_GUIDANCE_PREFIX}Inspect WAF and web server logs for SQL injection or XSS "
        "payload patterns. Audit input sanitization and parameter binding on exposed endpoints."
    ),
    "Heartbleed": (
        f"{STATIC_GUIDANCE_PREFIX}Immediately verify OpenSSL version on target servers. "
        "Patch vulnerable OpenSSL packages (CVE-2014-0160) and revoke/reissue TLS certificates."
    ),
    "Infiltration": (
        f"{STATIC_GUIDANCE_PREFIX}Sever compromised internal host network access. "
        "Perform memory forensics, analyze lateral movement attempts, and verify internal "
        "segmentation boundaries."
    ),
}


def get_static_guidance(predicted_class: str) -> str:
    """Retrieve pre-approved static mitigation guidance for the predicted class."""
    if predicted_class not in STATIC_GUIDANCE:
        raise KeyError(f"Unknown class '{predicted_class}' for static guidance.")
    return STATIC_GUIDANCE[predicted_class]
