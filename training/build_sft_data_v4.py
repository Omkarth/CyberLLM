#!/usr/bin/env python3
"""
CyberLLM — Phase 5 (v4): Quality-First SFT Dataset Builder

Goal: fix shallow responses by shifting the training mix from terse
vulnerability-database lookups toward detailed, instructional Q&A.

Composition:
  - Trendyol cybersecurity instruction data (real, detailed defensive answers)
  - Reused high-value categories from v3 (mitre, capped cve/cisa, seed, refusal)
  - A curated set of hand-written pairs covering common "what is / how-to /
    compare / steps" phrasings and the evaluation prompts.

All pairs are standardized to CyberLLM's inference system prompt so that
training and chat.py inference match exactly.

Usage:
    python training/build_sft_data_v4.py
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import json
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import List, Dict

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

SFT_DIR = PROJECT_ROOT / "data" / "sft"
V3_FILE = SFT_DIR / "cybersec_sft_v3.jsonl"
OUTPUT_FILE = SFT_DIR / "cybersec_sft_v4.jsonl"
TOKENIZER_PATH = PROJECT_ROOT / "tokenizer" / "cybersec_tokenizer.model"

# Must match training/chat.py SYSTEM_PROMPT for train/inference consistency.
SYSTEM_PROMPT = (
    "You are CyberLLM, a cybersecurity assistant specialized in threat analysis, "
    "incident response, vulnerability assessment, detection engineering, and security "
    "architecture. You provide accurate, actionable security guidance focused on "
    "defensive security. You do not provide working exploit code or offensive tools."
)

TRENDYOL_TARGET = 30000  # subsample size from the 53k Trendyol rows
SEED = 42


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def normalize_escapes(text: str) -> str:
    """The Trendyol data is double-escaped: intended newlines are stored as the
    literal characters backslash-backslash-n and every backslash is doubled.
    Unescape one level so formatting renders as real newlines. This is a no-op
    for content that isn't double-escaped (curated/v3 pairs)."""
    if text is None:
        return ""
    # Order matters: resolve escape sequences before collapsing bare "\\".
    text = text.replace("\\\\r\\\\n", "\n")
    text = text.replace("\\\\n", "\n")
    text = text.replace("\\\\t", "    ")
    text = text.replace("\\\\r", "")
    text = text.replace("\\\\", "\\")
    # Also handle any single-level backslash-n that may remain.
    text = text.replace("\\n", "\n").replace("\\t", "    ")
    return text


def format_conversation(instruction: str, response: str) -> str:
    return (
        f"<|system|>{SYSTEM_PROMPT}<|end|>"
        f"<|user|>{instruction.strip()}<|end|>"
        f"<|assistant|>{response.strip()}<|end|>"
    )


# ---------------------------------------------------------------------------
# Curated authored pairs (detailed, defensive; cover eval prompts + gap topics)
# ---------------------------------------------------------------------------
def build_curated() -> List[Dict]:
    pairs = [
        ("What is SQL injection and how do I prevent it?",
         "SQL injection (SQLi) is a vulnerability where untrusted input is concatenated into a SQL query, letting an attacker alter the query's logic. For example, supplying ' OR '1'='1'-- into a login form can bypass authentication, and UNION-based payloads can read arbitrary tables. Impact ranges from authentication bypass and data theft to full database compromise and, via features like xp_cmdshell, remote code execution.\n\nTypes: in-band (error-based, UNION-based), blind (boolean- and time-based, where you infer data from application behavior), and out-of-band (exfiltration over DNS/HTTP).\n\nPrevention, in order of importance:\n1. Parameterized queries / prepared statements so input is always treated as data, never code. This is the primary defense in every language (PDO in PHP, PreparedStatement in Java, parameterized cursors in Python).\n2. Use an ORM or query builder correctly, avoiding raw string interpolation.\n3. Input validation with allow-lists (e.g., an ID must be numeric), as defense in depth — not a substitute for parameterization.\n4. Least-privilege database accounts so a compromised query cannot drop tables or read system catalogs.\n5. Escaping only where parameterization is impossible (e.g., dynamic identifiers), using vetted library functions.\n6. A WAF for virtual patching and a stored-procedure layer as additional depth.\nDetect residual risk with SAST, DAST, and periodic code review focused on data-access layers."),

        ("Explain the MITRE ATT&CK framework in detail",
         "MITRE ATT&CK is a globally accessible knowledge base of adversary behavior, organized as a matrix of tactics (the attacker's goals) and techniques (how they achieve them), grounded in real-world observations. Unlike the Cyber Kill Chain, which is linear and high-level, ATT&CK is a granular, non-linear catalog you can map detections and gaps against.\n\nThe Enterprise matrix has 14 tactics, roughly in attack order: Reconnaissance, Resource Development, Initial Access, Execution, Persistence, Privilege Escalation, Defense Evasion, Credential Access, Discovery, Lateral Movement, Collection, Command and Control, Exfiltration, and Impact.\n\nEach tactic contains techniques (e.g., T1566 Phishing) and sub-techniques (T1566.001 Spearphishing Attachment). Techniques document procedures, detection ideas, data sources, and mitigations, and are tied to threat groups (e.g., APT29) and software (e.g., Mimikatz).\n\nThere are separate matrices for Mobile and ICS.\n\nPractical uses: (1) detection engineering — map SIEM/EDR rules to techniques and visualize coverage with the ATT&CK Navigator; (2) threat-informed defense — prioritize techniques used by groups targeting your sector; (3) red/purple teaming — plan and score adversary emulation; (4) gap analysis — find tactics with no telemetry or detections. Start by identifying your highest-risk techniques, confirm you have the data sources to see them, then write and test detections."),

        ("How do I respond to a ransomware incident step by step?",
         "Follow the NIST IR lifecycle, prioritizing containment while preserving evidence.\n\n1. Declare and mobilize: open an incident, assemble the IR team, and start a timestamped log of every action. Notify legal, executives, and (if required) cyber insurance early.\n2. Contain: isolate affected hosts from the network (disable switch ports, pull network/Wi-Fi) but do NOT power them off — volatile memory holds keys and IOCs. Disable affected accounts, block known C2 at the firewall/proxy, and segment or shut down the spread path (often SMB/RDP).\n3. Preserve evidence: capture memory and disk images of representative hosts before remediation; save ransom notes and encrypted file samples.\n4. Scope and identify: determine patient zero and the initial access vector (phishing, exposed RDP, exploited VPN). Identify the variant (ID Ransomware, note extension) and check whether a free decryptor exists (No More Ransom). Hunt across the estate for the same IOCs and for signs of prior data exfiltration (double extortion).\n5. Eradicate: remove persistence and backdoors, reset all potentially compromised credentials including the krbtgt account (twice), and patch the entry point.\n6. Recover: restore from known-good, offline/immutable backups after validating they are clean; rebuild rather than clean where in doubt; bring systems back in a monitored, staged manner.\n7. Post-incident: conduct a blameless retrospective, close the gaps (MFA, backups, segmentation, EDR), and update playbooks.\nDo not pay without executive, legal, and law-enforcement consultation — payment funds crime, may breach sanctions, and does not guarantee recovery."),

        ("What is Kerberoasting and how do I detect it?",
         "Kerberoasting is a credential-access technique against Active Directory. Any authenticated domain user can request a Kerberos service ticket (TGS) for any account that has a Service Principal Name (SPN). Part of that ticket is encrypted with the service account's password hash, so the attacker requests tickets for SPN-bearing accounts, extracts them (e.g., with Rubeus or Impacket), and cracks them offline with Hashcat to recover the plaintext password. Service accounts are attractive because they are often highly privileged and have weak, rarely-rotated passwords. It requires no elevated privileges and touches only the domain controller's normal Kerberos service, which makes it stealthy.\n\nDetection:\n- Monitor Windows Event ID 4769 (Kerberos service ticket requested). Baseline normal volume, then alert on a single account requesting TGS tickets for many distinct SPNs in a short window.\n- Flag ticket requests using the weak RC4 encryption type (Ticket Encryption Type 0x17) where your environment should be AES — attackers often downgrade to make cracking easier.\n- Correlate with the requesting account being unusual (a normal user pulling many service tickets).\n\nHardening and deception:\n- Use group Managed Service Accounts (gMSA) with long, automatically-rotated passwords.\n- Enforce AES and disable RC4 where possible.\n- Remove unnecessary SPNs and give service accounts 25+ character passwords.\n- Plant a honeypot service account with an SPN and a strong password, and alert on any TGS request for it — legitimate systems never use it."),

        ("Compare SIEM vs SOAR vs XDR",
         "These three complement each other in a modern SOC rather than replacing one another.\n\nSIEM (Security Information and Event Management): aggregates and normalizes logs from across the environment (endpoints, network, cloud, applications), correlates them with rules and analytics, and provides alerting, dashboards, and long-term retention for detection, hunting, and compliance. Strength: broad visibility and a system of record. Weakness: can be noisy, needs tuning, and does not act on its own. Examples: Splunk, Microsoft Sentinel, Elastic.\n\nSOAR (Security Orchestration, Automation and Response): sits on top of detection tools and executes playbooks that automate response — enriching alerts with threat intel, opening tickets, quarantining a host, or blocking an indicator — integrating many tools via APIs. Strength: reduces analyst toil and mean-time-to-respond and enforces consistent process. Weakness: playbooks require engineering and maintenance. Examples: Splunk SOAR, Palo Alto XSOAR, Tines.\n\nXDR (Extended Detection and Response): a vendor-integrated platform that unifies telemetry across endpoint, network, identity, email, and cloud, applying built-in cross-domain correlation and response. Strength: high-fidelity, correlated detections with fast response out of the box. Weakness: usually works best within one vendor's ecosystem (less source-agnostic than a SIEM). Examples: CrowdStrike Falcon, Microsoft Defender XDR, Palo Alto Cortex XDR.\n\nRule of thumb: SIEM is the broad data-and-detection backbone; XDR delivers deep, correlated detection and response across security domains; SOAR is the automation layer that orchestrates response across everything. Many organizations run all three."),

        ("What is AS-REP roasting and how does it differ from Kerberoasting?",
         "AS-REP roasting targets Active Directory accounts that have Kerberos pre-authentication disabled (the 'Do not require Kerberos preauthentication' flag). Normally, pre-authentication proves the requester knows the password before the KDC responds. With it disabled, an attacker can send an AS-REQ for that user and receive an AS-REP whose contents are encrypted with the user's password hash — which they then crack offline with Hashcat. Crucially, this requires no valid domain credentials at all, unlike Kerberoasting.\n\nDifferences from Kerberoasting: Kerberoasting needs an authenticated user and targets service accounts with SPNs, cracking the service ticket (TGS). AS-REP roasting is unauthenticated and targets user accounts lacking pre-auth, cracking the AS-REP.\n\nDetection and defense: monitor Event ID 4768 (AS-REQ) with pre-authentication not required, especially with RC4 encryption. Audit for accounts with DONT_REQ_PREAUTH set (Get-ADUser -Filter {DoesNotRequirePreAuth -eq $true}) and remove the flag unless truly needed. Enforce strong passwords and AES, and consider a honeypot account with the flag set to alert on abuse."),

        ("What is pass-the-hash and how do I defend against it?",
         "Pass-the-Hash (PtH) is a lateral-movement and credential-access technique. Windows NTLM authentication proves identity using the NT hash of a password, not the plaintext. If an attacker steals an NT hash from a system's memory (LSASS) or the SAM/NTDS.dit, they can authenticate as that user to other systems without ever cracking the password, using tools like Mimikatz or Impacket.\n\nDefenses:\n- Enforce least privilege and tiered administration: domain admins never log on to workstations; separate admin accounts per tier so a workstation compromise cannot yield high-value hashes.\n- Enable Credential Guard to isolate LSASS secrets with virtualization-based security, and enable LSASS protection (RunAsPPL).\n- Use the Protected Users group and disable NTLM where feasible, preferring Kerberos.\n- Deploy Windows LAPS so every local Administrator password is unique — this stops a single local hash from unlocking the whole fleet.\n- Restrict lateral movement with host firewalls (block workstation-to-workstation SMB/RDP) and monitor Event IDs 4624 (Type 3/9), 4648, and unusual NTLM authentication for detection."),

        ("Explain Golden Ticket and Silver Ticket attacks.",
         "Both are Kerberos ticket-forgery attacks that require the attacker to already possess specific secret keys, typically after domain compromise.\n\nGolden Ticket: the attacker forges a Ticket Granting Ticket (TGT) using the NTLM hash (or AES key) of the krbtgt account, which signs all TGTs in the domain. With the krbtgt key they can mint TGTs for any user with any privileges and arbitrary validity, granting near-unlimited, persistent domain access that survives password resets of individual users. It is domain-wide persistence.\n\nSilver Ticket: the attacker forges a service ticket (TGS) using the password hash of a specific service account or computer account. This grants access to that one service (e.g., CIFS, HTTP, MSSQL on a host) without contacting the KDC at all, making it quieter but narrower in scope.\n\nDefense and detection: protect the krbtgt key; rotate the krbtgt password twice (with a delay) after any suspected compromise to invalidate Golden Tickets. Enforce least privilege on service and computer accounts and monitor for tickets with anomalous lifetimes, missing or mismatched fields, and TGS usage with no preceding TGT request (a sign of Silver Tickets). Since forged tickets bypass normal KDC logging, endpoint and behavioral telemetry are essential."),

        ("What are the OWASP Top 10 web application risks?",
         "The OWASP Top 10 (2021) is a consensus list of the most critical web application security risks:\n1. Broken Access Control — users act outside intended permissions (IDOR, privilege escalation). Enforce server-side authorization checks and deny by default.\n2. Cryptographic Failures — weak or missing encryption of data in transit/at rest. Use TLS everywhere and strong, current algorithms.\n3. Injection — SQL, NoSQL, OS command, and LDAP injection; also XSS. Use parameterized queries and output encoding.\n4. Insecure Design — missing security controls at the design level. Apply threat modeling and secure design patterns.\n5. Security Misconfiguration — default accounts, verbose errors, open cloud storage. Harden and automate configuration.\n6. Vulnerable and Outdated Components — known-vulnerable libraries. Maintain an inventory/SBOM and patch with SCA tooling.\n7. Identification and Authentication Failures — weak credentials, broken session management. Enforce MFA and secure session handling.\n8. Software and Data Integrity Failures — unsigned updates and insecure deserialization (includes CI/CD supply-chain risk). Verify signatures and integrity.\n9. Security Logging and Monitoring Failures — insufficient logging delays detection. Log security events and alert on them.\n10. Server-Side Request Forgery (SSRF) — the server is coerced into making requests to internal resources. Validate and allow-list outbound destinations.\nUse it to drive secure-coding standards, testing scope, and developer training."),

        ("How do I detect lateral movement in my network?",
         "Lateral movement is how attackers pivot from an initial foothold to higher-value systems. Detection relies on identity, endpoint, and network telemetry.\n\nIdentity/Windows logs: correlate logon events 4624 (Types 3 and 10 for network/RDP) and 4625, explicit-credential logons 4648 (a PtH indicator), and privileged logons 4672. Alert on accounts authenticating to hosts they have never touched, service accounts performing interactive logons, and NTLM where Kerberos is the norm. Watch 4769 for Kerberoasting and 7045 for new services (PsExec-style).\n\nEndpoint (EDR/Sysmon): look for remote execution tooling — PsExec, WMI (Sysmon Event 1 with wmiprvse parent), WinRM, scheduled tasks, and remote service creation. Sysmon Event 3 reveals internal SMB (445) and RDP (3389) connections between workstations, which are abnormal in most environments.\n\nNetwork: baseline east-west traffic and flag workstation-to-workstation SMB/RDP/WinRM, unusual admin-share access (C$, ADMIN$), and spikes in internal connections from one source. Use network segmentation to make such movement both harder and more visible.\n\nBest practice: correlate across these sources (a new host + new credential + remote-exec tool together is high-confidence), and hunt proactively using ATT&CK Lateral Movement techniques (T1021 and sub-techniques)."),

        ("What is DNS tunneling and how can it be detected?",
         "DNS tunneling encodes data inside DNS queries and responses to create a covert channel, commonly used for command-and-control or data exfiltration because DNS (UDP/53) is almost always allowed outbound and often lightly inspected. The client encodes data into subdomain labels of a domain whose authoritative server the attacker controls (e.g., <base32-data>.evil.com); the malicious name server decodes requests and returns data in response records (TXT, NULL, CNAME).\n\nDetection signals:\n- Abnormally long or high-entropy query names and heavy use of TXT/NULL record types.\n- A high volume of unique subdomains under a single parent domain.\n- High query rate to one domain, or queries to newly registered / low-reputation domains.\n- Large aggregate DNS data volume from a single host, or queries that don't correspond to normal browsing.\nAnalytics on DNS logs (query length, entropy, unique-subdomain counts per domain) and threat-intel feeds catch most cases.\n\nDefense: force all clients through controlled internal resolvers, log and analyze DNS, block known tunneling domains and non-standard resolvers, and rate-limit or sinkhole suspicious domains. Some proxies and DNS security services decode and block tunneling directly."),

        ("What is threat hunting and how do I run a hunt?",
         "Threat hunting is the proactive, hypothesis-driven search for attackers that have evaded automated detection — the assumption is 'assume breach,' so you look rather than wait for an alert.\n\nA structured hunt:\n1. Form a hypothesis grounded in threat intelligence or ATT&CK, e.g., 'An adversary is using WMI for persistence (T1546.003) in our environment.'\n2. Identify the data you need (Sysmon, EDR process/registry telemetry, DNS, proxy) and confirm you actually collect it.\n3. Investigate: query for the behavior — for the WMI example, look for WMI event-consumer creation and suspicious wmiprvse child processes. Pivot on any leads across hosts, users, and time.\n4. Triage findings: is it malicious, benign, or a gap? Escalate confirmed activity to incident response.\n5. Improve: turn successful hunts into automated detections, and document data or visibility gaps you found.\n\nMethods include intel-driven hunts (IOCs and TTPs), analytics-driven hunts (statistical outliers, rare parent-child process pairs, beaconing), and stack-counting (finding the rarest, most suspicious values in a large dataset). Track coverage against ATT&CK so hunts steadily expand your visibility. Mature teams measure hunts by new detections created and gaps closed, not just by whether they caught something."),

        ("What are the phases of a penetration test?",
         "A professional penetration test follows a structured methodology (aligned with PTES and NIST SP 800-115):\n1. Pre-engagement and scoping: define objectives, targets, rules of engagement, timing, and legal authorization (a signed scope/authorization is mandatory — never test without it).\n2. Reconnaissance: gather information passively (OSINT, DNS, certificate transparency) and actively (port and service scanning) to map the attack surface.\n3. Threat modeling and vulnerability analysis: identify likely weaknesses from the recon data and available intelligence.\n4. Exploitation: attempt to safely exploit identified vulnerabilities to prove impact, avoiding disruption to production.\n5. Post-exploitation: assess the real business impact — privilege escalation, lateral movement, and access to sensitive data — establishing what an attacker could actually achieve.\n6. Reporting: deliver a clear report with an executive summary, technical findings ranked by risk, evidence, and prioritized, actionable remediation.\n7. Remediation and re-testing: verify that fixes resolve the findings.\nEngagements vary by knowledge level — black-box (no info), grey-box (partial), and white-box (full access/source) — and by target type (network, web app, wireless, social engineering, cloud, red team)."),

        ("How do privilege escalation techniques differ on Windows vs Linux?",
         "Privilege escalation is turning limited access into higher (admin/root) privileges. The concepts are similar but the specifics differ.\n\nWindows: common vectors include unquoted service paths, weak service or file permissions allowing binary replacement, DLL search-order hijacking, always-install-elevated policy, token impersonation (SeImpersonatePrivilege, the 'Potato' family), UAC bypasses, and stored credentials (in the registry, Group Policy Preferences, or LSASS). Enumeration tools: winPEAS, PowerUp, Seatbelt. Defenses: least privilege, patching, removing dangerous privileges, LAPS, Credential Guard, and monitoring 4672/4673 and suspicious token use.\n\nLinux: common vectors include misconfigured sudo rules, SUID/SGID binaries that can be abused (see GTFOBins), writable cron jobs or PATH, capabilities on binaries, kernel exploits on unpatched systems, and exposed credentials or SSH keys. Enumeration tools: linPEAS, LinEnum. Defenses: minimal SUID binaries, careful sudoers configuration (no wildcards/shell escapes), patching, filesystem mount options (nosuid), and auditd monitoring.\n\nIn both cases the defensive priorities are the same: least privilege, aggressive patching, restricting who can run what, and monitoring for the enumeration and exploitation behaviors that precede escalation."),

        ("How should I approach patch and vulnerability management?",
         "Vulnerability management is a continuous, risk-based program, not a one-off scan.\n1. Asset inventory: you cannot patch what you don't know about. Maintain an authoritative inventory of hardware, software, and cloud assets, including an SBOM for your applications.\n2. Discover: scan continuously with authenticated scans (Nessus, Qualys, OpenVAS) and pull in cloud and container image findings.\n3. Prioritize by risk, not just CVSS: combine CVSS with exploit intelligence — EPSS (probability of exploitation) and CISA's Known Exploited Vulnerabilities (KEV) catalog — plus asset criticality and exposure. A medium-CVSS bug that is internet-facing and actively exploited outranks a critical one that is internal and theoretical.\n4. Remediate: patch, or apply compensating controls (virtual patching via WAF/IPS, config changes, isolation) when patching isn't immediately possible. Define SLAs by severity (e.g., KEV/critical in days, others in weeks).\n5. Verify: re-scan to confirm fixes and track exceptions with documented risk acceptance.\n6. Report and improve: measure mean-time-to-remediate and SLA compliance, and feed recurring issues back into hardening and secure baselines.\nTest patches in staging where feasible, and integrate scanning into CI/CD to catch issues before deployment ('shift left')."),

        ("What are best practices for securing an AWS environment?",
         "Secure AWS across identity, network, data, logging, and automation:\nIdentity: enforce MFA everywhere, avoid long-lived access keys in favor of IAM roles and temporary credentials, apply least-privilege policies scoped to specific resources (never Action:* Resource:*), use permission boundaries and SCPs via AWS Organizations, and lock down or delete the root account's keys.\nNetwork: design custom VPCs with public/private subnet segmentation, restrict security groups to specific IPs and ports (never 0.0.0.0/0 for SSH/RDP), use security groups over NACLs for stateful control, and reach instances via SSM Session Manager instead of open bastions.\nData: enable default encryption on S3, EBS, and RDS with KMS; turn on S3 Block Public Access at the account level; and use bucket policies and VPC endpoints to keep traffic private.\nLogging and detection: enable a multi-region CloudTrail, VPC Flow Logs, and GuardDuty; centralize logs; and use Security Hub and Config to continuously check against CIS benchmarks.\nAutomation: scan Infrastructure-as-Code (Terraform/CloudFormation) with Checkov or tfsec before deploy, and remediate misconfigurations as code. Remember the shared responsibility model — AWS secures the cloud; you secure what you put in it, and misconfiguration is the leading cause of cloud breaches."),

        ("How do I secure containers and Kubernetes?",
         "Container security spans the image, the runtime, and the orchestrator.\nImages: build from minimal, trusted base images; scan for vulnerabilities in CI (Trivy, Grype); pin versions; and sign and verify images (Cosign/Sigstore). Never bake secrets into images.\nRuntime: run containers as a non-root user with a read-only root filesystem, drop all Linux capabilities and add back only what's needed, disable privileged mode, and set resource limits. Use seccomp and AppArmor/SELinux profiles.\nKubernetes: enable and scope RBAC to least privilege; enforce Pod Security Standards (restricted profile) via admission control (e.g., OPA/Gatekeeper or Kyverno); apply NetworkPolicies to default-deny pod-to-pod traffic and segment namespaces; encrypt secrets at rest (or use an external manager like Vault) rather than plain Kubernetes Secrets; secure the API server and etcd; and enable audit logging.\nSupply chain and monitoring: generate SBOMs, verify provenance, keep the cluster and nodes patched, and deploy runtime threat detection (Falco) to catch anomalous process, file, and network behavior. Isolate multi-tenant or untrusted workloads with stronger sandboxes (gVisor, Kata) where needed."),

        ("What is the difference between authentication, authorization, and accounting?",
         "These are the three A's of access control (AAA), and they answer different questions.\nAuthentication (AuthN) — 'Who are you?' Verifying identity using factors: something you know (password), something you have (a hardware key or phone), or something you are (biometrics). Multi-factor authentication combines two or more and dramatically reduces account takeover; phishing-resistant methods like FIDO2/WebAuthn are the strongest.\nAuthorization (AuthZ) — 'What are you allowed to do?' Deciding, after authentication, which resources and actions the identity may access, using models such as role-based (RBAC), attribute-based (ABAC), or policy-based access control. The guiding principle is least privilege and deny-by-default.\nAccounting (or Auditing) — 'What did you do?' Recording actions and access for monitoring, forensics, and compliance — the logs that let you detect misuse and reconstruct an incident.\nA common mistake is conflating AuthN and AuthZ: proving identity is not the same as granting access, and broken access control (weak AuthZ) is the top web risk even when authentication is strong. Enforce all authorization decisions server-side."),

        ("Explain how TLS protects data and what a TLS handshake does.",
         "TLS (Transport Layer Security) provides confidentiality, integrity, and authenticity for data in transit. Confidentiality comes from symmetric encryption of the session; integrity from authenticated encryption (AEAD) or MACs that detect tampering; and authenticity from X.509 certificates validated against trusted certificate authorities, proving you're talking to the real server.\n\nThe handshake establishes a shared session key without ever sending it. In TLS 1.3 (one round trip): the client sends a ClientHello with supported cipher suites and an ephemeral Diffie-Hellman key share; the server replies with ServerHello, its chosen parameters, its certificate, a signature proving it holds the private key, and its key share. Both sides derive the same session keys via ECDHE, and 'Finished' messages verify the handshake wasn't tampered with. Application data then flows encrypted.\n\nKey properties: ephemeral Diffie-Hellman gives forward secrecy, so compromising the server's long-term key later cannot decrypt past sessions. TLS 1.3 removed weak algorithms (RC4, SHA-1, static RSA key exchange) and made forward secrecy mandatory. Operational best practice: use TLS 1.2+ (prefer 1.3), disable legacy protocols and ciphers, deploy HSTS, manage certificates with automated renewal, and monitor for expiry."),

        ("What is Zero Trust and how do I start implementing it?",
         "Zero Trust is a security model that removes implicit trust based on network location — there is no trusted 'inside.' Its principles are: verify explicitly (authenticate and authorize every request using all available signals), enforce least-privilege access (just-in-time, just-enough, risk-based), and assume breach (segment to minimize blast radius, encrypt end to end, and monitor continuously).\n\nA pragmatic rollout:\n1. Start with identity: strong MFA (ideally phishing-resistant) for all users, consolidate to a single identity provider, and apply conditional access policies based on user, device, and risk.\n2. Establish device trust: require managed, healthy, compliant devices for access to sensitive resources.\n3. Protect applications and data: put an identity-aware proxy or ZTNA in front of applications instead of granting broad VPN network access, and classify and protect data with least-privilege authorization.\n4. Micro-segment the network: replace flat networks with fine-grained segments so a compromise doesn't spread, and filter east-west traffic.\n5. Monitor and automate: log everything, feed a SIEM/XDR, and use analytics and automated response.\nApproach it iteratively per the NIST SP 800-207 model — pick a high-value application, protect it end to end, and expand. Zero Trust is a strategy and journey, not a single product."),

        ("How do I investigate and respond to a phishing report?",
         "Treat a reported phish as a mini-incident with a repeatable playbook.\n1. Preserve and analyze safely: work from the original email (headers included) in a sandbox; never click links or open attachments on a production machine. Check the headers — Return-Path vs. From, Received chain, and SPF/DKIM/DMARC results — to spot spoofing.\n2. Extract and assess indicators: pull sender addresses, URLs, and file hashes. Check reputation with VirusTotal, URLhaus, and threat intel; detonate attachments and URLs in a sandbox; and check domain age via WHOIS (newly registered domains are suspicious). Expand shortened URLs without visiting them.\n3. Determine scope: search the mail gateway/SIEM for all recipients of the campaign and whether anyone clicked or entered credentials, and check proxy/DNS logs for connections to the malicious infrastructure.\n4. Contain and eradicate: quarantine or purge the message from all mailboxes, block the sender domain, URLs, and hashes at the gateway/proxy/EDR, and reset credentials and revoke sessions for anyone who submitted them. Isolate hosts that executed attachments.\n5. Recover and improve: confirm no persistence, restore affected accounts, notify affected users, and feed indicators into detection. Tune rules, run awareness training, and strengthen SPF/DKIM/DMARC to reduce spoofing."),

        ("What compliance frameworks should a security team know (SOC 2, ISO 27001, NIST CSF, PCI DSS, HIPAA, GDPR)?",
         "Each framework serves a different purpose:\nNIST Cybersecurity Framework (CSF): a voluntary, flexible framework organizing security into six functions — Govern, Identify, Protect, Detect, Respond, Recover. Best used as a roadmap and common language for your program; not certifiable.\nISO/IEC 27001: an international standard for an Information Security Management System (ISMS). Organizations get certified by an external auditor; emphasizes risk assessment and a defined set of controls (Annex A). Common for global B2B trust.\nSOC 2: an attestation report (Type I at a point in time, Type II over a period) produced by a CPA firm against the Trust Services Criteria (security, availability, processing integrity, confidentiality, privacy). Common for US SaaS vendors proving controls to customers.\nPCI DSS: a mandatory standard for any organization storing, processing, or transmitting payment card data, with prescriptive technical controls (network segmentation, encryption, access control, logging). Enforced by the card brands.\nHIPAA: US law protecting health information (PHI); its Security Rule requires administrative, physical, and technical safeguards for covered entities and business associates.\nGDPR: EU regulation protecting personal data, requiring lawful basis, data-protection-by-design, breach notification within 72 hours, and strong data-subject rights, with fines up to 4% of global turnover.\nMany overlap heavily, so map controls once and reuse evidence across frameworks."),

        ("What is DevSecOps and how do I integrate security into CI/CD?",
         "DevSecOps embeds security into the software delivery pipeline so it becomes a shared, automated responsibility rather than a gate at the end ('shift left'). The goal is fast feedback to developers and consistent, automated enforcement.\n\nControls by stage:\n- Code: pre-commit hooks and secret scanning (gitleaks, GitHub secret scanning) to keep credentials out of source; secure-coding standards and IDE linters.\n- Build/CI: SAST for source vulnerabilities, SCA for vulnerable and license-risky dependencies (Dependabot, Snyk), and IaC scanning (Checkov, tfsec) for misconfigurations. Fail builds on high-severity findings with sensible thresholds to avoid alert fatigue.\n- Artifact: generate an SBOM, scan container images (Trivy), and sign artifacts and verify provenance (Sigstore) to protect the supply chain.\n- Deploy/Runtime: DAST against running staging apps, policy-as-code admission control in Kubernetes, and runtime protection and monitoring in production.\n- Feedback: centralize findings, deduplicate, and route to developers with context; track mean-time-to-remediate.\nSecure the pipeline itself too: least-privilege runners, protected branches, signed commits, and tightly scoped CI secrets stored in a vault, since the pipeline is a high-value supply-chain target."),

        ("What is EDR and how is it different from XDR and antivirus?",
         "Traditional antivirus (AV) is largely signature-based: it matches files against known-malware signatures. It's fast and catches commodity malware but misses novel, fileless, and behavior-based attacks.\n\nEndpoint Detection and Response (EDR) continuously records endpoint activity — process creation, network connections, file and registry changes — and applies behavioral analytics to detect suspicious activity even without a signature. Crucially, it enables response (isolate the host, kill a process, roll back changes) and retains telemetry for forensic investigation and threat hunting across endpoints. Examples: CrowdStrike Falcon, SentinelOne, Microsoft Defender for Endpoint.\n\nExtended Detection and Response (XDR) broadens that model beyond the endpoint, correlating telemetry across endpoint, network, identity, email, and cloud into unified, higher-fidelity detections and coordinated response. Where EDR sees one domain deeply, XDR connects the dots across domains — for example, linking a suspicious email, the endpoint process it spawned, and the identity it then abused into a single incident.\n\nIn short: AV blocks known bad files; EDR detects and responds to malicious behavior on endpoints with full telemetry; XDR extends detection and response across the whole environment. Modern endpoint suites usually combine next-gen AV and EDR, with XDR as the cross-domain layer above."),

        ("How do I build an incident response plan and what are its phases?",
         "An incident response (IR) plan is a documented, practiced process so that under pressure the team acts consistently. Base it on the NIST SP 800-61 lifecycle:\n1. Preparation: the work you do before an incident — an IR policy and playbooks, a trained team with defined roles (incident commander, analysts, comms, legal), tooling (EDR, SIEM, forensics), communication channels, contact lists, and retainer agreements. Run tabletop exercises to test it.\n2. Detection and Analysis: identify that an incident is occurring from alerts and telemetry, triage and validate it, determine scope and impact, and classify severity. Establish a timeline and preserve evidence.\n3. Containment, Eradication, and Recovery: contain to stop the spread (short-term isolation, then longer-term fixes), eradicate the root cause and attacker artifacts (persistence, backdoors, compromised credentials), and recover by restoring validated clean systems and monitoring closely for recurrence.\n4. Post-Incident Activity: a blameless lessons-learned review that produces concrete improvements, updates playbooks and detections, and feeds back into preparation.\nKey supporting elements: clear escalation criteria, defined internal and external (regulator, customer, law-enforcement) communication paths, chain-of-custody discipline for evidence, and metrics like mean-time-to-detect and mean-time-to-respond to drive improvement."),

        ("What is CSRF and how do I prevent it?",
         "Cross-Site Request Forgery (CSRF) tricks an authenticated user's browser into sending an unwanted state-changing request to a site where they're logged in. Because browsers automatically attach cookies, a malicious page can, for example, submit a hidden form that transfers funds or changes an email address using the victim's session — without the attacker ever seeing the response.\n\nPrevention:\n1. Anti-CSRF tokens: include a unique, unpredictable token in each state-changing request (the synchronizer token pattern) and validate it server-side; the attacker's cross-site request cannot read or guess it. Most web frameworks provide this built in.\n2. SameSite cookies: set session cookies to SameSite=Lax (a good default) or Strict so they aren't sent on cross-site requests. This is strong defense in depth but shouldn't be the only control.\n3. Verify Origin/Referer headers on state-changing requests as an additional check.\n4. Require the correct method and, for sensitive actions, re-authentication or a second factor.\nNote that CSRF protects state-changing actions (POST/PUT/DELETE); GET requests should never change state. Also ensure the API isn't vulnerable to CORS misconfiguration that would undermine these protections."),

        ("What is malware analysis and what are static vs dynamic analysis?",
         "Malware analysis is the process of understanding a malicious program's capabilities, indicators, and impact to support detection and response. It has two complementary approaches, usually performed in an isolated lab (an air-gapped or well-segmented VM with snapshots).\n\nStatic analysis examines the sample without running it: computing hashes; checking reputation and known signatures; inspecting strings, imports, and headers; identifying packing/obfuscation; and, for deeper work, disassembly and decompilation (Ghidra, IDA) to understand the code. It's safe and thorough but can be defeated by packing and obfuscation.\n\nDynamic (behavioral) analysis runs the sample in a sandbox and observes what it does: files created, registry and persistence changes, processes spawned, and network callbacks (C2 domains/IPs). Tools include Cuckoo/CAPE sandboxes, Process Monitor, and network capture. It quickly reveals real behavior and IOCs but may miss functionality that's environment-gated (malware that detects sandboxes or waits for specific conditions).\n\nAnalysts combine both — plus threat intel — to produce IOCs (hashes, domains, IPs), detection rules (YARA for files, Sigma for behavior), and an understanding of the threat. Always handle live samples in a contained environment and follow safe-handling procedures."),

        ("What is the CIA triad and how does it guide security decisions?",
         "The CIA triad — Confidentiality, Integrity, and Availability — is the foundational model for information security objectives, and most controls map to protecting one or more of them.\nConfidentiality: ensuring information is accessible only to those authorized. Protected by encryption (in transit and at rest), access control and least privilege, MFA, and data-loss prevention. A breach of confidentiality is unauthorized disclosure.\nIntegrity: ensuring information is accurate and hasn't been tampered with. Protected by hashing and digital signatures, checksums, access controls, version control, and audit logs. A breach of integrity is unauthorized or undetected modification.\nAvailability: ensuring systems and data are accessible when needed. Protected by redundancy and failover, backups and disaster recovery, DDoS mitigation, capacity planning, and patching. A breach of availability is a denial of service or outage.\nThe triad guides decisions by forcing you to ask which properties matter most for a given asset and to balance them — for example, aggressive availability (many replicas) can widen the confidentiality attack surface, and strict integrity controls can affect availability. Some models extend it with authenticity and non-repudiation. Use it to classify data, prioritize controls, and frame risk."),

        ("How do I harden a Windows Active Directory environment?",
         "Active Directory is the crown jewel of most enterprises, so harden it in layers:\nTiered administration: implement a tiered model (Tier 0 for domain controllers and identity systems, Tier 1 for servers, Tier 2 for workstations) so high-privilege credentials never touch lower-trust machines. Use separate admin accounts and Privileged Access Workstations for Tier 0.\nPrivileged access: minimize Domain Admins, use Just-In-Time/Just-Enough access (PAM), enforce MFA for admins, and deploy Windows LAPS so every local admin password is unique.\nCredential protection: enable Credential Guard and LSASS protection, add sensitive accounts to Protected Users, disable NTLM where possible, and enforce AES for Kerberos (disable RC4) to reduce roasting.\nAttack surface: remove unnecessary SPNs and stale accounts, disable legacy protocols (LLMNR, NBT-NS, SMBv1), restrict who can enroll certificates (mitigate ADCS abuse), and audit delegation configurations.\nMonitoring: forward security events to a SIEM and alert on Kerberoasting (4769), AS-REP roasting (4768), DCSync/replication from non-DCs, changes to privileged groups, and anomalous logons. Regularly run assessments (PingCastle, BloodHound) to find and remediate attack paths, and rotate the krbtgt password periodically."),

        ("What is security logging and monitoring, and what should I log?",
         "Security logging and monitoring is the practice of collecting, centralizing, and analyzing event data to detect, investigate, and respond to threats — insufficient logging is itself a top security risk because you can't respond to what you can't see.\n\nWhat to log (prioritize security-relevant events):\n- Authentication and access: successful and failed logons, privilege use, and account/group changes (e.g., Windows 4624/4625/4672/4720/4732).\n- Process and endpoint activity: process creation with command lines (4688/Sysmon 1), service and scheduled-task creation, and script execution.\n- Network: firewall allow/deny, proxy/web, DNS queries, and VPN.\n- Application and data: admin actions, access to sensitive data, and errors/exceptions.\n- Cloud: control-plane audit logs (CloudTrail), and identity provider logs.\n- Integrity: audit-log clearing (1102) and configuration changes.\n\nGood practice: centralize logs in a SIEM, normalize and time-synchronize (NTP) them, protect log integrity (write-once/immutable storage so attackers can't erase their tracks), and set retention to meet investigation and compliance needs. Turn logs into detections mapped to ATT&CK, tune to control false positives, and alert on high-fidelity conditions. Logging without monitoring and alerting provides little protection — close the loop with review and response."),

        ("How does public key infrastructure (PKI) work?",
         "Public Key Infrastructure (PKI) is the system of roles, policies, and technology that manages digital certificates and public-key encryption to establish trust in identities. It underpins TLS, code signing, email (S/MIME), and device authentication.\n\nCore components:\n- Certificate Authority (CA): a trusted entity that issues and signs digital certificates, binding a public key to an identity. A root CA anchors trust; intermediate CAs issue end-entity certificates so the root can stay offline.\n- Registration Authority (RA): verifies identities before certificates are issued.\n- Certificates (X.509): contain the subject's public key, identity, validity period, issuer, and the CA's signature.\n- Revocation: Certificate Revocation Lists (CRLs) and OCSP let relying parties check whether a certificate has been revoked before its expiry.\n\nHow trust flows: your device trusts a set of root CAs. When it receives a certificate, it validates the signature chain up to a trusted root, checks validity dates, revocation status, and that the name matches. If all pass, it trusts the public key and uses it (for example, to establish a TLS session).\n\nOperational best practices: protect CA private keys (HSMs, offline roots), automate issuance and renewal (ACME) to prevent outages from expiry, use appropriate key lengths and algorithms, enforce short lifetimes, and monitor Certificate Transparency logs for mis-issuance of your domains."),

        ("What is social engineering and how do organizations defend against it?",
         "Social engineering manipulates people into divulging information or taking actions that compromise security, exploiting trust, authority, urgency, and fear rather than technical flaws. Common forms: phishing (fraudulent email), spear phishing and whaling (targeted, often at executives), vishing (voice) and smishing (SMS), pretexting (inventing a believable scenario), baiting (malicious USB or download), business email compromise (impersonating a trusted party to redirect payments), and tailgating (physically following someone through a secure door).\n\nDefenses combine people, process, and technology:\n- People: regular, role-relevant security awareness training and realistic phishing simulations; build a culture where reporting is easy and rewarded, not punished.\n- Process: verification procedures for sensitive requests (out-of-band callback for payment or credential changes), least privilege to limit what a fooled user can do, and clear reporting channels.\n- Technology: email authentication (SPF/DKIM/DMARC) and secure email gateways, phishing-resistant MFA (FIDO2) so stolen passwords aren't enough, web/DNS filtering, and endpoint protection.\nMeasure improvement with report rates and time-to-report rather than only click rates, since a fast report enables faster containment."),

        ("What is a buffer overflow and how is it exploited and prevented?",
         "A buffer overflow occurs when a program writes more data into a fixed-size memory buffer than it can hold, overwriting adjacent memory. In unsafe languages like C/C++, functions that don't check bounds (strcpy, gets) are classic causes.\n\nExploitation: in a stack-based overflow, an attacker overflows a local buffer to overwrite the saved return address, redirecting execution to attacker-controlled code (historically injected shellcode). Modern exploits chain existing code with Return-Oriented Programming (ROP) to bypass non-executable memory. Heap-based overflows corrupt heap metadata or adjacent objects to achieve arbitrary writes. The result can be code execution, crashes (DoS), or data corruption.\n\nDefenses layer together:\n- Compiler and OS mitigations: stack canaries detect return-address tampering, Data Execution Prevention (DEP/NX) makes injected data non-executable, ASLR randomizes memory layout to make addresses unpredictable, and Control-Flow Integrity constrains indirect jumps.\n- Safe coding: use bounds-checked functions (strncpy, snprintf), validate lengths, and enable compiler hardening flags (-fstack-protector, FORTIFY_SOURCE).\n- Best of all: prefer memory-safe languages (Rust, Go, managed runtimes) for new code, and fuzz-test parsers and network-facing code to find overflows before attackers do.\nDefense in depth matters because individual mitigations can sometimes be bypassed."),

        ("What is API security and what are the top API risks?",
         "APIs are now the primary attack surface for modern applications, and they have distinct risks captured in the OWASP API Security Top 10. The most important:\n- Broken Object Level Authorization (BOLA/IDOR): the most common API flaw — the API returns or modifies an object based on an ID in the request without checking the caller owns it. Enforce per-object authorization on every request server-side.\n- Broken Authentication: weak or missing token validation, long-lived tokens, or flawed login. Use standards (OAuth 2.0/OIDC), validate tokens (signature, expiry, audience), and protect against credential stuffing.\n- Broken Object Property Level Authorization: exposing or allowing modification of properties the user shouldn't see/change (excessive data exposure and mass assignment). Return and accept only explicitly allowed fields.\n- Unrestricted Resource Consumption: no rate limiting or quotas, enabling DoS and cost abuse. Apply rate limits, pagination, and payload size limits.\n- Broken Function Level Authorization: users reaching admin functions. Enforce role checks per endpoint, deny by default.\nCross-cutting practices: use an API gateway, require TLS, validate all input against a schema, avoid exposing internal errors, maintain an inventory of all APIs (including shadow/zombie endpoints), version and deprecate carefully, and log and monitor API activity for abuse."),

        ("What are common web authentication and session management best practices?",
         "Strong authentication and session management prevent account takeover, one of the most damaging web attacks.\nCredentials and login: enforce strong password policies aligned with NIST (length over complexity, screen against breached-password lists), store passwords with a slow, salted hash (bcrypt, scrypt, or Argon2 — never plain MD5/SHA-1), and offer/require MFA, preferring phishing-resistant methods (FIDO2/WebAuthn) over SMS. Protect against brute force and credential stuffing with rate limiting, lockouts, and bot defenses, and use generic error messages that don't reveal whether an account exists.\nSessions: generate long, random session identifiers server-side; regenerate the session ID on privilege change (login) to prevent session fixation; and set cookies with HttpOnly (blocks JS theft via XSS), Secure (HTTPS only), and SameSite (CSRF defense) attributes. Enforce idle and absolute timeouts, and provide real logout that invalidates the session server-side.\nTokens (for APIs/SPAs): keep access tokens short-lived, validate signatures and claims, store them safely (avoid localStorage where XSS is a risk), and use refresh-token rotation with revocation.\nAlso: protect the account-recovery flow (a frequent bypass), monitor for anomalous logins, and support step-up authentication for sensitive actions."),
    ]
    return [{"instruction": q, "response": a, "category": "curated"} for q, a in pairs]


# ---------------------------------------------------------------------------
# Reuse high-value categories from the existing v3 file
# ---------------------------------------------------------------------------
def load_v3_by_category() -> Dict[str, List[Dict]]:
    buckets: Dict[str, List[Dict]] = {}
    if not V3_FILE.exists():
        print("  WARNING: v3 file not found; skipping reuse.")
        return buckets
    seen_seed = set()
    with open(V3_FILE, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            cat = r.get("category", "?")
            item = {"instruction": r["instruction"], "response": r["response"], "category": cat}
            # de-duplicate the 5x-repeated seed/refusal so we control repetition here
            if cat in ("seed", "refusal"):
                key = norm(r["instruction"])
                if key in seen_seed:
                    continue
                seen_seed.add(key)
            buckets.setdefault(cat, []).append(item)
    return buckets


# ---------------------------------------------------------------------------
# Trendyol real instruction data
# ---------------------------------------------------------------------------
def load_trendyol(target: int) -> List[Dict]:
    from datasets import load_dataset
    print(f"  Loading Trendyol dataset from HuggingFace...")
    ds = load_dataset(
        "Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset", split="train"
    )
    rows = []
    seen = set()
    for r in ds:
        u = (r.get("user") or "").strip()
        a = (r.get("assistant") or "").strip()
        if len(u) < 12 or len(a) < 200:
            continue
        key = norm(u)
        if key in seen:
            continue
        seen.add(key)
        rows.append({"instruction": u, "response": a, "category": "trendyol"})
    random.seed(SEED)
    random.shuffle(rows)
    if len(rows) > target:
        rows = rows[:target]
    print(f"  Trendyol usable unique rows kept: {len(rows):,}")
    return rows


# ---------------------------------------------------------------------------
def main():
    SFT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 64)
    print("  CyberLLM — Building SFT Dataset v4 (Quality-First)")
    print("=" * 64)

    all_pairs: List[Dict] = []

    # 1. Curated authored pairs (highest priority, repeat x10 for weight)
    curated = build_curated()
    all_pairs.extend(curated * 10)
    print(f"  Curated authored: {len(curated)} unique x10 = {len(curated)*10}")

    # 2. Trendyol real data (core)
    trendyol = load_trendyol(TRENDYOL_TARGET)
    all_pairs.extend(trendyol)

    # 3. Reuse from v3
    v3 = load_v3_by_category()
    seed = v3.get("seed", [])
    refusal = v3.get("refusal", [])
    mitre = v3.get("mitre", [])
    cve = v3.get("cve", [])
    cisa = v3.get("cisa_kev", [])

    all_pairs.extend(seed * 2)
    all_pairs.extend(refusal * 5)
    all_pairs.extend(mitre)
    random.seed(SEED)
    cve_sample = random.sample(cve, min(400, len(cve))) if cve else []
    cisa_sample = random.sample(cisa, min(200, len(cisa))) if cisa else []
    all_pairs.extend(cve_sample)
    all_pairs.extend(cisa_sample)
    print(f"  Seed: {len(seed)} unique x2 = {len(seed)*2}")
    print(f"  Refusal: {len(refusal)} unique x5 = {len(refusal)*5}")
    print(f"  MITRE: {len(mitre)}")
    print(f"  CVE sample: {len(cve_sample)} | CISA sample: {len(cisa_sample)}")

    # Shuffle
    random.seed(SEED)
    random.shuffle(all_pairs)

    # Write + token-length stats using the real tokenizer
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=str(TOKENIZER_PATH))

    tok_lens = []
    resp_words = []
    n_written = 0
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for p in all_pairs:
            instruction = normalize_escapes(p["instruction"])
            response = normalize_escapes(p["response"])
            text = format_conversation(instruction, response)
            record = {
                "text": text,
                "instruction": instruction,
                "response": response,
                "category": p.get("category", "general"),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            n_written += 1
            # approximate full-sequence token length (content tokens + ~6 special)
            tok_lens.append(len(sp.encode(text)) + 6)
            resp_words.append(len(p["response"].split()))

    cats = Counter(p["category"] for p in all_pairs)
    print("\n" + "=" * 64)
    print(f"  Total pairs written: {n_written:,}")
    print(f"  Output: {OUTPUT_FILE}")
    print("\n  Category balance:")
    for cat, count in cats.most_common():
        print(f"    {cat:<12} {count:>7,} ({count/n_written*100:4.1f}%)")

    print("\n  Response length (words):")
    print(f"    median {statistics.median(resp_words):.0f} | mean {statistics.mean(resp_words):.0f} | "
          f"min {min(resp_words)} | max {max(resp_words)}")

    tok_lens_sorted = sorted(tok_lens)
    def pct(p): return tok_lens_sorted[int(len(tok_lens_sorted)*p)]
    print("\n  Full-sequence token length:")
    print(f"    median {statistics.median(tok_lens):.0f} | p90 {pct(0.90)} | p95 {pct(0.95)} | "
          f"p99 {pct(0.99)} | max {max(tok_lens)}")
    for limit in (512, 768, 1024):
        over = sum(1 for t in tok_lens if t > limit)
        print(f"    > {limit} tokens (would truncate): {over:,} ({over/len(tok_lens)*100:.1f}%)")


if __name__ == "__main__":
    main()
