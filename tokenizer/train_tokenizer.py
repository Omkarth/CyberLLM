#!/usr/bin/env python3
"""
CyberLLM — Phase 2A: Train a Cybersecurity-Optimized BPE Tokenizer

Trains a SentencePiece BPE tokenizer on a mix of security + general text,
with forced vocabulary entries for common cybersecurity terms.

Usage:
    # Step 1: Prepare the training corpus
    python tokenizer/train_tokenizer.py prepare

    # Step 2: Train the tokenizer
    python tokenizer/train_tokenizer.py train

    # Step 3: Verify tokenization quality
    python tokenizer/train_tokenizer.py verify

    # All steps at once:
    python tokenizer/train_tokenizer.py all
"""

import argparse
import os
import sys
import json
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CORPUS_DIR = PROJECT_ROOT / "tokenizer" / "corpus"
CORPUS_FILE = PROJECT_ROOT / "tokenizer" / "corpus.txt"
MODEL_PREFIX = PROJECT_ROOT / "tokenizer" / "cybersec_tokenizer"
VOCAB_SIZE = 32000


# ============================================================================
# Security-Specific Forced Tokens
# These will always be kept as single tokens (never split by BPE)
# ============================================================================
SECURITY_FORCED_TOKENS = [
    # --- Acronyms & Frameworks ---
    "CVE-", "CVSS", "CWE-", "MITRE", "ATT&CK", "CAPEC",
    "NIST", "ISO27001", "SOC", "SIEM", "SOAR",
    "IOC", "IOA", "TTP", "APT", "APT28", "APT29", "APT41",
    "OWASP", "PCI-DSS", "HIPAA", "GDPR",
    "YARA", "Sigma", "Snort", "Suricata",
    "STIX", "TAXII", "OpenIOC",

    # --- Protocols ---
    "TCP", "UDP", "HTTP", "HTTPS", "DNS", "SSH", "TLS",
    "SMTP", "IMAP", "FTP", "SFTP", "RDP", "SMB",
    "LDAP", "Kerberos", "NTLM", "OAuth", "SAML",
    "ARP", "ICMP", "BGP", "DHCP", "NTP",
    "WPA2", "WPA3", "802.1X",

    # --- Tools ---
    "nmap", "Wireshark", "Burp", "Metasploit", "Nessus",
    "tcpdump", "netcat", "hashcat", "Hydra", "sqlmap",
    "Ghidra", "IDA", "Volatility", "Autopsy",
    "Splunk", "QRadar", "Elastic", "Kibana", "Grafana",
    "CrowdStrike", "SentinelOne", "CarbonBlack",

    # --- Attack Types ---
    "XSS", "CSRF", "SSRF", "SQLi", "RCE", "LFI", "RFI",
    "DDoS", "DoS", "MitM", "IDOR",
    "ransomware", "phishing", "spearphishing",
    "keylogger", "rootkit", "backdoor", "trojan",
    "C2", "C&C", "botnet", "dropper", "loader",
    "privilege-escalation", "lateral-movement",

    # --- Common Paths & Patterns ---
    "/etc/passwd", "/etc/shadow", "/var/log",
    "/tmp/", "/dev/null",
    "0x", "base64", "SHA256", "SHA1", "MD5",
    "RSA", "AES", "AES-256",

    # --- Cloud & Infrastructure ---
    "AWS", "Azure", "GCP", "S3", "EC2", "IAM",
    "Kubernetes", "Docker", "Terraform",
    "VPC", "WAF", "CDN", "API",

    # --- Log Patterns ---
    "syslog", "auth.log", "access.log", "error.log",
    "EventID", "ProcessId", "ParentProcessId",
    "cmd.exe", "powershell.exe", "bash",
]


# ============================================================================
# Step 1: Prepare Training Corpus
# ============================================================================
def prepare_corpus():
    """
    Download and assemble tokenizer training corpus.
    Needs ~2-5 GB of mixed security + general text.
    """
    print("=" * 60)
    print("  Phase 2A — Preparing Tokenizer Corpus")
    print("=" * 60)

    CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    # Track what we have
    sources_gathered = []

    # ── Source 1: Security-specific seed text ──
    print("\n[1/4] Generating security seed corpus...")
    seed_file = CORPUS_DIR / "01_security_seed.txt"
    if not seed_file.exists():
        seed_text = generate_security_seed_text()
        seed_file.write_text(seed_text)
        print(f"  ✅ Wrote {len(seed_text):,} chars to {seed_file.name}")
    else:
        print(f"  ⏭️  Already exists: {seed_file.name}")
    sources_gathered.append(("Security seed text", seed_file))

    # ── Source 2: HuggingFace security datasets ──
    print("\n[2/4] Downloading security Q&A data from HuggingFace...")
    hf_file = CORPUS_DIR / "02_hf_security.txt"
    if not hf_file.exists():
        try:
            download_hf_security_data(hf_file)
            print(f"  ✅ Wrote to {hf_file.name}")
        except Exception as e:
            print(f"  ⚠️  HuggingFace download failed: {e}")
            print(f"     This is OK — you can add data later.")
            print(f"     Creating placeholder with seed data...")
            hf_file.write_text("")
    else:
        print(f"  ⏭️  Already exists: {hf_file.name}")
    sources_gathered.append(("HuggingFace security", hf_file))

    # ── Source 3: General English text (for language competence) ──
    print("\n[3/4] Downloading general English text...")
    general_file = CORPUS_DIR / "03_general_english.txt"
    if not general_file.exists():
        try:
            download_general_text(general_file)
            print(f"  ✅ Wrote to {general_file.name}")
        except Exception as e:
            print(f"  ⚠️  General text download failed: {e}")
            print(f"     Creating placeholder...")
            general_file.write_text("")
    else:
        print(f"  ⏭️  Already exists: {general_file.name}")
    sources_gathered.append(("General English", general_file))

    # ── Source 4: Code snippets (Python, Bash, YAML) ──
    print("\n[4/4] Generating code samples...")
    code_file = CORPUS_DIR / "04_code_samples.txt"
    if not code_file.exists():
        code_text = generate_code_samples()
        code_file.write_text(code_text)
        print(f"  ✅ Wrote {len(code_text):,} chars to {code_file.name}")
    else:
        print(f"  ⏭️  Already exists: {code_file.name}")
    sources_gathered.append(("Code samples", code_file))

    # ── Assemble final corpus ──
    print("\n" + "─" * 60)
    print("  Assembling final corpus...")
    total_chars = 0
    with open(CORPUS_FILE, "w") as out:
        for name, path in sources_gathered:
            if path.exists() and path.stat().st_size > 0:
                text = path.read_text()
                out.write(text)
                if not text.endswith("\n"):
                    out.write("\n")
                total_chars += len(text)
                print(f"  + {name}: {len(text):,} chars")

    total_mb = total_chars / (1024 * 1024)
    print(f"\n  📦 Final corpus: {CORPUS_FILE}")
    print(f"     Size: {total_chars:,} chars ({total_mb:.1f} MB)")

    if total_mb < 1:
        print(f"\n  ⚠️  Corpus is small ({total_mb:.1f} MB).")
        print(f"     This is enough to TRAIN the tokenizer (it learns subword patterns).")
        print(f"     The large training DATASET (15-20 GB) is built separately in the data pipeline.")
        print(f"     For a better tokenizer, add more data to tokenizer/corpus/ and re-run.")
    
    print(f"\n  ✅ Corpus preparation complete!")
    print(f"     Next step: python tokenizer/train_tokenizer.py train")


def download_hf_security_data(output_path: Path, max_samples: int = 50000):
    """Download cybersecurity text from HuggingFace datasets."""
    from datasets import load_dataset

    collected_texts = []

    # Try multiple security-related datasets
    datasets_to_try = [
        # (dataset_name, config, split, text_field)
        ("cais/mmlu", "computer_security", "test", "question"),
        ("cais/mmlu", "computer_security", "auxiliary_train", "question"),
    ]

    for ds_name, config, split, field in datasets_to_try:
        try:
            print(f"    Trying {ds_name}/{config}/{split}...")
            ds = load_dataset(ds_name, config, split=split)
            for row in ds:
                if field in row and row[field]:
                    text = str(row[field])
                    # Include choices if present (MMLU format)
                    for key in ["choices", "A", "B", "C", "D"]:
                        if key in row and row[key]:
                            if isinstance(row[key], list):
                                text += "\n" + "\n".join(str(c) for c in row[key])
                            else:
                                text += f"\n{row[key]}"
                    collected_texts.append(text)
            print(f"    ✅ Got {len(collected_texts)} samples from {ds_name}/{config}")
        except Exception as e:
            print(f"    ⏭️  Skipped {ds_name}/{config}: {e}")

    # Try to get Wikipedia security articles
    try:
        print(f"    Trying Wikipedia (cybersecurity articles)...")
        ds = load_dataset("wikipedia", "20220301.en", split="train", streaming=True)
        security_keywords = {
            "cybersecurity", "computer security", "malware", "vulnerability",
            "encryption", "firewall", "phishing", "ransomware", "exploit",
            "intrusion detection", "network security", "cryptography",
            "denial of service", "buffer overflow", "sql injection",
            "cross-site scripting", "penetration testing", "zero-day",
        }
        count = 0
        for row in ds:
            title_lower = row.get("title", "").lower()
            if any(kw in title_lower for kw in security_keywords):
                text = row.get("text", "")
                if len(text) > 200:
                    collected_texts.append(text[:5000])  # First 5K chars
                    count += 1
                    if count >= 500:
                        break
        print(f"    ✅ Got {count} Wikipedia security articles")
    except Exception as e:
        print(f"    ⏭️  Wikipedia unavailable: {e}")

    if collected_texts:
        with open(output_path, "w") as f:
            for text in collected_texts[:max_samples]:
                f.write(text.strip() + "\n\n")
    else:
        output_path.write_text("")


def download_general_text(output_path: Path, max_chars: int = 5_000_000):
    """Download general English text for language competence."""
    from datasets import load_dataset

    print(f"    Streaming general English text (target: {max_chars/1e6:.0f}M chars)...")
    
    try:
        ds = load_dataset("allenai/c4", "en", split="train", streaming=True)
        total = 0
        with open(output_path, "w") as f:
            for i, row in enumerate(ds):
                text = row.get("text", "")
                if len(text) > 100:
                    f.write(text + "\n\n")
                    total += len(text)
                    if total >= max_chars:
                        break
                    if i % 5000 == 0 and i > 0:
                        print(f"    ... {total/1e6:.1f}M chars collected ({i} docs)")
        print(f"    ✅ Collected {total/1e6:.1f}M chars of general text")
    except Exception as e:
        print(f"    ⚠️  C4 unavailable ({e}), trying wikitext...")
        try:
            ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")
            with open(output_path, "w") as f:
                for row in ds:
                    text = row.get("text", "")
                    if len(text) > 50:
                        f.write(text + "\n")
        except Exception as e2:
            print(f"    ⚠️  Wikitext also failed: {e2}")
            output_path.write_text("")


def generate_security_seed_text() -> str:
    """
    Generate a comprehensive security seed corpus covering vocabulary
    the tokenizer needs to learn. This ensures security terms get
    good subword representations even if download sources fail.
    """
    sections = []

    # --- CVE-style descriptions ---
    sections.append("""
CVE-2021-44228 (Log4Shell) is a critical remote code execution vulnerability in Apache Log4j 2.x.
The vulnerability exists in the JNDI lookup feature which allows an attacker to execute arbitrary
code by sending a specially crafted log message. The CVSS score is 10.0 (Critical). Affected
versions include Log4j 2.0-beta9 through 2.14.1. Mitigation includes upgrading to Log4j 2.17.0
or later, or setting the system property log4j2.formatMsgNoLookups=true.

CVE-2024-3094 is a supply chain compromise of the XZ Utils library (versions 5.6.0 and 5.6.1).
A malicious backdoor was inserted into the build process that could allow unauthorized remote
access via SSH. The CVSS score is 10.0. This was discovered by Andres Freund when investigating
SSH performance issues. Affected systems include Linux distributions that packaged the compromised
versions. Immediate mitigation requires downgrading to XZ Utils 5.4.x or earlier.

CVE-2023-44487 (HTTP/2 Rapid Reset) allows denial of service attacks against HTTP/2 servers.
The attacker sends a stream of RST_STREAM frames immediately after opening streams, causing
resource exhaustion on the server. CVSS 7.5 (High). Affected software includes nginx, Apache
httpd, and various cloud load balancers. Mitigation includes rate limiting RST_STREAM frames
and upgrading to patched server versions.

CVE-2017-0144 (EternalBlue) exploits a vulnerability in Microsoft's implementation of the SMB
protocol. It allows remote code execution by sending specially crafted packets to the SMBv1
server. This vulnerability was used by the WannaCry ransomware and NotPetya wiper. CVSS 8.1.
Affected: Windows Vista through Windows Server 2008 R2. Mitigation: MS17-010 security update
and disabling SMBv1.
""")

    # --- MITRE ATT&CK technique descriptions ---
    sections.append("""
MITRE ATT&CK Technique T1059 - Command and Scripting Interpreter
Adversaries may abuse command and script interpreters to execute commands, scripts, or binaries.
Sub-techniques include: T1059.001 PowerShell, T1059.002 AppleScript, T1059.003 Windows Command
Shell, T1059.004 Unix Shell, T1059.005 Visual Basic, T1059.006 Python, T1059.007 JavaScript.
Detection: Monitor process creation events, command-line arguments, and script execution logs.
Look for encoded PowerShell commands (powershell -enc), unusual script interpreters running
from temp directories, or bash/sh spawned by web server processes.

MITRE ATT&CK Technique T1053 - Scheduled Task/Job
Adversaries may abuse task scheduling to execute malicious code at system startup or on a
scheduled basis for persistence. On Windows, this includes schtasks.exe and at.exe. On Linux,
cron jobs (/etc/crontab, crontab -l) and systemd timers. Detection: Monitor for new scheduled
tasks via Windows Event ID 4698, changes to crontab files, and new systemd timer units.

MITRE ATT&CK Technique T1078 - Valid Accounts
Adversaries may obtain and abuse credentials of existing accounts for initial access, persistence,
privilege escalation, or defense evasion. Sub-techniques: T1078.001 Default Accounts, T1078.002
Domain Accounts, T1078.003 Local Accounts, T1078.004 Cloud Accounts. Detection: Monitor
authentication logs for impossible travel, failed login bursts followed by success, and
logins from unusual IP addresses or user agents. Correlate with Active Directory logs.

MITRE ATT&CK Technique T1566 - Phishing
Adversaries may send phishing messages to gain access to victim systems. T1566.001 Spearphishing
Attachment uses malicious files attached to emails. T1566.002 Spearphishing Link uses URLs
pointing to malicious sites. T1566.003 Spearphishing via Service uses third-party services
like social media or messaging apps. Detection: Email gateway analysis, URL sandboxing,
attachment detonation, and user reporting mechanisms.
""")

    # --- Log analysis examples ---
    sections.append("""
Mar 15 09:23:45 web-server-01 sshd[12345]: Failed password for root from 192.168.1.100 port 22 ssh2
Mar 15 09:23:47 web-server-01 sshd[12346]: Failed password for root from 192.168.1.100 port 22 ssh2
Mar 15 09:23:49 web-server-01 sshd[12347]: Failed password for admin from 192.168.1.100 port 22 ssh2
Mar 15 09:23:51 web-server-01 sshd[12348]: Failed password for admin from 192.168.1.100 port 22 ssh2
Mar 15 09:23:53 web-server-01 sshd[12349]: Accepted password for admin from 192.168.1.100 port 22 ssh2
Analysis: SSH brute-force attack from 192.168.1.100 targeting root and admin accounts. Multiple
failed attempts followed by a successful login suggests credential compromise. Severity: HIGH.
Immediate actions: Verify the login is legitimate, check for unauthorized changes, review
auth.log for lateral movement, and consider blocking the source IP.

10.0.0.5 - - [15/Mar/2024:14:22:33 +0000] "GET /admin/config.php HTTP/1.1" 200 4523
10.0.0.5 - - [15/Mar/2024:14:22:35 +0000] "GET /admin/../../../etc/passwd HTTP/1.1" 403 289
10.0.0.5 - - [15/Mar/2024:14:22:36 +0000] "GET /admin/..%2f..%2f..%2fetc/passwd HTTP/1.1" 200 1847
10.0.0.5 - - [15/Mar/2024:14:22:38 +0000] "POST /admin/upload.php HTTP/1.1" 200 89
Analysis: Path traversal attack with URL encoding bypass. The attacker first tried a direct
traversal (blocked by WAF), then used URL-encoded slashes (%2f) to bypass the filter. The
200 response on the encoded attempt indicates the WAF was bypassed. The subsequent POST to
upload.php suggests web shell deployment. Severity: CRITICAL.

{"timestamp":"2024-03-15T10:15:23Z","source":"firewall","action":"DENY","src_ip":"203.0.113.50",
"dst_ip":"10.0.1.25","dst_port":445,"protocol":"TCP","rule":"BLOCK_SMB_EXTERNAL",
"bytes":0,"reason":"Inbound SMB from external network"}
{"timestamp":"2024-03-15T10:15:24Z","source":"firewall","action":"DENY","src_ip":"203.0.113.50",
"dst_ip":"10.0.1.25","dst_port":3389,"protocol":"TCP","rule":"BLOCK_RDP_EXTERNAL",
"bytes":0,"reason":"Inbound RDP from external network"}
{"timestamp":"2024-03-15T10:15:25Z","source":"firewall","action":"ALLOW","src_ip":"203.0.113.50",
"dst_ip":"10.0.1.25","dst_port":443,"protocol":"TCP","rule":"ALLOW_HTTPS",
"bytes":1523,"reason":"HTTPS allowed"}
Analysis: External reconnaissance scanning from 203.0.113.50. The attacker probed SMB (445)
and RDP (3389) ports which were correctly blocked by firewall rules. However, HTTPS (443) was
allowed, which is expected but should be monitored for subsequent exploitation attempts.
""")

    # --- Detection rules ---
    sections.append("""
Sigma Rule - Suspicious PowerShell Encoded Command:
title: Suspicious PowerShell Encoded Command Execution
id: f4a6e5c2-7b3d-4e8f-9a1c-2d5e6f7a8b9c
status: experimental
description: Detects execution of PowerShell with encoded command that may indicate obfuscated malicious activity
logsource:
    category: process_creation
    product: windows
detection:
    selection:
        CommandLine|contains:
            - '-enc '
            - '-EncodedCommand '
            - '-encodedcommand '
            - 'FromBase64String'
    condition: selection
level: high
tags:
    - attack.execution
    - attack.t1059.001

YARA Rule - Generic WebShell Detection:
rule webshell_generic {
    meta:
        description = "Detects common web shell patterns"
        author = "CyberLLM"
        severity = "high"
    strings:
        $php1 = "eval($_POST" ascii
        $php2 = "eval($_GET" ascii
        $php3 = "eval($_REQUEST" ascii
        $php4 = "system($_" ascii
        $php5 = "passthru($_" ascii
        $php6 = "exec($_" ascii
        $php7 = "shell_exec($_" ascii
        $asp1 = "eval(Request" ascii nocase
        $asp2 = "Execute(Request" ascii nocase
    condition:
        any of them
}

Snort Rule - SQL Injection Detection:
alert tcp $EXTERNAL_NET any -> $HTTP_SERVERS $HTTP_PORTS (
    msg:"SQL Injection Attempt - UNION SELECT";
    flow:established,to_server;
    content:"UNION"; nocase; http_uri;
    content:"SELECT"; nocase; http_uri;
    distance:0; within:20;
    sid:1000001; rev:1;
    classtype:web-application-attack;
    reference:cve,2024-0001;
)
""")

    # --- Security concepts & frameworks ---
    sections.append("""
Zero Trust Architecture is a security framework that assumes no user, device, or network
should be inherently trusted. Key principles include: verify explicitly (always authenticate
and authorize based on all available data), use least-privilege access (limit user access with
just-in-time and just-enough-access), and assume breach (minimize blast radius and segment
access, verify end-to-end encryption, and use analytics for visibility and threat detection).

The NIST Cybersecurity Framework (CSF) organizes security activities into five core functions:
Identify (asset management, risk assessment), Protect (access control, data security, training),
Detect (anomalies, continuous monitoring, detection processes), Respond (response planning,
communications, analysis, mitigation), and Recover (recovery planning, improvements,
communications). Each function contains categories and subcategories with informative references
to existing standards like ISO 27001, COBIT, and CIS Controls.

The OWASP Top 10 (2021) lists the most critical web application security risks:
A01:2021 Broken Access Control - moved up from #5. 94% of applications tested for broken access.
A02:2021 Cryptographic Failures - previously Sensitive Data Exposure.
A03:2021 Injection - includes SQL injection, XSS, and command injection.
A04:2021 Insecure Design - new category focusing on design flaws.
A05:2021 Security Misconfiguration - 90% of applications tested for misconfiguration.
A06:2021 Vulnerable and Outdated Components - previously Using Components with Known Vulnerabilities.
A07:2021 Identification and Authentication Failures - previously Broken Authentication.
A08:2021 Software and Data Integrity Failures - new category.
A09:2021 Security Logging and Monitoring Failures - previously Insufficient Logging & Monitoring.
A10:2021 Server-Side Request Forgery (SSRF) - new entry from community survey.

Incident Response follows a structured lifecycle: Preparation (tools, procedures, training),
Identification (detect and determine scope), Containment (short-term isolation, long-term
containment), Eradication (remove threat artifacts, patch vulnerabilities), Recovery (restore
systems, verify integrity), and Lessons Learned (document findings, update procedures).
""")

    # --- Network and protocol descriptions ---
    sections.append("""
The TCP three-way handshake establishes a connection: SYN (client sends SYN packet with initial
sequence number), SYN-ACK (server responds with SYN-ACK acknowledging the client's sequence
and providing its own), ACK (client acknowledges server's sequence). Connection teardown uses
FIN and FIN-ACK packets. A TCP RST packet forcefully terminates a connection.

DNS (Domain Name System) resolution process: Client queries local resolver, resolver checks
cache, if miss queries root nameserver (.root), root directs to TLD nameserver (.com),
TLD directs to authoritative nameserver (example.com), authoritative returns the IP address.
DNS record types: A (IPv4), AAAA (IPv6), CNAME (alias), MX (mail), NS (nameserver),
TXT (text, used for SPF/DKIM/DMARC), SOA (start of authority), PTR (reverse lookup).

TLS 1.3 handshake is completed in 1-RTT (round trip time) compared to TLS 1.2's 2-RTT.
The client sends ClientHello with supported cipher suites and key shares. The server responds
with ServerHello, selects parameters, and sends encrypted extensions, certificate, and Finished.
The client verifies the certificate chain, sends Finished, and the connection is established.
Cipher suites in TLS 1.3: TLS_AES_128_GCM_SHA256, TLS_AES_256_GCM_SHA384,
TLS_CHACHA20_POLY1305_SHA256.

IP addressing: IPv4 uses 32-bit addresses (e.g., 192.168.1.1), IPv6 uses 128-bit addresses
(e.g., 2001:0db8:85a3:0000:0000:8a2e:0370:7334). Private IP ranges: 10.0.0.0/8,
172.16.0.0/12, 192.168.0.0/16. Subnet masks define network/host portions. CIDR notation
(e.g., /24 = 255.255.255.0 = 256 addresses, /16 = 65536 addresses).
""")

    # --- Tool usage examples ---
    sections.append("""
nmap -sV -sC -p- -T4 target.example.com
The -sV flag enables version detection, -sC runs default NSE scripts, -p- scans all 65535
ports, and -T4 sets aggressive timing. This is a comprehensive service enumeration scan.
For stealth: nmap -sS -T2 --randomize-hosts -D RND:5 target.example.com
SYN scan (-sS) only sends SYN packets (doesn't complete handshake), -T2 is polite timing,
--randomize-hosts shuffles target order, -D adds decoy addresses.

tcpdump -i eth0 'tcp port 80 and host 192.168.1.1' -w capture.pcap
Captures TCP traffic on port 80 to/from 192.168.1.1, saves to PCAP file for analysis.
tcpdump -r capture.pcap -A 'tcp[tcpflags] & (tcp-syn) != 0' | head -50
Reads the capture, shows ASCII content of SYN packets.

Wireshark display filters:
  tcp.port == 443 && tls.handshake.type == 1    # TLS ClientHello packets
  http.request.method == "POST"                  # HTTP POST requests
  dns.qry.name contains "malicious"             # DNS queries for suspicious domains
  ip.src == 10.0.0.0/8 && ip.dst != 10.0.0.0/8 # Internal to external traffic

volatility -f memory.dump --profile=Win10x64 pslist
Lists running processes from a memory dump. Other useful plugins:
  netscan - active network connections
  malfind - detect injected/hollowed code
  dlllist - loaded DLLs per process
  handles - open handles (files, registry, mutexes)
  hivelist - registry hives in memory
""")

    return "\n".join(sections)


def generate_code_samples() -> str:
    """Generate security-relevant code samples for tokenizer training."""
    return r"""
# Python - Simple port scanner
import socket

def scan_ports(target, ports):
    open_ports = []
    for port in ports:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(1)
        result = sock.connect_ex((target, port))
        if result == 0:
            open_ports.append(port)
        sock.close()
    return open_ports

common_ports = [21, 22, 23, 25, 53, 80, 110, 135, 139, 143, 443, 445, 993, 995, 1723, 3306, 3389, 5900, 8080]

# Python - Log parser
import re
from datetime import datetime
from collections import Counter

def parse_auth_log(filepath):
    failed_pattern = re.compile(
        r'(\w+\s+\d+\s+[\d:]+)\s+\S+\s+sshd\[\d+\]:\s+Failed password for (\S+) from ([\d.]+)'
    )
    results = {'failed_logins': [], 'source_ips': Counter(), 'target_users': Counter()}
    with open(filepath) as f:
        for line in f:
            match = failed_pattern.search(line)
            if match:
                timestamp, user, ip = match.groups()
                results['failed_logins'].append({'time': timestamp, 'user': user, 'ip': ip})
                results['source_ips'][ip] += 1
                results['target_users'][user] += 1
    return results

# Python - Hash calculator
import hashlib

def calculate_hashes(filepath):
    md5 = hashlib.md5()
    sha1 = hashlib.sha1()
    sha256 = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            md5.update(chunk)
            sha1.update(chunk)
            sha256.update(chunk)
    return {
        'md5': md5.hexdigest(),
        'sha1': sha1.hexdigest(),
        'sha256': sha256.hexdigest()
    }

# Bash - Security hardening script
#!/bin/bash
# Disable unused services
systemctl disable telnet.socket
systemctl disable rsh.socket
systemctl stop avahi-daemon

# Set SSH hardening
sed -i 's/^#PermitRootLogin.*/PermitRootLogin no/' /etc/ssh/sshd_config
sed -i 's/^#PasswordAuthentication.*/PasswordAuthentication no/' /etc/ssh/sshd_config
sed -i 's/^#MaxAuthTries.*/MaxAuthTries 3/' /etc/ssh/sshd_config
systemctl restart sshd

# Configure firewall
ufw default deny incoming
ufw default allow outgoing
ufw allow 22/tcp
ufw allow 443/tcp
ufw enable

# Set file permissions
chmod 600 /etc/shadow
chmod 644 /etc/passwd
chmod 700 /root

# YAML - Sigma rule
title: Suspicious PowerShell Download Cradle
id: a1b2c3d4-e5f6-7890-abcd-ef1234567890
status: test
description: Detects PowerShell download cradles commonly used by malware
references:
    - https://attack.mitre.org/techniques/T1059/001/
author: CyberLLM
date: 2024/03/15
tags:
    - attack.execution
    - attack.t1059.001
    - attack.t1105
logsource:
    category: process_creation
    product: windows
detection:
    selection_powershell:
        Image|endswith:
            - '\\powershell.exe'
            - '\\pwsh.exe'
    selection_download:
        CommandLine|contains:
            - 'Invoke-WebRequest'
            - 'IWR '
            - 'wget '
            - 'curl '
            - 'Net.WebClient'
            - 'DownloadString'
            - 'DownloadFile'
            - 'Invoke-RestMethod'
    condition: selection_powershell and selection_download
falsepositives:
    - Legitimate admin scripts
    - Software installation scripts
level: medium

# JSON - STIX 2.1 Indicator
{
    "type": "indicator",
    "spec_version": "2.1",
    "id": "indicator--a1b2c3d4-e5f6-7890-abcd-ef1234567890",
    "created": "2024-03-15T10:00:00.000Z",
    "modified": "2024-03-15T10:00:00.000Z",
    "name": "Malicious IP - C2 Server",
    "description": "Known command and control server IP address",
    "indicator_types": ["malicious-activity"],
    "pattern": "[ipv4-addr:value = '203.0.113.100']",
    "pattern_type": "stix",
    "valid_from": "2024-03-15T10:00:00Z",
    "kill_chain_phases": [
        {
            "kill_chain_name": "mitre-attack",
            "phase_name": "command-and-control"
        }
    ]
}
"""


# ============================================================================
# Step 2: Train the Tokenizer
# ============================================================================
def train_tokenizer():
    """Train SentencePiece BPE tokenizer on the prepared corpus."""
    print("=" * 60)
    print("  Phase 2A — Training Cybersecurity BPE Tokenizer")
    print("=" * 60)

    if not CORPUS_FILE.exists() or CORPUS_FILE.stat().st_size == 0:
        print("❌ Corpus file not found. Run 'prepare' first:")
        print("   python tokenizer/train_tokenizer.py prepare")
        return

    corpus_mb = CORPUS_FILE.stat().st_size / (1024 * 1024)
    print(f"\n  Corpus: {CORPUS_FILE} ({corpus_mb:.1f} MB)")
    print(f"  Vocab size: {VOCAB_SIZE:,}")
    print(f"  Forced security tokens: {len(SECURITY_FORCED_TOKENS)}")
    print(f"  Output: {MODEL_PREFIX}.model")

    import sentencepiece as spm

    print(f"\n  Training... (this may take 5-30 minutes depending on corpus size)")
    start = time.time()

    spm.SentencePieceTrainer.train(
        input=str(CORPUS_FILE),
        model_prefix=str(MODEL_PREFIX),
        vocab_size=VOCAB_SIZE,
        model_type="bpe",
        character_coverage=0.9998,       # High — cover hex, IPs, special chars
        num_threads=os.cpu_count() or 4, # Use all CPU cores
        byte_fallback=True,              # Handle any unknown character
        split_digits=True,               # Split digits for better number handling
        allow_whitespace_only_pieces=False,
        max_sentence_length=16384,       # Handle long log lines
        input_sentence_size=5000000,     # Sample up to 5M sentences
        shuffle_input_sentence=True,
        user_defined_symbols=SECURITY_FORCED_TOKENS,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        pad_piece="<pad>",
        unk_piece="<unk>",
        bos_piece="<s>",
        eos_piece="</s>",
    )

    elapsed = time.time() - start
    print(f"\n  ✅ Tokenizer trained in {elapsed:.1f}s")
    print(f"  Model: {MODEL_PREFIX}.model")
    print(f"  Vocab: {MODEL_PREFIX}.vocab")

    # Quick verification
    sp = spm.SentencePieceProcessor(model_file=str(MODEL_PREFIX) + ".model")
    print(f"  Vocab size: {sp.get_piece_size():,}")

    print(f"\n  Next step: python tokenizer/train_tokenizer.py verify")


# ============================================================================
# Step 3: Verify Tokenizer Quality
# ============================================================================
def verify_tokenizer():
    """Test tokenizer on security-specific text and compare efficiency."""
    print("=" * 60)
    print("  Phase 2A — Tokenizer Verification")
    print("=" * 60)

    model_file = str(MODEL_PREFIX) + ".model"
    if not Path(model_file).exists():
        print("❌ Tokenizer not found. Run 'train' first:")
        print("   python tokenizer/train_tokenizer.py train")
        return

    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=model_file)

    print(f"\n  Vocab size: {sp.get_piece_size():,}")
    print(f"  Model file: {model_file}")

    # Test cases: (description, text, max_acceptable_tokens)
    test_cases = [
        ("CVE identifier", "CVE-2024-1234", 4),
        ("IP address", "192.168.1.1", 6),
        ("MITRE technique", "MITRE ATT&CK T1059.001", 6),
        ("Common command", "sudo rm -rf /", 6),
        ("SQL injection", "SELECT * FROM users WHERE id=1 OR 1=1", 12),
        ("Log entry", "Mar 15 09:23:45 web-server sshd[12345]: Failed password for root from 10.0.0.1", 25),
        ("Hash value", "sha256: a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0", 20),
        ("Sigma rule ref", "attack.t1059.001", 5),
        ("Hex address", "0xDEADBEEF", 5),
        ("CVSS score", "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:H", 25),
        ("Firewall rule", "ufw allow from 10.0.0.0/8 to any port 22", 15),
        ("Path traversal", "GET /admin/../../../etc/passwd HTTP/1.1", 15),
        ("PowerShell", "powershell -enc SQBFAFgAIAAoAE4AZQB3AC0ATwBiAGoAZQBjAHQA", 12),
        ("Network protocol", "TCP SYN packet from 203.0.113.50:4444 to 10.0.1.25:443", 18),
        ("Security acronyms", "The SOC analyst reviewed the SIEM alerts for IOCs related to APT29", 18),
    ]

    print(f"\n  {'Test Case':<22} {'Tokens':>6} {'Max':>4} {'Status':>8}  Tokenization")
    print(f"  {'─'*90}")

    passed = 0
    total = len(test_cases)

    for desc, text, max_tokens in test_cases:
        tokens = sp.encode(text, out_type=str)
        n = len(tokens)
        ok = n <= max_tokens
        status = "✅" if ok else "⚠️ "
        if ok:
            passed += 1

        # Truncate display if too long
        token_str = " | ".join(tokens[:10])
        if len(tokens) > 10:
            token_str += f" ... (+{len(tokens)-10} more)"

        print(f"  {desc:<22} {n:>6} {max_tokens:>4} {status:>8}  {token_str}")

    print(f"\n  Results: {passed}/{total} within expected token count")

    # Efficiency comparison
    print(f"\n  {'─'*60}")
    print(f"  Efficiency Analysis")
    print(f"  {'─'*60}")

    test_doc = """
    The SOC team identified CVE-2024-3094 affecting XZ Utils versions 5.6.0 and 5.6.1.
    The CVSS score is 10.0 (Critical). MITRE ATT&CK maps this to T1195.002 (Supply Chain
    Compromise). IOCs include connections to suspicious IP addresses 198.51.100.23 and
    203.0.113.42 on port 443. The Sigma rule sigma-rule-0x01a2b3c4 was deployed to detect
    related activity in Splunk and Elastic SIEM. Incident response team executed containment
    procedures per NIST SP 800-61 guidelines. Systems running affected packages were isolated
    and the /etc/ssh/sshd_config was reviewed for unauthorized modifications.
    """

    tokens = sp.encode(test_doc)
    chars_per_token = len(test_doc) / len(tokens)

    print(f"  Sample security document:")
    print(f"    Characters:       {len(test_doc):,}")
    print(f"    Tokens:           {len(tokens):,}")
    print(f"    Chars/token:      {chars_per_token:.1f}")
    print(f"    Tokens/word:      {len(tokens) / len(test_doc.split()):.2f}")

    if chars_per_token > 3.5:
        print(f"    ✅ Good efficiency (>3.5 chars/token for security text)")
    else:
        print(f"    ⚠️  Low efficiency. Consider adding more security text to corpus.")

    # Check special token IDs
    print(f"\n  Special Tokens:")
    print(f"    <pad>  = {sp.pad_id()}")
    print(f"    <unk>  = {sp.unk_id()}")
    print(f"    <s>    = {sp.bos_id()}")
    print(f"    </s>   = {sp.eos_id()}")

    # Check some forced tokens exist
    print(f"\n  Forced Security Tokens (spot check):")
    spot_checks = ["CVE-", "TCP", "MITRE", "SIEM", "nmap", "XSS", "0x"]
    for token in spot_checks:
        piece_id = sp.piece_to_id(token)
        exists = piece_id != sp.unk_id()
        print(f"    '{token}' → ID {piece_id} {'✅' if exists else '❌ NOT FOUND'}")

    print(f"\n  ✅ Tokenizer verification complete!")
    if passed >= total * 0.7:
        print(f"     Tokenizer quality: GOOD — ready for Phase 2B (data pipeline)")
    else:
        print(f"     Tokenizer quality: NEEDS IMPROVEMENT — add more security data to corpus")


# ============================================================================
# Tokenizer Wrapper Class (for use by rest of project)
# ============================================================================
class CyberSecTokenizer:
    """Wrapper around the trained SentencePiece tokenizer for CyberLLM."""

    def __init__(self, model_path: str = None):
        import sentencepiece as spm

        if model_path is None:
            model_path = str(MODEL_PREFIX) + ".model"

        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Tokenizer not found at {model_path}. "
                f"Run: python tokenizer/train_tokenizer.py all"
            )

        self.sp = spm.SentencePieceProcessor(model_file=model_path)

        # Special token IDs
        self.pad_id = self.sp.pad_id()      # 0
        self.unk_id = self.sp.unk_id()      # 1
        self.bos_id = self.sp.bos_id()      # 2
        self.eos_id = self.sp.eos_id()      # 3

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list:
        """Encode text to token IDs."""
        ids = self.sp.encode(text)
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: list) -> str:
        """Decode token IDs back to text."""
        # Filter special tokens
        ids = [i for i in ids if i not in (self.pad_id, self.bos_id, self.eos_id)]
        return self.sp.decode(ids)

    def encode_batch(self, texts: list, add_bos: bool = False, add_eos: bool = False) -> list:
        """Encode a batch of texts."""
        return [self.encode(t, add_bos, add_eos) for t in texts]

    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()

    def token_to_id(self, token: str) -> int:
        return self.sp.piece_to_id(token)

    def id_to_token(self, id: int) -> str:
        return self.sp.id_to_piece(id)

    def __repr__(self):
        return f"CyberSecTokenizer(vocab_size={self.vocab_size:,})"


# ============================================================================
# CLI Entry Point
# ============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="CyberLLM Tokenizer Training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Steps:
  prepare  — Download and assemble training corpus
  train    — Train SentencePiece BPE tokenizer
  verify   — Test tokenizer on security text
  all      — Run all steps sequentially
        """
    )
    parser.add_argument("command", choices=["prepare", "train", "verify", "all"],
                       help="Which step to run")

    args = parser.parse_args()

    if args.command == "prepare" or args.command == "all":
        prepare_corpus()

    if args.command == "train" or args.command == "all":
        if args.command == "all":
            print("\n\n")
        train_tokenizer()

    if args.command == "verify" or args.command == "all":
        if args.command == "all":
            print("\n\n")
        verify_tokenizer()


if __name__ == "__main__":
    main()
