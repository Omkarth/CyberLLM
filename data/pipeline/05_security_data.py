#!/usr/bin/env python3
"""CyberLLM - Comprehensive Security Data Downloader"""
import argparse, json, os, sys, urllib.request, csv, zipfile, io, re
import xml.etree.ElementTree as ET
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

def ensure_dir(p): Path(p).mkdir(parents=True, exist_ok=True)
def file_size_mb(p): return Path(p).stat().st_size/(1024*1024) if Path(p).exists() else 0
def log(m): print(f"  [{datetime.now().strftime(chr(37)+'H:'+chr(37)+'M:'+chr(37)+'S')}] {m}")

def download_url(url, dest, timeout=60):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "CyberLLM/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            with open(dest, "wb") as f: f.write(r.read())
        return True
    except Exception as e:
        log(f"  Download failed: {e}")
        return False

def _parse_csv_from_path_or_zip(path: Path) -> list:
    """Read CSV rows from a plain file or from the first file inside a ZIP."""
    raw = path.read_bytes()
    if raw[:2] == b"PK":  # ZIP magic bytes
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            name = zf.namelist()[0]
            content = zf.read(name).decode("utf-8", errors="replace")
    else:
        content = raw.decode("utf-8", errors="replace")
    return list(csv.DictReader(io.StringIO(content)))


def download_cwe():
    outdir = RAW_DIR / "cwe"; ensure_dir(outdir)
    outfile = outdir / "cwe_descriptions.txt"
    if outfile.exists() and file_size_mb(outfile) > 0.5:
        log(f"Already exists: {outfile.name}"); return
    log("Downloading CWE database (XML)...")
    raw_file = outdir / "cwe_raw.zip"
    if not download_url("https://cwe.mitre.org/data/xml/cwec_latest.xml.zip", raw_file):
        log("CWE download failed"); return
    try:
        raw = raw_file.read_bytes()
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            xml_bytes = zf.read(zf.namelist()[0])
        # Strip namespaces so findall works without prefix
        xml_clean = re.sub(rb' xmlns[^=]*="[^"]*"', b'', xml_bytes)
        root = ET.fromstring(xml_clean)
        entries = []
        for w in root.findall(".//Weakness"):
            cid  = w.get("ID", "").strip()
            name = w.get("Name", "").strip()
            desc_el = w.find("Description")
            ext_el  = w.find("Extended_Description")
            mit_el  = w.find("Potential_Mitigations")
            desc = "".join(desc_el.itertext()).strip() if desc_el is not None else ""
            ext  = "".join(ext_el.itertext()).strip()  if ext_el  is not None else ""
            mit  = "".join(mit_el.itertext()).strip()[:600] if mit_el is not None else ""
            if cid and name and desc:
                e = f"CWE-{cid}: {name}\n\n{desc}"
                if ext: e += f"\n\n{ext}"
                if mit: e += f"\n\nMitigations: {mit}"
                entries.append(e)
        outfile.write_text("\n\n---\n\n".join(entries))
        log(f"Saved {len(entries)} CWE entries ({file_size_mb(outfile):.1f} MB)")
    except Exception as e:
        log(f"CWE parse failed: {e}")

def download_capec():
    outdir = RAW_DIR / "capec"; ensure_dir(outdir)
    outfile = outdir / "capec_patterns.txt"
    if outfile.exists() and file_size_mb(outfile) > 0.5:
        log(f"Already exists: {outfile.name}"); return
    log("Downloading CAPEC attack patterns (XML)...")
    raw_file = outdir / "capec_raw.xml"
    if not download_url("https://capec.mitre.org/data/xml/capec_latest.xml", raw_file, timeout=120):
        log("CAPEC download failed"); return
    try:
        xml_bytes = raw_file.read_bytes()
        xml_clean = re.sub(rb' xmlns[^=]*="[^"]*"', b'', xml_bytes)
        root = ET.fromstring(xml_clean)
        entries = []
        for ap in root.findall(".//Attack_Pattern"):
            cid  = ap.get("ID", "").strip()
            name = ap.get("Name", "").strip()
            desc_el = ap.find("Description")
            exec_el = ap.find("Execution_Flow")
            mit_el  = ap.find("Mitigations")
            desc = "".join(desc_el.itertext()).strip() if desc_el is not None else ""
            flow = "".join(exec_el.itertext()).strip() if exec_el is not None else ""
            mit  = "".join(mit_el.itertext()).strip()[:500] if mit_el is not None else ""
            body = flow if flow and len(flow) > len(desc) else desc
            if cid and name and body:
                e = f"CAPEC-{cid}: {name}\n\n{body}"
                if mit: e += f"\n\nMitigations: {mit}"
                entries.append(e)
        outfile.write_text("\n\n---\n\n".join(entries))
        log(f"Saved {len(entries)} CAPEC patterns ({file_size_mb(outfile):.1f} MB)")
    except Exception as e:
        log(f"CAPEC parse failed: {e}")

def download_cisa_kev():
    outdir = RAW_DIR / "cisa"; ensure_dir(outdir)
    outfile = outdir / "cisa_kev.txt"
    if outfile.exists() and file_size_mb(outfile) > 0.5:
        log(f"Already exists: {outfile.name}"); return
    log("Downloading CISA KEV catalog...")
    url = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"
    json_file = outdir / "kev_raw.json"
    if download_url(url, json_file):
        data = json.loads(json_file.read_text())
        entries = []
        for v in data.get("vulnerabilities", []):
            e = f"{v.get('cveID','')}: {v.get('vulnerabilityName','')}\n"
            e += f"Vendor: {v.get('vendorProject','')}, Product: {v.get('product','')}\n"
            e += f"Added to KEV: {v.get('dateAdded','')}\n\n{v.get('shortDescription','')}"
            if v.get('requiredAction'): e += f"\n\nRequired Action: {v['requiredAction']}"
            entries.append(e)
        outfile.write_text("\n\n---\n\n".join(entries))
        log(f"Saved {len(entries)} CISA KEV entries ({file_size_mb(outfile):.1f} MB)")
    else:
        log("CISA KEV download failed")

def download_osv():
    """Download OSV (Open Source Vulnerabilities) for Python, npm, and Go ecosystems."""
    outdir = RAW_DIR / "osv"; ensure_dir(outdir)
    outfile = outdir / "osv_vulns.txt"
    if outfile.exists() and file_size_mb(outfile) > 1:
        log(f"Already exists: {outfile.name}"); return
    log("Downloading OSV vulnerability database...")
    ecosystems = [
        ("PyPI", "https://storage.googleapis.com/osv-vulnerabilities/PyPI/all.zip"),
        ("npm",  "https://storage.googleapis.com/osv-vulnerabilities/npm/all.zip"),
        ("Go",   "https://storage.googleapis.com/osv-vulnerabilities/Go/all.zip"),
    ]
    entries = []
    for eco_name, url in ecosystems:
        raw_file = outdir / f"osv_{eco_name.lower()}.zip"
        if not download_url(url, raw_file, timeout=180):
            log(f"  OSV {eco_name} download failed — skipping"); continue
        try:
            with zipfile.ZipFile(raw_file) as zf:
                names = [n for n in zf.namelist() if n.endswith(".json")][:600]
                eco_count = 0
                for name in names:
                    try:
                        vuln = json.loads(zf.read(name))
                        vid     = vuln.get("id", "")
                        summary = vuln.get("summary", "").strip()
                        details = vuln.get("details", "").strip()
                        pkgs = [
                            a.get("package", {}).get("name", "")
                            for a in vuln.get("affected", [])
                            if a.get("package", {}).get("name")
                        ]
                        if summary and details and len(details) > 60:
                            e = f"{vid} ({eco_name}): {summary}\n\n{details[:700]}"
                            if pkgs:
                                e += f"\n\nAffected packages: {', '.join(pkgs[:4])}"
                            entries.append(e)
                            eco_count += 1
                    except Exception:
                        continue
            log(f"  OSV {eco_name}: {eco_count} vulns")
        except Exception as ex:
            log(f"  OSV {eco_name} parse failed: {ex}")
    if entries:
        outfile.write_text("\n\n---\n\n".join(entries))
        log(f"Saved {len(entries)} OSV entries ({file_size_mb(outfile):.1f} MB)")
    else:
        log("No OSV entries collected")


def generate_security_corpus():
    outdir = RAW_DIR / "synthetic_security"; ensure_dir(outdir)
    outfile = outdir / "security_corpus.txt"
    if outfile.exists() and file_size_mb(outfile) > 3:
        log(f"Already exists: {outfile.name}"); return
    log("Generating comprehensive synthetic security corpus...")
    sys.path.insert(0, str(PROJECT_ROOT))
    try:
        from tokenizer.train_tokenizer import generate_security_seed_text, generate_code_samples
        seed = generate_security_seed_text()
        code = generate_code_samples()
    except ImportError:
        seed = ""
        code = ""

    topics = []

    # ── INCIDENT RESPONSE ──────────────────────────────────────────────────────
    topics.append("""INCIDENT RESPONSE PLAYBOOK: RANSOMWARE
When ransomware is detected, immediately isolate the affected system from the network but do NOT power it off — powering off destroys volatile memory evidence. Disconnect all network shares the machine had access to. Alert the IR team lead and start a timestamped incident log. Identify the ransomware variant using ID Ransomware (upload a ransom note or encrypted file sample). Check for lateral movement by reviewing authentication logs, SMB activity, and RDP sessions from the affected host. Block known C2 indicators at the firewall using threat intel feeds. Capture a forensic memory image with WinPMem before any remediation. Do NOT pay the ransom without executive and legal approval. After containment: rebuild from clean images, restore data from offline backups verified clean, patch the initial access vector, and conduct a post-incident lessons learned review. Key evidence to preserve: memory dump, disk image, network captures, event logs, and the original ransom note.""")

    topics.append("""INCIDENT RESPONSE PLAYBOOK: PHISHING COMPROMISE
When a phishing email is reported: 1) Obtain the raw email with full headers (not just forwarded). 2) Parse headers with MXToolbox or similar — check Return-Path vs display name, trace Received headers, verify SPF/DKIM/DMARC results. 3) Analyze embedded URLs without clicking — use urlscan.io, VirusTotal URL checker, or a sandbox browser. 4) Sandbox any attachments in an isolated VM. 5) Determine blast radius: search SIEM/email gateway logs for all recipients of similar emails. 6) If credentials were entered: force immediate password reset, revoke all active sessions and tokens, enable MFA, audit for unauthorized access or forwarding rules. 7) If attachment was executed: isolate the endpoint, capture memory, preserve event logs. 8) Block sender domain, IP, and all malicious URLs at the email gateway and proxy. 9) Update detection rules with new indicators. 10) Notify affected users and provide guidance.""")

    topics.append("""INCIDENT RESPONSE PLAYBOOK: INSIDER THREAT
Indicators: large data transfers to personal cloud storage, accessing files outside normal job role, attempts to disable DLP or logging, working odd hours, printing sensitive documents. Investigation steps: 1) DO NOT alert the subject — preserve the element of surprise. 2) Preserve logs before they can be deleted. 3) Place silent monitoring (within legal and policy boundaries). 4) Collect DLP alerts, email logs, USB device logs, and CASB alerts. 5) Interview HR and manager. 6) Document a chain of custody. 7) Engage legal and HR before taking action. 8) Revoke access when ready to act. Evidence: email exports, file access logs, badge/physical access records, USB activity from EDR.""")

    topics.append("""INCIDENT RESPONSE PLAYBOOK: BUSINESS EMAIL COMPROMISE (BEC)
BEC targets finance and executive teams via compromised or spoofed email accounts to redirect payments. Warning signs: sudden changes to wire transfer instructions, requests for urgent payment outside normal process, emails about unpublished M&A activity. Response: 1) Immediately contact the bank — most have 24-hour fraud lines and may be able to reverse the wire. 2) File an FBI IC3 complaint. 3) Preserve all email evidence before resetting the account. 4) Audit the compromised account for mail forwarding rules, delegates, and OAuth apps. 5) Check for other compromised accounts (password reuse, same IP logins). 6) Implement callback verification for all wire transfer changes.""")

    topics.append("""INCIDENT RESPONSE PLAYBOOK: CLOUD ACCOUNT COMPROMISE
Signs: logins from unexpected countries, new IAM users or roles created, unusual API calls in CloudTrail, large EC2/compute instances launched, S3 data exfiltration alerts. Response: 1) Rotate all access keys for the affected account immediately. 2) Revoke sessions: aws iam delete-login-profile, invalidate STS tokens. 3) Review CloudTrail for the past 90 days. 4) Check for persistence: new IAM users, roles, policies, Lambda functions, or EC2 instances. 5) Review all cross-account trust relationships. 6) Check for data exfiltration in S3 access logs. 7) Audit all external-facing resources (Security Groups, S3 bucket policies). 8) Enable GuardDuty and Security Hub if not already active.""")

    # ── DETECTION ENGINEERING ─────────────────────────────────────────────────
    topics.append("""WINDOWS EVENT LOG ANALYSIS FOR THREAT DETECTION
Key event IDs for security monitoring:
Authentication: 4624 (successful logon — check logon type: 3=network, 10=remote interactive), 4625 (failed logon), 4648 (explicit credential logon — indicates pass-the-hash or runas), 4672 (special privileges assigned — admin logon).
Account management: 4720 (account created), 4722 (account enabled), 4725 (account disabled), 4726 (account deleted), 4728/4732/4756 (user added to security/local/universal group).
Process execution: 4688 (process creation — enable command line logging via GPO), 4689 (process termination).
Service/scheduled tasks: 4697 (service installed), 7045 (new service), 4698/4702 (scheduled task created/modified).
Audit log: 1102 (audit log cleared — attacker covering tracks), 4719 (audit policy changed).
Network: 5140/5145 (network share accessed), 5156/5157 (Windows Filtering Platform connection allowed/blocked).
Sysmon events: 1 (process create with full cmdline), 3 (network connection), 7 (image/DLL loaded), 8 (CreateRemoteThread — injection), 11 (file created), 13 (registry value set), 22 (DNS query).""")

    topics.append("""THREAT HUNTING: LIVING OFF THE LAND BINARIES (LOLBins)
Attackers abuse built-in Windows binaries to blend with legitimate activity. Key LOLBins to hunt:
certutil.exe: used to download files (certutil -urlcache -f URL outfile) or decode base64. Hunt: certutil.exe with network connections or -decode/-encode flags.
mshta.exe: executes HTA files from URLs. Hunt: mshta.exe with http:// in command line.
wscript.exe/cscript.exe: executes VBScript/JScript. Hunt: spawning cmd.exe or powershell.exe.
regsvr32.exe: can execute DLLs from URLs (Squiblydoo). Hunt: regsvr32.exe with /s /u /i: and http:// or scrobj.dll.
rundll32.exe: executes DLL exports. Hunt: unusual DLL paths, internet-facing calls.
bitsadmin.exe: transfer files. Hunt: /transfer with external URLs.
wmic.exe: lateral movement, process creation. Hunt: wmic process call create, node: with external IPs.
PowerShell: -EncodedCommand, -WindowStyle Hidden, IEX, Invoke-Expression, DownloadString, Net.WebClient.
Sigma rules and Sysmon with process creation logging are essential for catching LOLBin abuse.""")

    topics.append("""THREAT HUNTING: DETECTING KERBEROASTING
Kerberoasting targets service accounts to crack their passwords offline. Detection: Monitor Windows Event ID 4769 (Kerberos TGS request) for: Ticket Encryption Type = 0x17 (RC4-HMAC — weak, used by attackers), multiple TGS requests for different service accounts from a single source in a short time window, TGS requests from accounts that don't normally request service tickets.
KQL query (Sentinel): SecurityEvent | where EventID == 4769 | where TicketEncryptionType == "0x17" | where ServiceName != "krbtgt" | summarize count() by Account, ServiceName, IpAddress.
Mitigations: Managed Service Accounts (MSA/gMSA) with 256-bit random passwords, require AES encryption for service accounts, audit all SPNs regularly with Get-ADUser -Filter {ServicePrincipalName -ne "$null"}.""")

    topics.append("""DETECTION: C2 BEACONING IDENTIFICATION
Command and control beaconing produces regular, periodic network connections. Detection approaches:
1) Beacon analysis: look for connections to external IPs/domains at regular intervals (every N seconds/minutes). Tools: RITA (Real Intelligence Threat Analytics) analyzes pcaps for beacon patterns, Zeek connection logs.
2) Long connection duration: C2 often maintains persistent connections. Flag connections > 1 hour to external IPs.
3) Low-and-slow exfiltration: small but regular DNS queries, HTTPS POSTs. DNS tunneling leaves unusually long query names or high query volumes to a single domain.
4) Domain Generation Algorithm (DGA) detection: high-entropy domain names, newly registered domains, NX-domain spikes.
5) JA3/JA3S fingerprinting: TLS client/server fingerprints can identify malware families even over encrypted C2.
Splunk SPL: index=network dest_port=443 | stats count, range(_time) as duration by src_ip, dest_ip | where duration > 3600 and count > 100 | sort -count""")

    topics.append("""SIGMA RULES: WRITING EFFECTIVE DETECTION RULES
Sigma is a generic signature format for SIEM systems. Structure:
title: Human-readable name
id: UUID (generate with python -c "import uuid; print(uuid.uuid4())")
status: experimental | test | stable | deprecated
description: What it detects and why it matters
author, date, modified
references: links to relevant blog posts or CVEs
tags: attack.tXXXX (MITRE technique IDs), attack.initial_access, etc.
logsource: category (process_creation, network_connection, etc.) and product (windows, linux)
detection:
  selection: field|modifier: value
  filter: optional exclusions
  condition: selection and not filter
falsepositives: known legitimate triggers
level: informational | low | medium | high | critical

Useful modifiers: contains, startswith, endswith, re (regex), base64offset, windash (handles -/--)
Example condition patterns: selection | 1 of selection_* | all of selection_* | selection and not filter
Test rules with sigma-cli: sigma convert -t splunk -p splunk_windows rule.yml""")

    # ── ATTACK TECHNIQUES ─────────────────────────────────────────────────────
    topics.append("""MITRE ATT&CK: INITIAL ACCESS TECHNIQUES
T1566 Phishing: spearphishing attachments (T1566.001), links (T1566.002), and voice (T1566.004). Most common initial access. Mitigations: email filtering, user training, DMARC enforcement, sandboxing attachments.
T1190 Exploit Public-Facing Application: exploitation of vulnerabilities in internet-exposed services (web apps, VPNs, Exchange). Mitigations: patch management, WAF, vulnerability scanning, network monitoring.
T1133 External Remote Services: exploitation of VPN, RDP, Citrix, SSH exposed to internet. Mitigations: MFA on all remote access, network access control, restrict exposed services.
T1078 Valid Accounts: use of stolen credentials (default, local, domain, cloud). Often preceded by credential theft. Mitigations: MFA, account monitoring for impossible travel, credential hygiene.
T1195 Supply Chain Compromise: compromise of software build pipelines, updates, or dependencies. Mitigations: code signing verification, software bill of materials (SBOM), dependency scanning.
T1199 Trusted Relationship: exploitation of access granted to third-party vendors or managed service providers. Mitigations: vendor access reviews, MFA for all third-party access, network segmentation.""")

    topics.append("""MITRE ATT&CK: PERSISTENCE TECHNIQUES
T1547.001 Registry Run Keys/Startup Folder: HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run and HKLM equivalents. Detection: monitor registry modifications, autoruns analysis.
T1053 Scheduled Tasks/Jobs: schtasks.exe /create. Detection: 4698 event ID, Sysmon process creation from svchost spawning unusual children.
T1543.003 Windows Service: sc.exe create or CreateService API. Detection: 7045 event, unexpected service DLL paths.
T1574 Hijack Execution Flow: DLL search order hijacking (place malicious DLL where it's found before legitimate one), DLL sideloading (abuse legitimate signed binaries). Detection: Sysmon event 7, unusual DLL loads.
T1136 Create Account: new local or domain accounts. Detection: 4720, 4722 events.
T1505.003 Web Shell: PHP/ASPX files dropped on web servers. Detection: new file creation in web directories, web server process spawning cmd.exe/powershell.exe.
T1098 Account Manipulation: adding accounts to groups, modifying permissions, adding SSH keys. Detection: 4728, 4732 events, SSH authorized_keys changes.""")

    topics.append("""MITRE ATT&CK: LATERAL MOVEMENT TECHNIQUES
T1021.001 Remote Desktop Protocol: RDP connections using stolen credentials. Detection: 4624 logon type 10, unusual source IPs, off-hours access.
T1021.002 SMB/Windows Admin Shares: accessing ADMIN$, C$, IPC$. Detection: 5140/5145 events, Sysmon network connections to port 445.
T1021.006 Windows Remote Management: WinRM/PowerShell remoting. Detection: wsmprovhost.exe spawning, port 5985/5986 connections.
T1550.002 Pass the Hash: NTLM authentication with stolen hash without knowing the plaintext password. Detection: 4624 logon type 3 with NtLmSsp authentication, Mimikatz-related detections.
T1550.003 Pass the Ticket: using stolen Kerberos tickets (Golden/Silver tickets). Detection: tickets with unusual lifetimes, encryption downgrades.
T1072 Software Deployment Tools: abuse of SCCM, Ansible, Puppet for lateral movement. Detection: unexpected deployments, unusual software installs.
T1570 Lateral Tool Transfer: copying tools via SMB, RDP clipboard, BITS. Detection: file creation from lateral movement tools, unexpected admin share access.""")

    topics.append("""MITRE ATT&CK: CREDENTIAL ACCESS TECHNIQUES
T1003.001 LSASS Memory Dumping: using Mimikatz, Task Manager, procdump to dump LSASS for credential extraction. Detection: process access to lsass.exe (Sysmon event 10), procdump.exe or comsvcs.dll MiniDump usage.
T1003.002 Security Account Manager (SAM): dump the SAM database. Detection: registry access to HKLM\\SAM\\SAM.
T1110 Brute Force: password spraying (one password, many accounts — avoids lockout), credential stuffing (breached passwords against other services), dictionary attacks. Detection: multiple 4625 events, distributed source IPs, unusual authentication timing.
T1555 Credentials from Password Stores: browser credential stores, Windows Credential Manager, macOS Keychain. Detection: unusual access to credential store files, processes reading browser SQLite databases.
T1558.003 Kerberoasting: request TGS tickets for service accounts and crack offline. Detection: 4769 with RC4 encryption, multiple TGS requests.
T1056 Input Capture: keyloggers (kernel-level, user-level, API hooks), form grabbing. Detection: unusual SetWindowsHookEx calls, suspicious kernel drivers.""")

    topics.append("""MITRE ATT&CK: DEFENSE EVASION TECHNIQUES
T1027 Obfuscated Files/Information: base64, XOR, compression, string concatenation to evade signature detection. Detection: high entropy in scripts, base64 blobs in registry or command lines.
T1055 Process Injection: DLL injection, process hollowing, reflective DLL injection, thread injection. Detection: Sysmon event 8 (CreateRemoteThread), unusual cross-process memory writes.
T1070.001 Clear Windows Event Logs: wevtutil cl Security or PowerShell Clear-EventLog. Detection: 1102 event (audit log cleared), 104 (system log cleared).
T1562.001 Disable Security Tools: stopping AV services, disabling Windows Defender, disabling EDR. Detection: service stop/delete events for security products, registry changes to disable Windows Defender.
T1218 Signed Binary Proxy Execution: using legitimate signed binaries (mshta, regsvr32, rundll32) to execute attacker code. Detection: parent-child process relationships, network connections from system binaries.
T1036 Masquerading: renaming tools to look like system processes, running from unusual paths (svchost.exe from Downloads), typosquatting process names (svch0st.exe). Detection: process path analysis, hash comparison of critical system files.""")

    # ── CLOUD SECURITY ────────────────────────────────────────────────────────
    topics.append("""AWS SECURITY: IAM DEEP DIVE
IAM Policies: prefer AWS managed policies, then customer managed, avoid inline. Use conditions to restrict by MFA (aws:MultiFactorAuthPresent), IP (aws:SourceIp), time (aws:CurrentTime), and service (aws:CalledVia).
Dangerous permissions to audit: iam:*, sts:AssumeRole (can lead to privilege escalation), s3:GetObject/* on *, ec2:RunInstances (can launch crypto miners), lambda:CreateFunction + iam:PassRole (can escalate privs).
Permission Boundaries: limit the maximum permissions a role can grant — critical for sandboxing developer roles.
Service Control Policies (SCPs): apply org-wide guardrails — deny leaving AWS Org, deny disabling CloudTrail, deny creating resources outside approved regions.
Access Analyzer: identifies resources shared with external principals — run on all accounts.
IAM Access Advisor: shows last access time for each permission — use to right-size policies.
CloudTrail hunting: look for ConsoleLogin with MFAUsed=false, CreateUser, AttachUserPolicy, PutBucketPolicy with public access.""")

    topics.append("""AWS SECURITY: S3 BUCKET MISCONFIGURATION PREVENTION
Enable S3 Block Public Access at the account level: aws s3control put-public-access-block --account-id ACCOUNT_ID --public-access-block-configuration BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
Bucket policies to check: look for Principal: "*" or Principal: {"AWS": "*"} which grants public access. Require TLS: add Condition: {Bool: {"aws:SecureTransport": "false"}} with Deny effect.
Object ownership: set to BucketOwnerEnforced to disable ACLs entirely (recommended).
Encryption: enable default SSE-S3 or SSE-KMS. Enforce with bucket policy denying s3:PutObject without x-amz-server-side-encryption header.
Logging: enable S3 Server Access Logging to a separate security account bucket. Use Amazon Macie to scan for sensitive data (PII, credentials) stored in S3.
Versioning + MFA Delete: enable versioning and require MFA for deletion to protect against ransomware and accidental deletion.""")

    topics.append("""AZURE SECURITY BEST PRACTICES
Identity: enforce MFA with Conditional Access policies, use Privileged Identity Management (PIM) for just-in-time admin access, enable Azure AD Identity Protection for risk-based sign-in policies.
Networking: use Network Security Groups (NSGs) with restrictive rules, enable Azure DDoS Protection Standard for production workloads, deploy Azure Firewall or NVA for hub-spoke architectures, use Private Endpoints to keep PaaS traffic off the public internet.
Storage: enable soft delete, versioning, and blob retention policies. Use Azure Defender for Storage to detect unusual access patterns.
Monitoring: enable Microsoft Defender for Cloud (formerly Security Center) across all subscriptions, stream Azure Activity Logs and diagnostic logs to Log Analytics, use Azure Sentinel as SIEM.
Key security controls: Lock subscriptions/resource groups against accidental deletion (CanNotDelete lock), use Azure Policy to enforce naming, regions, SKUs, and security configurations. Enable Microsoft Defender for all supported resource types.""")

    topics.append("""CONTAINER SECURITY: DOCKER AND KUBERNETES
Docker hardening: run containers as non-root (USER directive), use read-only filesystems (--read-only), drop all capabilities then add only needed (--cap-drop ALL --cap-add NET_BIND_SERVICE), set resource limits (--memory, --cpus), scan images with Trivy or Snyk before pushing, use minimal base images (distroless, Alpine).
Kubernetes RBAC: create ServiceAccounts per workload, use ClusterRoles sparingly, prefer namespaced Roles. Audit with: kubectl auth can-i --list --as=system:serviceaccount:default:mysa.
Pod Security: use SecurityContext: runAsNonRoot: true, readOnlyRootFilesystem: true, allowPrivilegeEscalation: false. Apply Pod Security Admission (PSA) at namespace level with enforce: restricted.
Network Policies: default-deny all ingress and egress, then whitelist required communication. Example: spec.podSelector: {} + spec.policyTypes: [Ingress, Egress] with empty rules = deny all.
Secrets management: avoid mounting secrets as environment variables (visible in proc), prefer Secrets Store CSI Driver with Vault or AWS Secrets Manager. Encrypt etcd at rest.
Runtime security: deploy Falco for kernel-level runtime detection of privilege escalation, container escapes, and unusual syscalls.""")

    # ── WEB APPLICATION SECURITY ──────────────────────────────────────────────
    topics.append("""OWASP TOP 10 2021: DETAILED BREAKDOWN
A01 Broken Access Control: IDOR, privilege escalation, missing function-level access control. Test by changing IDs, removing auth tokens, accessing admin paths. Mitigate: server-side authorization checks on every request, deny by default.
A02 Cryptographic Failures: sensitive data in clear text, weak algorithms (MD5, SHA1, DES, RC4), hardcoded keys, missing HTTPS. Mitigate: TLS 1.2+, AES-256, bcrypt/Argon2 for passwords, never use ECB mode.
A03 Injection: SQL, LDAP, OS command, XPath injection. Mitigate: parameterized queries, input validation, least privilege DB accounts.
A04 Insecure Design: design flaws that no implementation can fix. Requires threat modeling, security requirements in design phase.
A05 Security Misconfiguration: default credentials, unnecessary features enabled, stack traces exposed, cloud storage public. Mitigate: security hardening guides, remove default accounts, disable directory listing.
A06 Vulnerable Components: outdated libraries with known CVEs. Mitigate: SCA tools (Dependabot, Snyk), SBOM, automated patching.
A07 Identification and Authentication Failures: credential stuffing, weak passwords, missing MFA, session fixation. Mitigate: MFA, account lockout, secure session management.
A08 Software and Data Integrity Failures: CI/CD pipeline compromise, insecure deserialization, missing code signing. Mitigate: verify signatures, pin dependencies, secure CI/CD.
A09 Logging and Monitoring Failures: insufficient logging prevents detection. Mitigate: log auth events, access control failures, input validation failures with context.
A10 SSRF: application fetches URLs controlled by attacker. Mitigate: allowlist of allowed destinations, block private IP ranges, disable URL schemes (file://, gopher://).""")

    topics.append("""WEB SECURITY: HTTP SECURITY HEADERS
Content-Security-Policy (CSP): prevents XSS by specifying allowed content sources. Example: Content-Security-Policy: default-src 'self'; script-src 'self' cdn.example.com; img-src *; object-src 'none'; frame-ancestors 'none'. Use report-uri or report-to to collect violations.
HTTP Strict Transport Security (HSTS): forces HTTPS. Strict-Transport-Security: max-age=31536000; includeSubDomains; preload. Submit to HSTS preload list for maximum protection.
X-Content-Type-Options: nosniff — prevents MIME type sniffing, stops browsers from executing wrong content type.
X-Frame-Options: DENY or SAMEORIGIN — prevents clickjacking. Superseded by CSP frame-ancestors but include both for older browsers.
Permissions-Policy: restricts browser features. Example: Permissions-Policy: camera=(), microphone=(), geolocation=().
Referrer-Policy: controls referrer header. Use no-referrer or strict-origin-when-cross-origin.
Cross-Origin Resource Policy (CORP): CORP: same-origin prevents resources from being embedded cross-origin.
Testing: securityheaders.com, Mozilla Observatory. Missing headers are quick security wins.""")

    topics.append("""API SECURITY BEST PRACTICES (OWASP API TOP 10)
API1 Broken Object Level Authorization: check if user can access other users' data by manipulating IDs. Implement object-level authorization checks in every endpoint, not just at route level.
API2 Broken Authentication: weak JWT secrets, tokens without expiry, credentials in URL parameters. Use short-lived tokens (15 min access, 7 day refresh), RS256 or ES256 for JWT signing.
API3 Broken Object Property Level Authorization: mass assignment vulnerabilities, exposing sensitive fields. Use DTOs to control which fields are readable/writable. Whitelist properties explicitly.
API4 Unrestricted Resource Consumption: missing rate limits, large request bodies accepted, no pagination limits. Implement rate limiting, request size limits, pagination with max page size.
API5 Broken Function Level Authorization: admin endpoints accessible to regular users. Separate admin APIs, implement role-based access control at the function level.
API6 Unrestricted Access to Sensitive Business Flows: bots abusing checkout, account creation, voting. Implement CAPTCHA, device fingerprinting, behavioral analysis, business logic rate limits.
API7 SSRF: validate and sanitize all user-supplied URLs. Block requests to private IP ranges (RFC1918).
API8 Security Misconfiguration: verbose errors exposing stack traces, CORS wildcard (*), debug mode enabled. Return generic errors, configure CORS precisely, disable debug in production.""")

    # ── CRYPTOGRAPHY AND PKI ──────────────────────────────────────────────────
    topics.append("""CRYPTOGRAPHY FUNDAMENTALS FOR SECURITY ENGINEERS
Symmetric encryption (AES): use AES-256-GCM for authenticated encryption (provides both confidentiality and integrity). Never use ECB mode (identical plaintext blocks produce identical ciphertext). CBC mode requires random IV. GCM provides AEAD — preferred for new designs. Key sizes: 128-bit minimum, 256-bit preferred.
Asymmetric encryption (RSA/ECC): RSA-2048 minimum, RSA-4096 for long-term security. For new designs, prefer ECC (ECDSA P-256, Ed25519) — smaller keys, faster operations, equivalent or better security. Never use RSA for direct encryption of data — use hybrid encryption (RSA encrypts AES key).
Hash functions: SHA-256 or SHA-3 for integrity, never MD5 or SHA-1 for security purposes (both broken). For passwords: Argon2id (winner of Password Hashing Competition), bcrypt (cost factor 12+), or scrypt. Never store plaintext or just hashed passwords without salt.
Key derivation: PBKDF2-SHA256 with 100,000+ iterations, or Argon2id with m=65536, t=3, p=4.
Random numbers: always use cryptographically secure random number generators (os.urandom(), secrets module in Python, java.security.SecureRandom, crypto.getRandomValues() in JS). Never use Math.random() or rand() for security purposes.""")

    topics.append("""PKI AND CERTIFICATE MANAGEMENT
Certificate chain: leaf cert → intermediate CA → root CA. Root CA is offline (air-gapped), intermediate CA issues leaf certs and is cross-signed by root. Validate: full chain, validity period, revocation status (OCSP/CRL), key usage extensions, SANs (Subject Alternative Names).
TLS configuration best practices: disable TLS 1.0 and 1.1, disable SSLv3. Preferred cipher suites for TLS 1.3: TLS_AES_256_GCM_SHA384, TLS_CHACHA20_POLY1305_SHA256. For TLS 1.2: ECDHE-ECDSA-AES256-GCM-SHA384, ECDHE-RSA-AES256-GCM-SHA384. Disable RC4, 3DES, export ciphers.
Certificate transparency (CT): all publicly trusted certs must be logged to CT logs. Monitor CT logs for unauthorized issuance of certs for your domains using crt.sh or Facebook CT Monitor.
Certificate pinning: hard-code expected cert hash in mobile apps/APIs to prevent interception even with rogue CA. Risk: pins must be rotated before cert expiry. Use backup pins.
OCSP stapling: server includes signed OCSP response in TLS handshake — improves performance and privacy vs client querying OCSP responder. Enable in nginx: ssl_stapling on; ssl_stapling_verify on;
Let's Encrypt automation: use certbot or acme.sh with DNS-01 challenge for wildcard certs, HTTP-01 for single domains. Automate renewal at 60 days (certs valid 90 days).""")

    # ── NETWORK SECURITY ──────────────────────────────────────────────────────
    topics.append("""FIREWALL RULES AND NETWORK SECURITY POLICY
Firewall rule order: rules are processed top-to-bottom, first match wins (most vendors). Place specific rules before general rules. Always end with explicit deny-all.
Stateful vs stateless: stateful firewalls track connection state and automatically allow return traffic. Stateless require explicit rules for both directions.
Rule hygiene: audit rules quarterly. Remove any-any rules immediately. Document the business reason for each rule. Tag rules with ticket numbers. Use rule expiry where supported.
DMZ design: web servers in DMZ. Application servers in internal tier. Database servers in data tier. Only allow: internet → DMZ:80/443, DMZ → app tier:app port, app tier → DB:DB port. Management access only from dedicated jump host.
Network ACLs vs Security Groups (AWS): ACLs are stateless, apply at subnet level, support both allow and deny. Security Groups are stateful, apply at instance level, default deny, only allow rules. Use both: SGs for fine-grained control, NACLs as backup layer and for explicit deny.
Egress filtering: block outbound on all ports except required (80, 443, DNS). This catches many C2 channels. Use DNS sinkholing for known malicious domains. Deploy web proxy for all outbound HTTP/HTTPS.""")

    topics.append("""NETWORK PROTOCOLS: SECURITY CONSIDERATIONS
DNS security: DNSSEC signs responses cryptographically but is complex to deploy. DNS over HTTPS (DoH) and DNS over TLS (DoT) encrypt queries. DNS monitoring is critical for detecting C2, DGA, data exfiltration. Block DNS to external resolvers except your chosen ones. Use Response Policy Zones (RPZ) for sinkholing.
SMTP security: SPF record specifies authorized mail servers (TXT record). DKIM adds cryptographic signature to emails. DMARC specifies policy when SPF/DKIM fail (none/quarantine/reject). All three together prevent email spoofing. Check with mxtoolbox.com.
SSH hardening: disable PasswordAuthentication, use key-based auth only. Disable root login (PermitRootLogin no). Restrict allowed users (AllowUsers). Use non-standard port to reduce noise (security through obscurity, not real defense). Enable rate limiting with fail2ban. Use ed25519 keys over RSA.
RDP security: never expose RDP (3389) directly to internet. Use NLA (Network Level Authentication). Implement account lockout. Enable RDP Gateway for external access. Audit RDP access in event logs (4624 type 10, 4778/4779 session connect/disconnect).
SNMP: disable SNMPv1 and v2c (community strings sent in cleartext). Use SNMPv3 with authentication and encryption. Change default community strings (public/private). Restrict SNMP access by IP.""")

    # ── SECURE CODING ─────────────────────────────────────────────────────────
    topics.append("""SECURE CODING: INPUT VALIDATION AND OUTPUT ENCODING
Never trust input from any external source — users, files, APIs, databases, environment variables. Validate at the trust boundary.
Input validation: whitelist approach (define what IS allowed vs blacklist). Validate type, length, format, range. Reject or sanitize invalid input. Never rely solely on client-side validation.
SQL injection prevention: ALWAYS use parameterized queries (prepared statements) — never string concatenation. Python: cursor.execute("SELECT * FROM users WHERE id = %s", (user_id,)). Java: PreparedStatement. PHP: PDO with bindParam. ORM frameworks (SQLAlchemy, Hibernate) use parameterized queries by default but watch for raw() or native queries.
XSS prevention: context-aware output encoding. HTML context: htmlspecialchars() / html.escape(). JavaScript context: encode for JS string. URL context: urlencode(). Use framework auto-escaping (Jinja2, Thymeleaf, React JSX). Content Security Policy as defense in depth.
Command injection: never pass user input to shell commands. Python: use subprocess with list arguments (no shell=True). If shell is unavoidable, use shlex.quote(). Prefer library functions over system commands.
Path traversal: validate and normalize file paths. Ensure resolved path starts with expected directory. Python: Path(user_input).resolve().is_relative_to(BASE_DIR).""")

    topics.append("""SECURE CODING: AUTHENTICATION AND SESSION MANAGEMENT
Password hashing: Python: use bcrypt or argon2-cffi library. Never roll your own. bcrypt example: bcrypt.hashpw(password.encode(), bcrypt.gensalt(rounds=12)). Argon2: PasswordHasher(time_cost=3, memory_cost=65536, parallelism=4).
Session management: generate session IDs with cryptographically secure random (secrets.token_urlsafe(32)). Store sessions server-side, not in JWTs for sensitive apps. Cookie flags: HttpOnly (no JS access), Secure (HTTPS only), SameSite=Strict or Lax. Rotate session ID after login (prevent session fixation).
JWT security: prefer asymmetric signing (RS256, ES256) over HS256 for distributed systems. Set short expiry (15 min). Validate: signature, issuer (iss), audience (aud), expiry (exp), not-before (nbf). Never decode without verifying signature. Reject 'alg: none' attacks. Use a well-maintained library (PyJWT, jsonwebtoken).
MFA implementation: TOTP (RFC 6238) using pyotp. 6-digit codes, 30-second window, 1-step tolerance. Backup codes: generate 10 single-use codes at enrollment, store hashed. WebAuthn/FIDO2 for phishing-resistant MFA.
Secrets management: never hardcode secrets. Use environment variables at minimum, secret managers (AWS Secrets Manager, HashiCorp Vault, Azure Key Vault) for production. Rotate secrets regularly. Detect secrets in code with git-secrets, truffleHog, or gitleaks in CI/CD.""")

    # ── VULNERABILITY MANAGEMENT ──────────────────────────────────────────────
    topics.append("""VULNERABILITY MANAGEMENT PROGRAM
Scanning: authenticated scanning finds more vulnerabilities than unauthenticated. Scan all assets including cloud infrastructure. Tools: Nessus/Tenable, Qualys, OpenVAS, Trivy (containers). Scan frequency: critical systems weekly, others monthly.
CVSS scoring: Base score (0-10) measures intrinsic severity. Temporal score adjusts for exploit availability and remediation. Environmental score adjusts for your specific context. CVSS ≥ 9.0 = Critical, 7.0-8.9 = High, 4.0-6.9 = Medium, 0.1-3.9 = Low.
Prioritization: don't just sort by CVSS. Consider: is the vulnerability exploited in the wild (CISA KEV)? Is the asset internet-facing? Is exploit code publicly available? Is the asset critical to business? Use EPSS (Exploit Prediction Scoring System) to predict exploit probability.
SLAs: Critical: patch within 24-48 hours. High: patch within 7 days. Medium: patch within 30 days. Low: next patch cycle. Track SLA compliance as a key metric.
Exceptions: document risk acceptance with business justification, compensating controls, and expiry date. Review exceptions quarterly. Escalate to CISO for critical vulnerabilities not patched within SLA.""")

    topics.append("""VULNERABILITY DISCLOSURE AND BUG BOUNTY
Responsible disclosure process: researcher discovers vulnerability, notifies vendor privately, vendor has 90 days to patch (Google Project Zero standard), after 90 days researcher may disclose publicly. CERT/CC and other coordinators can assist if vendor is unresponsive.
CVE process: CNA (CVE Numbering Authority) assigns CVE IDs. Major vendors and researchers can be CNAs. Submit to NVD after patch is available with CVSS score and description. CVSS scoring requires measuring Attack Vector, Attack Complexity, Privileges Required, User Interaction, Scope, Confidentiality/Integrity/Availability Impact.
Bug bounty programs: HackerOne and Bugcrowd are the main platforms. Scope defines what's in/out of bounds. Always get written scope before testing. Out-of-scope testing can result in legal consequences. Report includes: vulnerability title, affected URL/asset, steps to reproduce, impact, CVSS score, supporting screenshots/videos.
VDP (Vulnerability Disclosure Policy): organizations should publish a VDP at /.well-known/security.txt (RFC 9116) specifying where to send reports. Required fields: Contact, Expires. Optional: Encryption (PGP key), Acknowledgments, Scope.""")

    # ── FORENSICS AND OSINT ───────────────────────────────────────────────────
    topics.append("""DIGITAL FORENSICS: WINDOWS ARTIFACTS
Prefetch files (C:\\Windows\\Prefetch\\): record program execution — name includes first 8 chars of path and hash. Contains timestamp, run count, and files accessed. Parse with PECmd.exe or Prefetch Explorer.
ShimCache (AppCompatCache): records all executables that ran (or just exist on older OS). In HKLM\\SYSTEM\\CurrentControlSet\\Control\\Session Manager\\AppCompatCache. Parse with AppCompatCacheParser.exe.
Amcache.hve (C:\\Windows\\AppCompat\\Programs\\Amcache.hve): records installed programs and recently run executables with SHA1 hash — useful for finding malware even after deletion. Parse with AmcacheParser.exe.
LNK files: Windows creates shortcut files for recently opened files. Contains timestamps, volume serial numbers, original path. Located in %APPDATA%\\Microsoft\\Windows\\Recent. Parse with LECmd.exe.
Jump Lists: recently accessed files per application. %APPDATA%\\Microsoft\\Windows\\Recent\\AutomaticDestinations. Parse with JLECmd.exe.
Windows Event Logs: stored in C:\\Windows\\System32\\winevt\\Logs. Key logs: Security.evtx, System.evtx, Application.evtx, Microsoft-Windows-PowerShell/Operational. Export with wevtutil or parse with EvtxECmd.
Browser history: Chrome stores history in SQLite at %APPDATA%\\Local\\Google\\Chrome\\User Data\\Default\\History. Parse with BrowsingHistoryView or SQLite directly.""")

    topics.append("""OPEN SOURCE INTELLIGENCE (OSINT) FOR DEFENDERS
Domain/IP investigation: WHOIS lookup (whois command, lookup.icann.org), passive DNS (SecurityTrails, PassiveTotal, CIRCL pDNS), IP reputation (AbuseIPDB, GreyNoise, Shodan), BGP data (bgp.he.net), certificate transparency (crt.sh for subdomains).
Email investigation: MXToolbox for SPF/DKIM/DMARC analysis, email header analyzers, Have I Been Pwned for breach exposure, Hunter.io for email pattern discovery.
File/malware investigation: VirusTotal (file hash, URL, domain, IP lookups), ANY.RUN (interactive sandbox), Hybrid Analysis, Joe Sandbox, MalwareBazaar (download known malware samples safely).
Social media OSINT: LinkedIn for employee enumeration, Twitter/X for leaked information, GitHub for accidentally committed secrets (use gitleaks or truffleHog), Pastebin/paste sites for leaked data.
Google dorking for defenders: site:example.com filetype:pdf, site:example.com ext:env OR ext:cfg, "index of" site:target.com, intitle:"index of" "password" site:target.com — use to find your own exposed assets.
Shodan for defenders: search for your org's ASN, look for exposed services (port 3389, 22, 23, 445), check for default credentials on IoT devices, monitor your attack surface continuously.""")

    # ── SECURITY FRAMEWORKS AND COMPLIANCE ───────────────────────────────────
    topics.append("""SOC 2 TYPE II REQUIREMENTS
SOC 2 is an auditing procedure for service organizations based on AICPA Trust Services Criteria (TSC). Five categories: Security (CC controls — required), Availability, Processing Integrity, Confidentiality, Privacy (optional based on scope).
Common Controls (CC): CC6.1 logical access — MFA, access reviews, least privilege. CC6.2 authentication — password complexity, account management. CC6.3 authorization — role-based access. CC6.6 external threats — vulnerability scanning, pen testing. CC6.7 data transmission — encryption in transit. CC7.1 system monitoring — logging, SIEM. CC7.2 change management — change control process.
Type I vs Type II: Type I attests that controls exist at a point in time. Type II attests that controls operated effectively over a period (typically 12 months) — much more meaningful.
Preparing for SOC 2: 1) Identify your scope and applicable TSCs. 2) Conduct readiness assessment/gap analysis. 3) Implement controls and gather evidence. 4) Select an AICPA-accredited auditor. 5) Undergo audit with evidence collection. 6) Receive report and address any exceptions.""")

    topics.append("""PCI DSS v4.0 KEY REQUIREMENTS
PCI DSS applies to any organization that stores, processes, or transmits cardholder data. 12 requirements:
1) Network security controls (firewalls, segmentation).
2) No vendor-supplied defaults (change default passwords, remove unnecessary services).
3) Protect stored account data (no track data storage, encrypt PANs, truncation).
4) Protect cardholder data in transit (TLS 1.2+ for transmission).
5) Anti-malware (AV on all systems, keep updated).
6) Secure development (SDLC, code review, vulnerability management, WAF for public-facing apps).
7) Restrict access by business need (least privilege, role-based access control).
8) Identify users and authenticate (MFA required for all access to CDE in v4.0, unique IDs).
9) Physical access restrictions (data center access, media controls).
10) Log and monitor (log all access to system components and cardholder data, SIEM, log retention).
11) Regular testing (penetration testing annually, quarterly vulnerability scans, file integrity monitoring).
12) Information security policy (policy framework, risk assessment, security awareness training).
Scope reduction: tokenization and segmentation reduce PCI scope dramatically. Use P2PE solutions to reduce merchant scope to near zero.""")

    # ── THREAT INTELLIGENCE ───────────────────────────────────────────────────
    topics.append("""THREAT INTELLIGENCE PLATFORMS AND FEEDS
Free threat intel sources: MITRE ATT&CK (TTP framework), CISA KEV (exploited vulnerabilities), AlienVault OTX (community IOCs), Abuse.ch (URLhaus, MalwareBazaar, ThreatFox, Feodo Tracker), Cisco Talos Blog, Emerging Threats (Snort/Suricata rules), PhishTank, OpenPhish.
Commercial feeds: Recorded Future, Mandiant Threat Intelligence, CrowdStrike Intelligence, IBM X-Force, Anomali ThreatStream. Typically provide: IOCs with confidence scores, threat actor profiles, campaign tracking, YARA/Sigma rules, dark web monitoring.
STIX/TAXII: Structured Threat Information Expression (STIX 2.1) is the standard format for sharing threat intel. TAXII (Trusted Automated eXchange of Indicator Information) is the transport protocol. Most TIPs support STIX/TAXII for automated ingestion.
IOC lifecycle management: IOCs have a shelf life — IP addresses and domains rotate frequently. Age out IOCs: suspicious after 30 days, critical malware infrastructure may last longer. Tag with confidence level, source, and last seen. Don't generate noise by using stale IOCs.
Diamond Model: four features of every intrusion — Adversary, Capability (malware/tools), Infrastructure (IPs, domains), Victim. Events pivot along edges to track campaigns and actor infrastructure.""")

    # ── SECURITY OPERATIONS ───────────────────────────────────────────────────
    topics.append("""SOC METRICS AND KPIs
Detection metrics: Mean Time to Detect (MTTD) — time from intrusion to detection. Target: < 24 hours for critical incidents. Mean Time to Respond (MTTR) — time from detection to containment. Target: < 4 hours for critical.
Alert quality: True Positive Rate (TPR / Recall) = TP / (TP + FN). False Positive Rate (FPR) = FP / (FP + TN). Alert-to-ticket ratio — high ratio indicates excessive false positives. Tune rules aggressively to reduce analyst fatigue.
Coverage metrics: % of MITRE ATT&CK techniques with detections. # of log sources onboarded vs total inventory. SIEM ingestion gaps (assets not sending logs).
Analyst productivity: alerts handled per analyst per day (target 10-15 quality alerts, not 200 noise alerts), escalation rate, tickets resolved without escalation.
Automation metrics: % of alert triage automated, SOAR playbook success rate, cases auto-closed.
Security posture: vulnerability remediation SLA compliance rate, % of assets with EDR coverage, patch compliance by asset criticality, # of critical findings from pen tests open vs closed.""")

    topics.append("""SIEM TUNING AND FALSE POSITIVE REDUCTION
Common sources of false positives: security scanners (whitelist scanner IPs), backup agents (whitelist backup traffic), patch management (whitelist WSUS/SCCM traffic), password sync tools triggering account lockout alerts, load balancers generating many connections.
Tuning approaches: add filter conditions to exclude known-good sources. Use risk scoring instead of binary alert/no-alert — accumulate low-confidence events into risk score. Time-based suppression for known maintenance windows.
Alert pyramid: SIEM receives raw logs → correlation rules produce events → events with context become alerts → analyst reviews alerts → confirmed incidents. Most organizations have inverted pyramid (too many alerts, too few true positives).
Content development lifecycle: develop rule → test in staging → deploy at informational → tune for 2 weeks → promote to alert if FP rate acceptable. Review all rules quarterly.
SOAR integration: automate repeatable triage steps — IP reputation lookup, user context enrichment, asset criticality lookup, similar alert aggregation. Reserve analyst time for decision-making, not data gathering.""")

    corpus = "\n\n".join(topics)
    if seed:
        corpus = seed + "\n\n" + corpus
    if code:
        corpus = corpus + "\n\n" + code

    outfile.write_text(corpus)
    log(f"Generated security corpus ({file_size_mb(outfile):.1f} MB)")

def generate_tool_docs():
    outdir = RAW_DIR / "tool_docs"; ensure_dir(outdir)
    outfile = outdir / "security_tools.txt"
    if outfile.exists() and file_size_mb(outfile) > 0.5:
        log(f"Already exists: {outfile.name}"); return
    log("Generating tool documentation...")
    sections = []

    sections.append("""NMAP — NETWORK SCANNER
Scan types: -sS (TCP SYN stealth, requires root), -sT (TCP connect, no root needed), -sU (UDP, slow), -sA (ACK — map firewall rules), -sN/-sF/-sX (NULL/FIN/Xmas — firewall evasion, unreliable on Windows).
Port specification: -p 22,80,443 (specific ports), -p 1-1024 (range), -p- (all 65535 ports), --top-ports 1000 (most common), --exclude-ports 80.
Service/OS detection: -sV (version detection, intensity 0-9), -O (OS detection, requires root), -A (enables -sV -O -sC --traceroute), --version-intensity 9 (aggressive version scan).
Nmap Scripting Engine (NSE): -sC (default scripts), --script=vuln (vulnerability scripts), --script=http-enum (web directory enum), --script=smb-enum-shares, --script=ssl-enum-ciphers, --script=ftp-anon (anonymous FTP check), --script=dns-zone-transfer.
Timing: -T0 paranoid (IDS evasion), -T1 sneaky, -T2 polite, -T3 normal (default), -T4 aggressive, -T5 insane.
Output: -oN file.txt (normal), -oX file.xml (XML for import), -oG file.gnmap (grepable), -oA basename (all three formats).
Useful combinations: nmap -sV -sC -p- --min-rate 5000 -oA full_scan target; nmap -sU --top-ports 200 target; nmap --script vuln -p 80,443,8080 target.""")

    sections.append("""WIRESHARK AND TSHARK — PACKET ANALYSIS
Display filter syntax (Wireshark/tshark):
Protocol filters: tcp, udp, http, http2, dns, tls, icmp, arp, smtp, ftp, ssh.
IP: ip.addr==10.0.0.1, ip.src==10.0.0.1, ip.dst!=192.168.0.0/16, ipv6.src==::1.
TCP: tcp.port==443, tcp.dstport==80, tcp.flags.syn==1 && tcp.flags.ack==0 (SYN scan), tcp.flags==0x012 (SYN-ACK).
HTTP: http.request.method=="POST", http.response.code==200, http.host contains "evil", http.request.uri contains "passwd".
DNS: dns.qry.name contains "malware", dns.qry.type==28 (AAAA), dns.flags.rcode!=0 (errors).
TLS: tls.handshake.type==1 (ClientHello), tls.record.content_type==21 (Alert).
Credentials: http.authbasic (basic auth), ftp.request.command=="PASS".
Useful workflows: Statistics > Conversations (find top talkers), Statistics > Protocol Hierarchy (traffic breakdown), Follow > TCP Stream (reconstruct session), Export Objects > HTTP (extract files).
tshark (CLI): tshark -r capture.pcap -Y "http.request" -T fields -e http.host -e http.request.uri | sort -u""")

    sections.append("""TCPDUMP — COMMAND-LINE PACKET CAPTURE
Basic capture: tcpdump -i eth0 (specify interface), tcpdump -i any (all interfaces), -nn (no name resolution — faster), -v/-vv/-vvv (verbosity).
Write/read: -w capture.pcap (write to file), -r capture.pcap (read file), -C 100 (rotate at 100MB), -W 10 (keep 10 files).
BPF filter syntax: host 10.0.0.1, src host 10.0.0.1, dst host 10.0.0.1, port 80, src port 443, not port 22, net 10.0.0.0/24, tcp, udp, icmp.
Compound filters: 'tcp port 80 and src host 10.0.0.1', 'not (src net 10.0.0.0/8 or dst net 10.0.0.0/8)'.
TCP flags: 'tcp[tcpflags] & (tcp-syn) != 0' (SYN), 'tcp[tcpflags] == (tcp-syn|tcp-ack)' (SYN-ACK), 'tcp[tcpflags] & (tcp-rst) != 0' (RST).
Display options: -A (ASCII payload), -X (hex+ASCII), -s 0 (capture full packet, not just header), -e (print ethernet headers), -q (quiet, less protocol info).
Examples: tcpdump -i eth0 -w /tmp/capture.pcap 'port 443' &; tcpdump -r capture.pcap -nn -A 'http'; tcpdump -i eth0 'tcp[tcpflags] & (tcp-syn) != 0 and not tcp[tcpflags] & (tcp-ack) != 0'""")

    sections.append("""VOLATILITY 3 — MEMORY FORENSICS FRAMEWORK
Setup: python3 vol.py -f memory.dmp [plugin]. Volatility 3 auto-detects OS, no profile needed.
Process analysis: windows.pslist (active processes from EPROCESS list), windows.pstree (tree view), windows.psscan (scan for EPROCESS — finds hidden processes), windows.cmdline (command line args), windows.dlllist (loaded DLLs per process).
Network: windows.netstat (active/closed connections — requires Windows 8+), windows.netscan (scan for connection structures).
Malware hunting: windows.malfind (find injected code — looks for MZ headers in non-file-backed memory), windows.handles (open handles — files, mutexes, registry keys), windows.vadinfo (virtual address descriptor — memory regions).
Registry: windows.registry.hivelist (loaded hives), windows.registry.printkey (query registry key), windows.hashdump (NTLM hashes from SAM/SYSTEM).
Files: windows.filescan (find FILE_OBJECT structures), windows.dumpfiles (extract files from memory).
Linux: linux.pslist, linux.bash (bash history from memory), linux.netstat, linux.malfind.
Useful workflow for triage: pslist → suspicious process → cmdline → netscan (check its connections) → dlllist (check DLLs) → malfind (check for injection).""")

    sections.append("""METASPLOIT FRAMEWORK — AUTHORIZED PENETRATION TESTING
Core concepts: msfconsole (main interface), modules (exploits, auxiliary, post, payloads, encoders, evasion, nops).
Basic workflow: search <term>, use exploit/module/path, show options, set RHOSTS target, set LHOST attacker_ip, run.
Payloads: msfvenom -p windows/x64/meterpreter/reverse_tcp LHOST=IP LPORT=4444 -f exe -o payload.exe. Staged (/) vs stageless (\_): staged is smaller but requires connection back to retrieve stage; stageless is larger but self-contained.
Post-exploitation (Meterpreter): sysinfo, getuid, getsystem (priv esc), hashdump, run post/multi/recon/local_exploit_suggester, migrate PID, screenshot, keyscan_start/dump, portfwd.
Auxiliary modules: scanner/smb/smb_ms17_010 (EternalBlue check), scanner/http/http_version, scanner/portscan/tcp.
Database: db_nmap -sV target (import nmap into MSF DB), hosts, services, vulns.
ALWAYS: obtain written authorization before using Metasploit. Document all actions. Scope limits what you can test. Use safe-check option where available to verify vulnerability without exploitation.""")

    sections.append("""BURP SUITE — WEB APPLICATION SECURITY TESTING
Proxy: intercept browser traffic. Set browser proxy to 127.0.0.1:8080. Install Burp CA certificate for HTTPS interception.
Repeater: send and modify individual HTTP requests. Right-click request → Send to Repeater → modify parameters → Send. Great for manual injection testing.
Intruder: automated parameter fuzzing. Payload positions with §markers§. Attack types: Sniper (one position), Battering ram (same payload in all), Pitchfork (parallel payload lists), Cluster bomb (all combinations — Cartesian product).
Scanner (Pro): automated vulnerability scanning. Right-click → Scan → select scope. Issues tab shows findings with confidence and severity. Passive scanning runs automatically on all proxied traffic.
Useful extensions: Logger++ (enhanced logging), Turbo Intruder (fast fuzzing), AuthMatrix (authorization testing), Retire.js (outdated JS detection), JSON Web Tokens (JWT analysis), Active Scan++ (additional scan checks).
Target scope: add domains to scope to prevent accidental out-of-scope testing. Project options → Scope → Include/Exclude patterns.
Collaborator: generates unique DNS/HTTP callbacks to detect out-of-band vulnerabilities like blind SSRF, blind XSS, XXE.""")

    sections.append("""SQLMAP — AUTOMATED SQL INJECTION TOOL
Basic usage: sqlmap -u "http://target.com/page?id=1" (GET parameter), sqlmap -u "http://target.com/login" --data "user=admin&pass=test" (POST).
Specify parameter: -p id (test specific parameter). Custom headers: -H "X-Auth: token". Cookies: --cookie "session=abc123". HTTP method: --method PUT.
Enumeration: --dbs (list databases), -D dbname --tables (list tables), -D dbname -T tablename --columns (list columns), -D dbname -T tablename -C col1,col2 --dump (dump data).
Techniques: --technique=BEUSTQ (B=boolean-based, E=error-based, U=UNION-based, S=stacked queries, T=time-based, Q=inline queries).
Evasion: --level 5 --risk 3 (more aggressive), --tamper=space2comment,between (tamper scripts for WAF bypass), --random-agent (random User-Agent), --tor (route through Tor), --delay 1 (slow down).
Output: results stored in ~/.sqlmap/output/. --batch (non-interactive, use defaults). --output-dir /tmp/sqlmap.
ALWAYS use only against systems you own or have written authorization to test.""")

    sections.append("""JOHN THE RIPPER AND HASHCAT — PASSWORD CRACKING (AUTHORIZED TESTING)
John the Ripper: john --wordlist=/usr/share/wordlists/rockyou.txt hashes.txt. Auto-detect format or specify: --format=NT (NTLM), --format=bcrypt, --format=sha512crypt. Rules: --rules=jumbo (apply mangling rules). Show cracked: john --show hashes.txt.
Hashcat modes: -a 0 dictionary attack, -a 1 combinator, -a 3 brute force/mask, -a 6 wordlist+mask, -a 7 mask+wordlist.
Hash types: -m 1000 (NTLM), -m 1800 (sha512crypt Unix), -m 3200 (bcrypt), -m 22000 (WPA-PBKDF2-PMKID+EAPOL), -m 13400 (KeePass), -m 5500 (NetNTLMv1), -m 5600 (NetNTLMv2).
Mask attack: hashcat -a 3 -m 1000 hashes.txt ?u?l?l?l?d?d?d?d (?u=uppercase, ?l=lowercase, ?d=digit, ?s=special, ?a=all).
Rules: hashcat -a 0 -r /usr/share/hashcat/rules/best64.rule hashes.txt rockyou.txt.
GPU acceleration: hashcat uses GPU by default (much faster than CPU). -O (optimized kernels), -w 3 (workload profile).
Use only on hashes from systems you own or have authorization to test.""")

    sections.append("""SPLUNK SPL — SECURITY QUERIES
Search basics: index=windows EventCode=4625 | stats count by src_ip, Account_Name. Time: earliest=-24h latest=now. Subsearches: [search index=threat_intel | fields ip | rename ip as src_ip].
Failed logons: index=windows EventCode=4625 | stats count by Account_Name, src_ip, Logon_Type | where count > 10 | sort -count
Lateral movement: index=windows EventCode=4624 Logon_Type=3 | stats dc(ComputerName) as hosts_accessed by Account_Name | where hosts_accessed > 5
Process execution: index=windows EventCode=4688 | where match(New_Process_Name, "(?i)(mimikatz|procdump|pwdump|wce)") | table _time, ComputerName, Creator_Process_Name, New_Process_Name, Process_Command_Line
Network connections: index=network dest_port=443 | stats count, dc(dest_ip) as unique_dests by src_ip | where count > 1000 and unique_dests < 3 | sort -count
DNS queries: index=dns | stats count by query | where count > 100 | sort -count
Data exfiltration: index=network dest_port=443 | stats sum(bytes_out) as total_out by src_ip | where total_out > 100000000 | sort -total_out""")

    sections.append("""ELASTIC / KIBANA KQL — SECURITY QUERIES
Basic KQL: event.code: 4625 and winlog.event_data.LogonType: 3. Wildcards: process.name: power*. Exists: http.request.body.bytes: *. Range: http.response.status_code >= 400.
EQL (Event Query Language) for sequences: sequence by host.name [process where process.name == "cmd.exe"] [network where destination.port == 443].
Useful queries:
Encoded PowerShell: process.name: powershell.exe and process.command_line: *-enc*
Mimikatz indicators: process.name: lsass.exe and event.action: accessed
Suspicious scheduled tasks: event.code: 4698 and winlog.event_data.TaskName: /Microsoft/Windows/*
C2 beaconing (Packetbeat): destination.ip: * and network.bytes < 1000 and event.duration > 60000000000
Failed logins: event.code: 4625 | stats count by source.ip, user.name | sort -count
Elastic Security rules use EQL, KQL, ML jobs, or threshold detectors. All ship with MITRE ATT&CK tags.""")

    sections.append("""HASHICORP VAULT — SECRETS MANAGEMENT
Core concepts: secrets engines (kv, pki, database, aws, ssh), auth methods (token, userpass, ldap, kubernetes, aws), policies (HCL defining path permissions), leases (TTL for dynamic secrets).
Dynamic secrets: vault read aws/creds/my-role (generates temp AWS keys that auto-revoke), vault read database/creds/readonly (generates temp DB credentials). Far superior to static secrets.
PKI secrets engine: issue short-lived certificates (1 hour TTL), auto-rotate, no need to manage CRL for each cert. vault write pki/issue/my-role common_name=app.example.com ttl=1h.
Kubernetes auth: pods authenticate with their K8s service account JWT. vault write auth/kubernetes/login role=my-role jwt=$SA_TOKEN.
CLI: vault kv put secret/myapp key=value; vault kv get secret/myapp; vault kv list secret/; vault token create -policy=my-policy -ttl=1h.
HA setup: Raft integrated storage (preferred over Consul for new deployments). Enable audit logging: vault audit enable file file_path=/var/log/vault/audit.log.""")

    sections.append("""TRIVY — CONTAINER AND IaC VULNERABILITY SCANNER
Container image scanning: trivy image nginx:latest, trivy image --severity HIGH,CRITICAL myapp:1.0, trivy image --format json --output results.json myapp.
Filesystem scanning: trivy fs /path/to/project (scans dependencies, IaC, secrets).
Git repo: trivy repo https://github.com/org/repo.
Kubernetes: trivy k8s --report summary cluster (scans all running workloads).
Secret detection: trivy fs --scanners secret . (finds hardcoded secrets).
IaC scanning: trivy config ./terraform/ (checks Terraform, Kubernetes YAML, Helm charts, Dockerfile for misconfigs).
SBOM generation: trivy image --format spdx-json --output sbom.json myapp (generate Software Bill of Materials).
CI/CD integration: trivy image --exit-code 1 --severity CRITICAL myapp:$TAG (fail pipeline on critical vulns).
Ignore file: .trivyignore file lists CVE IDs to suppress false positives with documented justification.""")

    sections.append("""ZEEK (FORMERLY BRO) — NETWORK SECURITY MONITORING
Zeek generates high-level logs from packet capture rather than storing raw pcaps — much more efficient for analysis.
Key log files: conn.log (all connections with duration, bytes, service), http.log (HTTP requests with method, URI, user-agent, status), dns.log (all DNS queries and responses), ssl.log (TLS connections with cert info), files.log (transferred files with hashes), x509.log (certificate details), weird.log (unusual protocol behavior).
Log analysis with zeek-cut: cat conn.log | zeek-cut id.orig_h id.resp_h id.resp_p proto duration | sort -k4 -rn | head 20.
Detecting C2: cat conn.log | zeek-cut id.orig_h id.resp_h duration | awk '$3 > 3600' (long connections). cat dns.log | zeek-cut query | sort | uniq -c | sort -rn (high-frequency DNS queries).
Scripts: Zeek has a scripting language for custom detection. Zeek packages extend functionality (zeek-package-manager). Critical packages: ja3, zeek-open-connections, hassh.
Integration: Zeek logs ingest well into Elastic/Splunk/Humio. RITA (Real Intelligence Threat Analytics) analyzes Zeek logs for C2 beacons, long connections, and DNS tunneling.""")

    sections.append("""OPENSSL — CERTIFICATE AND CRYPTO CLI REFERENCE
Certificate inspection: openssl x509 -in cert.pem -text -noout (view cert details), openssl x509 -in cert.pem -noout -dates (check expiry), openssl x509 -noout -fingerprint -sha256 -in cert.pem.
Remote cert check: openssl s_client -connect example.com:443 -servername example.com (SNI) </dev/null 2>/dev/null | openssl x509 -noout -text.
Check cipher support: openssl s_client -connect target:443 -cipher "RC4" (test if RC4 accepted), nmap --script ssl-enum-ciphers -p 443 target.
Generate keys: openssl genrsa -out key.pem 4096 (RSA), openssl ecparam -genkey -name prime256v1 -out key.pem (EC P-256).
CSR: openssl req -new -key key.pem -out req.csr -subj "/CN=example.com/O=Org".
Self-signed cert: openssl req -x509 -newkey rsa:4096 -keyout key.pem -out cert.pem -days 365 -nodes.
Verify cert chain: openssl verify -CAfile ca-bundle.pem cert.pem.
Hash files: openssl dgst -sha256 file.bin. Encrypt file: openssl enc -aes-256-cbc -pbkdf2 -in plain.txt -out enc.bin.""")

    sections.append("""YARA — MALWARE PATTERN MATCHING
Basic rule structure:
rule example_rule {
    meta:
        description = "Detects suspicious PowerShell"
        author = "Security Team"
        date = "2024-01-01"
        severity = "high"
    strings:
        $s1 = "IEX" nocase
        $s2 = "DownloadString" nocase
        $s3 = "FromBase64String" nocase
        $hex = { 4D 5A 90 00 }  // MZ header
        $re = /[A-Za-z0-9+\/]{40,}={0,2}/  // base64 blob
    condition:
        2 of ($s*) or $hex at 0
}
Modifiers: ascii (default), wide (UTF-16LE), nocase, fullword (whole word only), private (don't include in output).
Condition operators: any of them, all of them, 2 of ($s*), #s1 > 5 (count matches), @s1[0] < 100 (offset), filesize < 1MB, uint16(0) == 0x5A4D (MZ check at offset 0).
External variables: rule using -d flag: yara -d filename=suspicious.exe rule.yar target.
Scanning: yara -r rules/ /path/to/scan (recursive), yara -p 4 (parallel threads).
Testing: yaralyzer or yarGen for auto-generating rules from samples.""")

    sections.append("""GOBUSTER AND FFUF — WEB DIRECTORY AND PARAMETER FUZZING
Gobuster: gobuster dir -u http://target.com -w /usr/share/wordlists/dirbuster/directory-list-2.3-medium.txt -x php,html,txt -t 50 -o results.txt.
Flags: -t (threads, default 10), -x (extensions), -k (skip SSL verify), -H "Authorization: Bearer token" (custom header), -c "session=abc" (cookie), -s 200,301,302 (status codes to show), --exclude-length 0 (hide empty responses), -b 404,403 (blacklist status codes).
Gobuster DNS: gobuster dns -d example.com -w subdomains.txt -i (show IPs).
FFUF (Fuzz Faster U Fool): ffuf -u http://target.com/FUZZ -w wordlist.txt -mc 200,301 (match codes) -fc 404 (filter codes) -fs 1234 (filter size) -fw 10 (filter words) -fl 1 (filter lines).
FFUF virtual host fuzzing: ffuf -u http://target.com -H "Host: FUZZ.target.com" -w subdomains.txt -fs 0.
FFUF parameter fuzzing: ffuf -u "http://target.com/page?FUZZ=value" -w params.txt.
POST body fuzzing: ffuf -u http://target.com/login -X POST -d "username=admin&password=FUZZ" -w passwords.txt -fc 401.
Rate limiting: -rate 100 (requests per second), -p 0.1 (pause between requests in seconds).""")

    outfile.write_text("\n\n".join(sections))
    log(f"Generated tool docs ({file_size_mb(outfile):.1f} MB)")

def print_status():
    print("=" * 60)
    print("  Security Data Status")
    print("=" * 60)
    sources = [
        ("NVD CVEs", RAW_DIR/"nvd"/"cve_descriptions.jsonl"),
        ("MITRE ATT&CK", RAW_DIR/"mitre"/"attack_techniques.jsonl"),
        ("RFCs", RAW_DIR/"rfcs"/"security_rfcs.txt"),
        ("CWE Database", RAW_DIR/"cwe"/"cwe_descriptions.txt"),
        ("CAPEC Patterns", RAW_DIR/"capec"/"capec_patterns.txt"),
        ("CISA KEV", RAW_DIR/"cisa"/"cisa_kev.txt"),
        ("OSV Vulnerabilities", RAW_DIR/"osv"/"osv_vulns.txt"),
        ("Synthetic Security", RAW_DIR/"synthetic_security"/"security_corpus.txt"),
        ("Tool Docs", RAW_DIR/"tool_docs"/"security_tools.txt"),
        ("Wikipedia", RAW_DIR/"wikipedia"/"security_articles.txt"),
    ]
    total = 0
    for name, path in sources:
        mb = file_size_mb(path)
        total += mb
        status = f"{mb:.1f} MB" if mb > 0 else "—"
        print(f"  {name:<28} {status:>10}")
    print(f"  {'─'*40}")
    print(f"  {'SECURITY TOTAL':<28} {total:>8.1f} MB")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--source", choices=["cwe","capec","cisa","osv","synthetic","tools"])
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.status: print_status(); return
    if not args.all and not args.source: parser.print_help(); return
    fns = {"cwe": download_cwe, "capec": download_capec, "cisa": download_cisa_kev,
           "osv": download_osv, "synthetic": generate_security_corpus, "tools": generate_tool_docs}
    if args.source: fns[args.source]()
    elif args.all:
        for fn in fns.values(): fn()
    print_status()

if __name__ == "__main__": main()
