import { useState, useEffect, useRef } from "react";
import DEMO_QA from "./demo_qa.json";

const EXPERIMENTAL_NOTE = "Experimental: a small model built from scratch. It can state wrong details, such as made-up CVE or ATT&CK IDs, so verify before relying on them.";
const API_URL = import.meta.env.VITE_API_URL || "http://localhost:5000";

const ALERTS = [
  { id:"ALT-0847", title:"PowerShell Encoded Command Execution", source:"EDR - CrowdStrike", severity:"critical", score:92, src_ip:"10.0.12.45", dst_ip:"185.220.101.34", hostname:"WRK-FIN-042", user:"j.martinez", mitre:["T1059.001","T1027"], tactics:["Execution","Defense Evasion"],
    raw_log:'Process: powershell.exe | Args: -enc SQBFAFgAIAAoAE4AZQB3AC... | PID: 4892 | PPID: 3104 (explorer.exe)',
    demo_analysis:"A PowerShell process launched with a Base64-encoded command — a common technique to obfuscate malicious payloads. The encoded command decodes to a download cradle fetching a remote script. Parent process (explorer.exe) suggests user-initiated execution, likely via phishing. Recommended: isolate host, capture memory dump, block external IP, investigate email activity.",
    demo_playbook:["Isolate host WRK-FIN-042 from network","Capture memory dump using WinPmem","Block IP 185.220.101.34 at firewall","Check email gateway for messages to j.martinez","Search EDR for other hosts connecting to 185.220.101.34","Preserve PowerShell script block logs (Event ID 4104)","Escalate to Tier 2 for malware analysis"] },
  { id:"ALT-0848", title:"Kerberoasting - Suspicious TGS Request", source:"SIEM - Splunk", severity:"high", score:78, src_ip:"10.0.8.22", dst_ip:"10.0.1.5", hostname:"WRK-DEV-019", user:"svc_backup", mitre:["T1558.003"], tactics:["Credential Access"],
    raw_log:'EventID: 4769 | ServiceName: MSSQLSvc/DB-PROD-01 | TicketEncryption: 0x17 (RC4) | Client: svc_backup@CORP.LOCAL',
    demo_analysis:"Multiple Kerberos TGS requests using RC4 encryption (downgraded from AES), targeting service accounts with SPNs. Consistent with Kerberoasting — requesting tickets for offline password cracking. The svc_backup account may be compromised.",
    demo_playbook:["Verify svc_backup logon history","Reset targeted service account password","Audit all SPN accounts for weak passwords","Enable AES-only Kerberos via Group Policy","Check for BloodHound artifacts on WRK-DEV-019"] },
  { id:"ALT-0849", title:"Lateral Movement via PsExec", source:"EDR - SentinelOne", severity:"critical", score:88, src_ip:"10.0.12.45", dst_ip:"10.0.5.100", hostname:"SRV-DC-01", user:"admin_jsmith", mitre:["T1570","T1021.002"], tactics:["Lateral Movement"],
    raw_log:'Service installed: PSEXESVC | Path: %SystemRoot%\\PSEXESVC.exe | Source: 10.0.12.45 | Account: CORP\\admin_jsmith',
    demo_analysis:"PsExec service installation on the domain controller from the same workstation involved in the PowerShell alert. Indicates lateral movement after initial compromise using admin credentials. DC access suggests potential domain-level persistence.",
    demo_playbook:["CRITICAL: Isolate SRV-DC-01 with IT coordination","Block all traffic from 10.0.12.45","Reset admin_jsmith credentials","Check for DCSync or NTDS.dit extraction","Activate full incident response","Begin forensic imaging of both hosts"] },
  { id:"ALT-0850", title:"DNS Tunneling - Anomalous Query Pattern", source:"NDR - Zeek", severity:"medium", score:65, src_ip:"10.0.9.88", dst_ip:"8.8.8.8", hostname:"WRK-MKT-007", user:"a.chen", mitre:["T1071.004","T1048.003"], tactics:["Command and Control","Exfiltration"],
    raw_log:'DNS Query: aG9zdG5hbWU9V1JLLU1LVC0wMDc=.data.evil-c2.com | Type: TXT | Freq: 142 queries/min',
    demo_analysis:"High-volume DNS queries with Base64-encoded subdomain labels to an external domain. Characteristic of DNS tunneling for data exfiltration or C2 channels. Query frequency (142/min) suggests automated tooling.",
    demo_playbook:["Block domain evil-c2.com at DNS and firewall","Isolate WRK-MKT-007","Decode Base64 subdomains to identify exfiltrated data","Search for dnscat2/iodine on the host","Review a.chen's recent file access"] },
  { id:"ALT-0851", title:"Brute Force - Multiple Failed Logins", source:"SIEM - Splunk", severity:"low", score:35, src_ip:"203.0.113.42", dst_ip:"10.0.1.10", hostname:"VPN-GW-01", user:"multiple", mitre:["T1110.001"], tactics:["Credential Access"],
    raw_log:'EventID: 4625 | LogonType: 10 | TargetUsers: admin,administrator,root | SourceIP: 203.0.113.42 | Failures: 847/300s',
    demo_analysis:"External IP conducting credential brute force against VPN gateway at high rate. Volume suggests targeted campaign. Verify if targeted usernames are valid and ensure lockout policies are active.",
    demo_playbook:["Block 203.0.113.42 at perimeter firewall","Verify account lockout policy (threshold: 5)","Check if targeted usernames are valid accounts","Add IP to threat intel watchlist","Consider geo-based access controls"] },
];

const SEV = {
  critical:{c:"#ff2b2b",bg:"#1a0505",l:"CRIT"}, high:{c:"#ff8c00",bg:"#1a0f00",l:"HIGH"},
  medium:{c:"#eab308",bg:"#1a1500",l:"MED"}, low:{c:"#22c55e",bg:"#001a0a",l:"LOW"},
};

const MITRE = {
  "T1059.001":"PowerShell","T1027":"Obfuscated Files","T1558.003":"Kerberoasting",
  "T1570":"Lateral Tool Transfer","T1021.002":"SMB/Admin Shares",
  "T1071.004":"DNS C2","T1048.003":"Exfil Unencrypted","T1110.001":"Password Guessing",
};

export default function SOC() {
  const [sel, setSel] = useState(null);
  const [tab, setTab] = useState("analysis");
  const [filt, setFilt] = useState("all");
  const [analysis, setAnalysis] = useState("");
  const [playbook, setPlaybook] = useState([]);
  const [loading, setLoading] = useState(false);
  const [pbLoading, setPbLoading] = useState(false);
  const [chat, setChat] = useState([]);
  const [inp, setInp] = useState("");
  const [typing, setTyping] = useState(false);
  const [apiUp, setApiUp] = useState(false);
  const [time, setTime] = useState(new Date());
  const chatEnd = useRef(null);
  const [view, setView] = useState("alerts");
  const [gchat, setGchat] = useState([]);
  const [ginp, setGinp] = useState("");
  const [gtyping, setGtyping] = useState(false);
  const gchatEnd = useRef(null);

  // Check API health
  useEffect(() => {
    const check = () => fetch(`${API_URL}/api/health`).then(r=>r.json()).then(d=>setApiUp(d.status==="ok")).catch(()=>setApiUp(false));
    check(); const t = setInterval(check, 10000); return ()=>clearInterval(t);
  }, []);

  useEffect(() => { const t=setInterval(()=>setTime(new Date()),1000); return()=>clearInterval(t); }, []);
  useEffect(() => { chatEnd.current?.scrollIntoView({behavior:"smooth"}); }, [chat]);
  useEffect(() => { gchatEnd.current?.scrollIntoView({behavior:"smooth"}); }, [gchat]);

  const filtered = filt==="all" ? ALERTS : ALERTS.filter(a=>a.severity===filt);
  const stats = {total:5, crit:2, high:1, med:1, low:1};

  const pick = async (a) => {
    setSel(a); setTab("analysis"); setChat([]); setAnalysis(""); setPlaybook([]);
    setLoading(true);
    if (apiUp) {
      try {
        const res = await fetch(`${API_URL}/api/analyze`, {
          method:"POST", headers:{"Content-Type":"application/json"},
          body: JSON.stringify({alert:a})
        });
        const data = await res.json();
        setAnalysis(data.analysis || data.error || "No response");
      } catch { setAnalysis(a.demo_analysis); }
    } else {
      await new Promise(r=>setTimeout(r,800+Math.random()*600));
      setAnalysis(a.demo_analysis);
    }
    setLoading(false);
  };

  const loadPlaybook = async () => {
    if (!sel) return;
    setPbLoading(true); setPlaybook([]);
    if (apiUp) {
      try {
        const res = await fetch(`${API_URL}/api/playbook`, {
          method:"POST", headers:{"Content-Type":"application/json"},
          body: JSON.stringify({alert:sel})
        });
        const data = await res.json();
        const text = data.playbook || "";
        const steps = text.split(/\d+[\.\)]\s*/).filter(s=>s.trim().length>5).map(s=>s.trim());
        setPlaybook(steps.length > 0 ? steps : sel.demo_playbook);
      } catch { setPlaybook(sel.demo_playbook); }
    } else {
      await new Promise(r=>setTimeout(r,600));
      setPlaybook(sel.demo_playbook);
    }
    setPbLoading(false);
  };

  useEffect(() => { if (tab==="playbook" && sel && playbook.length===0) loadPlaybook(); }, [tab, sel]);

  const send = async () => {
    if (!inp.trim()||typing||!sel) return;
    const m=inp.trim(); setInp(""); setChat(p=>[...p,{r:"u",c:m}]); setTyping(true);
    if (apiUp) {
      try {
        const res = await fetch(`${API_URL}/api/alert-chat`, {
          method:"POST", headers:{"Content-Type":"application/json"},
          body: JSON.stringify({message:m, alert:sel})
        });
        const data = await res.json();
        setChat(p=>[...p,{r:"a",c:data.response||data.error||"No response"}]);
      } catch { setChat(p=>[...p,{r:"a",c:"The live model didn't respond. Try again in a moment, or explore the pre-generated analysis and playbook tabs."}]); }
    } else {
      await new Promise(r=>setTimeout(r,500+Math.random()*800));
      const fallback = {
        block:"Block the source IP at the perimeter firewall and add to threat intel blocklist. Create SIEM correlation rules for future connections from this address range.",
        isolat:"Isolate the host via EDR console. Do NOT power off — preserve volatile memory. Begin memory acquisition with WinPmem before other actions.",
        investigat:"Collect forensic artifacts: memory dump, disk image, event logs. Review process chain, check persistence mechanisms, correlate network connections with threat intel.",
        report:"Include: executive summary, timeline, affected systems, root cause, MITRE mapping, evidence, containment actions, remediation steps, prevention recommendations.",
      };
      const l=m.toLowerCase(); let resp="I can help with blocking IPs, isolating hosts, investigating artifacts, and generating reports. Ask about specific response actions.";
      for(const k of Object.keys(fallback)){if(l.includes(k)){resp=fallback[k];break;}}
      setChat(p=>[...p,{r:"a",c:resp}]);
    }
    setTyping(false);
  };

  // Demo-mode matching: best keyword-overlap against pre-generated model answers
  const matchDemo = (q) => {
    const l = ` ${q.toLowerCase()} `;
    let best = null, bestScore = 0;
    for (const qa of DEMO_QA) {
      const score = qa.keywords.filter(k => l.includes(k)).length;
      if (score > bestScore) { best = qa; bestScore = score; }
    }
    return best;
  };

  const gsend = async (preset) => {
    const m = (preset ?? ginp).trim();
    if (!m || gtyping) return;
    setGinp(""); setGchat(p=>[...p,{r:"u",c:m}]); setGtyping(true);
    if (apiUp) {
      try {
        const res = await fetch(`${API_URL}/api/chat`, {
          method:"POST", headers:{"Content-Type":"application/json"},
          body: JSON.stringify({message:m})
        });
        const data = await res.json();
        setGchat(p=>[...p,{r:"a",c:data.response||data.error||"No response"}]);
      } catch { setGchat(p=>[...p,{r:"a",c:"Could not reach the CyberLLM API — falling back to demo mode. Try one of the suggested questions."}]); }
    } else {
      await new Promise(r=>setTimeout(r,700+Math.random()*900));
      const hit = matchDemo(m);
      setGchat(p=>[...p,{r:"a",c: hit ? hit.answer :
        "Demo mode covers common security topics — try asking about SQL injection, XSS, ransomware, incident response, MITRE ATT&CK, zero trust, phishing, Kerberoasting, SIEM, EDR, or penetration testing. (Live inference answers anything when the API is connected.)"}]);
    }
    setGtyping(false);
  };

  const mono="'Menlo','Consolas',monospace", sans="'Segoe UI',system-ui,sans-serif";

  return (
    <div style={{height:"100vh",display:"flex",flexDirection:"column",background:"#050709",color:"#b8bfcc",fontFamily:sans,overflow:"hidden"}}>
      <style>{`@keyframes fs{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:translateY(0)}}
@keyframes p2{0%,100%{opacity:1}50%{opacity:.25}}
::-webkit-scrollbar{width:3px}::-webkit-scrollbar-track{background:transparent}::-webkit-scrollbar-thumb{background:#1a1f2e;border-radius:2px}
input::placeholder{color:#252a38}`}</style>

      {/* Top Bar */}
      <div style={{height:44,background:"#08090e",borderBottom:"1px solid #151a28",display:"flex",alignItems:"center",justifyContent:"space-between",padding:"0 14px"}}>
        <div style={{display:"flex",alignItems:"center",gap:8}}>
          <div style={{width:26,height:26,borderRadius:5,background:"linear-gradient(135deg,#00e87b,#00a858)",display:"flex",alignItems:"center",justifyContent:"center",fontSize:12,fontWeight:800,color:"#000"}}>S</div>
          <span style={{fontSize:14,fontWeight:700,color:"#00e87b"}}>SOC Assistant</span>
          <span style={{fontSize:10,color:"#2a3048",fontFamily:mono,marginLeft:4}}>CyberLLM-1B</span>
          <div style={{display:"flex",gap:2,marginLeft:16,background:"#0a0c14",borderRadius:5,padding:2}}>
            {[["alerts","ALERT TRIAGE"],["chat","CHAT WITH CYBERLLM"]].map(([k,l])=>(
              <button key={k} onClick={()=>setView(k)} style={{padding:"4px 10px",borderRadius:4,border:"none",fontSize:9.5,fontWeight:700,cursor:"pointer",fontFamily:mono,letterSpacing:.5,background:view===k?"#0f1a14":"transparent",color:view===k?"#00e87b":"#3a4058"}}>{l}</button>
            ))}
          </div>
        </div>
        <div style={{display:"flex",alignItems:"center",gap:14}}>
          <div style={{display:"flex",alignItems:"center",gap:5}}>
            <div style={{width:6,height:6,borderRadius:"50%",background:apiUp?"#00e87b":"#ff2b2b",animation:"p2 2s infinite"}}/>
            <span style={{fontSize:10,color:apiUp?"#00e87b":"#ff2b2b",fontFamily:mono}}>{apiUp?"LLM CONNECTED":"DEMO MODE"}</span>
          </div>
          <span style={{fontSize:11,color:"#2a3048",fontFamily:mono}}>{time.toLocaleTimeString()}</span>
        </div>
      </div>

      {view==="chat" ? (
      <div style={{flex:1,display:"flex",flexDirection:"column",overflow:"hidden",maxWidth:860,width:"100%",margin:"0 auto",padding:"0 20px",boxSizing:"border-box"}}>
        <div style={{padding:"14px 0 10px",borderBottom:"1px solid #151a28",display:"flex",justifyContent:"space-between",alignItems:"baseline"}}>
          <div>
            <div style={{fontSize:15,fontWeight:700,color:"#dde0e8"}}>Chat with CyberLLM</div>
            <div style={{fontSize:10.5,color:"#3a4058",marginTop:3}}>
              1.13B-parameter transformer built from scratch — GQA attention, SwiGLU, RoPE, custom 32K tokeniser
            </div>
          </div>
          <span title={apiUp?EXPERIMENTAL_NOTE:undefined} style={{fontSize:9,color:apiUp?"#00e87b":"#eab308",fontFamily:mono,flexShrink:0}}>
            {apiUp?<>LIVE INFERENCE · <span style={{color:"#eab308"}}>EXPERIMENTAL</span></>:"PRE-GENERATED BY THE REAL MODEL"}
          </span>
        </div>
        <div style={{flex:1,overflowY:"auto",padding:"14px 0"}}>
          {gchat.length===0&&(
            <div style={{animation:"fs .4s ease"}}>
              <div style={{fontSize:12,color:"#4a5068",marginBottom:12,lineHeight:1.6}}>
                Ask a security question. {apiUp
                  ? "Responses are generated live on a CPU (about 20–40 s). " + EXPERIMENTAL_NOTE
                  : "Demo mode: answers below were pre-generated by the actual model running locally — pick a topic or type your own."}
              </div>
              <div style={{display:"flex",flexWrap:"wrap",gap:6}}>
                {DEMO_QA.slice(0,12).map(qa=>(
                  <button key={qa.question} onClick={()=>gsend(qa.question)} style={{padding:"6px 11px",borderRadius:14,border:"1px solid #151a28",background:"#0a0c14",color:"#8890a8",fontSize:11,cursor:"pointer",fontFamily:sans}}
                    onMouseEnter={e=>{e.currentTarget.style.borderColor="#0a3018";e.currentTarget.style.color="#00e87b"}}
                    onMouseLeave={e=>{e.currentTarget.style.borderColor="#151a28";e.currentTarget.style.color="#8890a8"}}>{qa.question}</button>
                ))}
              </div>
            </div>
          )}
          {gchat.map((m,i)=>(
            <div key={i} style={{display:"flex",gap:8,marginBottom:14,animation:"fs .3s ease"}}>
              <div style={{width:22,height:22,borderRadius:4,flexShrink:0,background:m.r==="u"?"#0e0e1e":"#081a10",border:`1px solid ${m.r==="u"?"#1a1a30":"#0a3018"}`,display:"flex",alignItems:"center",justifyContent:"center",fontSize:9,fontWeight:700,color:m.r==="u"?"#4444aa":"#00e87b"}}>{m.r==="u"?"Y":"C"}</div>
              <div style={{fontSize:m.r==="a"?12:12.5,lineHeight:1.7,color:m.r==="u"?"#b8bfcc":"#8890a8",fontFamily:m.r==="a"?mono:sans,whiteSpace:"pre-wrap"}}>{m.c}</div>
            </div>
          ))}
          {gtyping&&<div style={{display:"flex",gap:3,padding:6}}>{[0,1,2].map(i=><div key={i} style={{width:4,height:4,borderRadius:"50%",background:"#00e87b",animation:`p2 1.4s infinite ${i*.2}s`}}/>)}</div>}
          <div ref={gchatEnd}/>
        </div>
        <div style={{display:"flex",gap:6,padding:"10px 0 16px"}}>
          <input value={ginp} onChange={e=>setGinp(e.target.value)} onKeyDown={e=>e.key==="Enter"&&gsend()} placeholder="Ask CyberLLM a security question..." style={{flex:1,background:"#0a0c14",border:"1px solid #151a28",borderRadius:5,padding:"9px 12px",color:"#b8bfcc",fontSize:12.5,outline:"none",fontFamily:sans}}/>
          <button onClick={()=>gsend()} disabled={gtyping} style={{padding:"9px 16px",borderRadius:5,border:"none",background:"#00e87b",color:"#000",fontWeight:700,fontSize:11.5,cursor:"pointer",fontFamily:sans}}>Send</button>
        </div>
      </div>
      ) : (
      <div style={{flex:1,display:"flex",overflow:"hidden"}}>
        {/* Sidebar */}
        <div style={{width:310,borderRight:"1px solid #151a28",display:"flex",flexDirection:"column",background:"#070810"}}>
          <div style={{padding:"8px 12px",borderBottom:"1px solid #151a28",display:"flex",justifyContent:"space-between",alignItems:"center"}}>
            <span style={{fontSize:11,fontWeight:700,color:"#4a5068"}}>ALERTS</span>
            <span style={{fontSize:10,fontWeight:700,color:"#ff2b2b",background:"#1a0505",padding:"1px 6px",borderRadius:3,fontFamily:mono}}>{stats.crit} CRIT</span>
          </div>
          <div style={{display:"flex",gap:3,padding:"6px 12px",borderBottom:"1px solid #151a28"}}>
            {["all","critical","high","medium","low"].map(f=>(
              <button key={f} onClick={()=>setFilt(f)} style={{padding:"2px 6px",borderRadius:3,border:"none",fontSize:9,fontWeight:600,cursor:"pointer",fontFamily:mono,background:filt===f?"#0f1a14":"transparent",color:filt===f?"#00e87b":"#2a3048"}}>{f.toUpperCase()}</button>
            ))}
          </div>
          <div style={{flex:1,overflowY:"auto"}}>
            {filtered.map(a=>{const sv=SEV[a.severity];const on=sel?.id===a.id;return(
              <div key={a.id} onClick={()=>pick(a)} style={{padding:"10px 12px",borderBottom:"1px solid #0e1118",cursor:"pointer",background:on?"#0c1018":"transparent",borderLeft:on?`2px solid ${sv.c}`:"2px solid transparent",transition:"all .12s"}}
                onMouseEnter={e=>{if(!on)e.currentTarget.style.background="#0a0c14"}} onMouseLeave={e=>{if(!on)e.currentTarget.style.background="transparent"}}>
                <div style={{display:"flex",justifyContent:"space-between",gap:6}}>
                  <span style={{fontSize:11.5,fontWeight:600,color:"#c0c8d8",lineHeight:1.3}}>{a.title}</span>
                  <span style={{fontSize:9,fontWeight:700,color:sv.c,background:sv.bg,padding:"1px 5px",borderRadius:3,fontFamily:mono,flexShrink:0}}>{sv.l}</span>
                </div>
                <div style={{display:"flex",justifyContent:"space-between",marginTop:5}}>
                  <span style={{fontSize:9,color:"#252a38",fontFamily:mono}}>{a.id}</span>
                  <span style={{fontSize:9,color:"#252a38",fontFamily:mono}}>{a.hostname}</span>
                </div>
              </div>
            );})}
          </div>
        </div>

        {/* Main */}
        <div style={{flex:1,display:"flex",flexDirection:"column",overflow:"hidden"}}>
          <div style={{display:"flex",borderBottom:"1px solid #151a28",background:"#070810"}}>
            {[["Total",stats.total,"#b8bfcc"],["Critical",stats.crit,"#ff2b2b"],["High",stats.high,"#ff8c00"],["Medium",stats.med,"#eab308"],["Low",stats.low,"#22c55e"]].map(([l,v,c])=>(
              <div key={l} style={{flex:1,padding:"8px 12px",borderRight:"1px solid #151a28",textAlign:"center"}}>
                <div style={{fontSize:20,fontWeight:700,color:c,fontFamily:mono}}>{v}</div>
                <div style={{fontSize:8,color:"#2a3048",textTransform:"uppercase",letterSpacing:.5,marginTop:1}}>{l}</div>
              </div>
            ))}
          </div>

          {sel?(
          <>
            <div style={{padding:"10px 14px",borderBottom:"1px solid #151a28",background:"#070810",display:"flex",justifyContent:"space-between",alignItems:"center"}}>
              <div>
                <div style={{fontSize:14,fontWeight:700,color:"#dde0e8"}}>{sel.title}</div>
                <div style={{fontSize:10,color:"#2a3048",fontFamily:mono,marginTop:2}}>{sel.id} · {sel.source} · {sel.user}@{sel.hostname}</div>
              </div>
              <div style={{width:42,height:42,borderRadius:"50%",border:`2px solid ${SEV[sel.severity].c}`,display:"flex",alignItems:"center",justifyContent:"center",fontFamily:mono,fontSize:14,fontWeight:700,color:SEV[sel.severity].c}}>{sel.score}</div>
            </div>

            <div style={{display:"flex",borderBottom:"1px solid #151a28",background:"#070810"}}>
              {[["analysis","AI Analysis"],["playbook","Playbook"],["mitre","MITRE ATT&CK"],["raw","Raw Log"],["chat","Ask CyberLLM"]].map(([k,l])=>(
                <button key={k} onClick={()=>setTab(k)} style={{padding:"7px 14px",fontSize:11,fontWeight:600,cursor:"pointer",border:"none",background:"transparent",color:tab===k?"#00e87b":"#2a3048",borderBottom:tab===k?"2px solid #00e87b":"2px solid transparent",fontFamily:sans}}>{l}</button>
              ))}
            </div>

            <div style={{flex:1,overflowY:"auto",padding:14}}>
              {tab==="analysis"&&(
                <div>
                  <div style={{background:"#0a0c14",border:"1px solid #151a28",borderRadius:6,padding:14,marginBottom:10}}>
                    <div style={{display:"flex",justifyContent:"space-between",alignItems:"center",marginBottom:8}}>
                      <span style={{fontSize:9,fontWeight:700,color:"#2a3048",textTransform:"uppercase",letterSpacing:.8}}>CyberLLM Threat Analysis</span>
                      {apiUp && <span title={EXPERIMENTAL_NOTE} style={{fontSize:9,color:"#00e87b",fontFamily:mono}}>LIVE · <span style={{color:"#eab308"}}>EXPERIMENTAL</span></span>}
                    </div>
                    {loading?(
                      <div style={{display:"flex",alignItems:"center",gap:6,color:"#2a3048"}}>
                        {[0,1,2].map(i=><div key={i} style={{width:4,height:4,borderRadius:"50%",background:"#00e87b",animation:`p2 1.4s infinite ${i*.2}s`}}/>)}
                        <span style={{fontSize:11,fontFamily:mono}}>{apiUp?"Analysing with CyberLLM (about 20–40 s)...":"Loading..."}</span>
                      </div>
                    ):(
                      <div style={{animation:"fs .4s ease"}}>
                        <div style={{fontSize:12.5,lineHeight:1.75,color:"#8890a8"}}>{analysis}</div>
                        {apiUp && analysis && <div style={{marginTop:10,fontSize:10.5,color:"#8a7a3a",lineHeight:1.5}}>⚠ {EXPERIMENTAL_NOTE}</div>}
                      </div>
                    )}
                  </div>
                  <div style={{background:"#0a0c14",border:"1px solid #151a28",borderRadius:6,padding:14}}>
                    <div style={{fontSize:9,fontWeight:700,color:"#2a3048",textTransform:"uppercase",letterSpacing:.8,marginBottom:8}}>Details</div>
                    <div style={{display:"grid",gridTemplateColumns:"1fr 1fr 1fr",gap:6}}>
                      {[["Source IP",sel.src_ip],["Dest IP",sel.dst_ip],["Host",sel.hostname],["User",sel.user],["Score",`${sel.score}/100`],["Source",sel.source]].map(([l,v])=>(
                        <div key={l} style={{padding:"6px 8px",background:"#06080c",borderRadius:3}}>
                          <div style={{fontSize:9,color:"#1a1f2e"}}>{l}</div>
                          <div style={{fontSize:11,color:"#8890a8",fontFamily:mono}}>{v}</div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              )}

              {tab==="playbook"&&(
                <div style={{background:"#0a0c14",border:"1px solid #151a28",borderRadius:6,padding:14}}>
                  <div style={{display:"flex",justifyContent:"space-between",alignItems:"center",marginBottom:10}}>
                    <span style={{fontSize:9,fontWeight:700,color:"#2a3048",textTransform:"uppercase",letterSpacing:.8}}>Response Playbook</span>
                    {apiUp && <span style={{fontSize:9,color:"#00e87b",fontFamily:mono}}>GENERATED BY LLM</span>}
                  </div>
                  {pbLoading?(
                    <div style={{display:"flex",alignItems:"center",gap:6}}>
                      {[0,1,2].map(i=><div key={i} style={{width:4,height:4,borderRadius:"50%",background:"#00e87b",animation:`p2 1.4s infinite ${i*.2}s`}}/>)}
                      <span style={{fontSize:11,color:"#2a3048",fontFamily:mono}}>Generating playbook...</span>
                    </div>
                  ):playbook.map((step,i)=>(
                    <div key={i} style={{display:"flex",gap:8,padding:"7px 0",borderBottom:"1px solid #0e1118",animation:`fs .3s ease ${i*.06}s both`}}>
                      <div style={{width:20,height:20,borderRadius:"50%",background:"#081a10",color:"#00e87b",display:"flex",alignItems:"center",justifyContent:"center",fontSize:9,fontWeight:700,flexShrink:0}}>{i+1}</div>
                      <div style={{fontSize:12,color:"#8890a8",lineHeight:1.5}}>{step}</div>
                    </div>
                  ))}
                </div>
              )}

              {tab==="mitre"&&(
                <div>
                  <div style={{background:"#0a0c14",border:"1px solid #151a28",borderRadius:6,padding:14,marginBottom:10}}>
                    <div style={{fontSize:9,fontWeight:700,color:"#2a3048",textTransform:"uppercase",letterSpacing:.8,marginBottom:10}}>Mapped Techniques</div>
                    {sel.mitre.map(tid=>(
                      <div key={tid} style={{padding:"8px 10px",background:"#06080c",borderRadius:4,border:"1px solid #0e1118",marginBottom:6,display:"flex",justifyContent:"space-between",alignItems:"center"}}>
                        <span><span style={{fontSize:11,fontWeight:600,color:"#00e87b",fontFamily:mono}}>{tid}</span><span style={{fontSize:11,color:"#6870888",marginLeft:6}}>{MITRE[tid]}</span></span>
                      </div>
                    ))}
                  </div>
                  <div style={{background:"#0a0c14",border:"1px solid #151a28",borderRadius:6,padding:14}}>
                    <div style={{fontSize:9,fontWeight:700,color:"#2a3048",textTransform:"uppercase",letterSpacing:.8,marginBottom:10}}>Tactic Chain</div>
                    <div style={{display:"flex",gap:6,flexWrap:"wrap",alignItems:"center"}}>
                      {sel.tactics.map((t,i)=>(
                        <div key={t} style={{display:"flex",alignItems:"center",gap:6}}>
                          <div style={{padding:"5px 10px",borderRadius:4,background:"#081a10",border:"1px solid #0a3018",color:"#00e87b",fontSize:11,fontWeight:600}}>{t}</div>
                          {i<sel.tactics.length-1&&<span style={{color:"#151a28",fontSize:14}}>→</span>}
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              )}

              {tab==="raw"&&(
                <div style={{background:"#0a0c14",border:"1px solid #151a28",borderRadius:6,padding:14}}>
                  <div style={{fontSize:9,fontWeight:700,color:"#2a3048",textTransform:"uppercase",letterSpacing:.8,marginBottom:8}}>Raw Log</div>
                  <pre style={{background:"#030406",border:"1px solid #0e1118",borderRadius:3,padding:12,fontSize:11,color:"#00e87b",fontFamily:mono,lineHeight:1.6,whiteSpace:"pre-wrap",wordBreak:"break-all"}}>{sel.raw_log}</pre>
                </div>
              )}

              {tab==="chat"&&(
                <div style={{display:"flex",flexDirection:"column",height:"100%"}}>
                  <div style={{flex:1,overflowY:"auto",marginBottom:10}}>
                    {chat.length===0&&(
                      <div style={{textAlign:"center",padding:24,color:"#1a1f2e",fontSize:12}}>
                        {apiUp?"Ask CyberLLM about this alert. Live answers come from an experimental 1.13B model and may include made-up details.":"Ask about this alert (demo mode: preset responses)"}
                      </div>
                    )}
                    {chat.map((m,i)=>(
                      <div key={i} style={{display:"flex",gap:6,marginBottom:10,animation:"fs .3s ease"}}>
                        <div style={{width:20,height:20,borderRadius:4,flexShrink:0,background:m.r==="u"?"#0e0e1e":"#081a10",border:`1px solid ${m.r==="u"?"#1a1a30":"#0a3018"}`,display:"flex",alignItems:"center",justifyContent:"center",fontSize:9,fontWeight:700,color:m.r==="u"?"#4444aa":"#00e87b"}}>{m.r==="u"?"Y":"C"}</div>
                        <div style={{fontSize:m.r==="a"?11:12,lineHeight:1.6,color:m.r==="u"?"#b8bfcc":"#8890a8",fontFamily:m.r==="a"?mono:sans}}>{m.c}</div>
                      </div>
                    ))}
                    {typing&&<div style={{display:"flex",gap:3,padding:6}}>{[0,1,2].map(i=><div key={i} style={{width:4,height:4,borderRadius:"50%",background:"#00e87b",animation:`p2 1.4s infinite ${i*.2}s`}}/>)}</div>}
                    <div ref={chatEnd}/>
                  </div>
                  <div style={{display:"flex",gap:6}}>
                    <input value={inp} onChange={e=>setInp(e.target.value)} onKeyDown={e=>e.key==="Enter"&&send()} placeholder={apiUp?"Ask CyberLLM...":"Ask about this alert..."} style={{flex:1,background:"#0a0c14",border:"1px solid #151a28",borderRadius:5,padding:"7px 10px",color:"#b8bfcc",fontSize:12,outline:"none",fontFamily:sans}}/>
                    <button onClick={send} disabled={typing} style={{padding:"7px 12px",borderRadius:5,border:"none",background:"#00e87b",color:"#000",fontWeight:700,fontSize:11,cursor:"pointer",fontFamily:sans}}>Send</button>
                  </div>
                </div>
              )}
            </div>
          </>
          ):(
            <div style={{flex:1,display:"flex",alignItems:"center",justifyContent:"center",flexDirection:"column",gap:8}}>
              <div style={{fontSize:40}}>🛡️</div>
              <div style={{fontSize:16,fontWeight:700,color:"#151a28"}}>Select an alert to analyze</div>
              <div style={{fontSize:12,color:"#0e1118"}}>{apiUp?"CyberLLM connected — real-time analysis ready":"Demo mode: analyses pre-generated by CyberLLM-350M"}</div>
            </div>
          )}
        </div>
      </div>
      )}
    </div>
  );
}
